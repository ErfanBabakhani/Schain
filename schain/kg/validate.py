"""Candidate-fact validation: ontology gate, optional repair, selective evidence checks.

Order: type plausibility → ontology → evidence and direction.
Source reputation is informational and never gates acceptance.
"""

from __future__ import annotations

import json
import logging
import re
import unicodedata
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

import pandas as pd
from json_repair import repair_json

from ..audit import llm_call_context, prompt_hash
from ..config import storage_path
from ..checkpoint import atomic_write_parquet
from ..names import canonical_id, normalization_key
from ..ontology import RENEWED_OR_KEPT, reworded
from .entity_types import company_type_hint
from .facts import (
    FACT_COLUMNS, candidate_fact_id, event_key, is_expansion_relevant_fact, row_fact_id,
)
from .products import read_change, settle_item
from .relation_evidence import (
    check_supplies_to_direction,
    lexical_relation_gate,
    load_relation_evidence,
    render_relation_policy,
)
from .temporal import (
    CLOSED, UNCERTAIN, contains_name, event_date_in_sentence, format_period, parse_event_date,
    read_status, settle_status, text_of,
)

logger = logging.getLogger(__name__)

REJECTED_COLUMNS = [
    "candidate_fact_id", "doc_id", "chunk_index",
    "subject_id", "subject_name", "subject_type",
    "relation", "object_id", "object_name", "object_type",
    "evidence", "source_url", "canonical_source_url", "source_domain",
    "original_evidence", "evidence_repair_attempted",
    "evidence_repair_status", "evidence_repair_reason",
    "rejection_stage", "rejection_reason",
    "repair_attempted", "repair_result",
    "model", "judge_model", "created_at",
    "extracted_status", "judged_status", "judged_scope",
    "event_phrase", "event_date", "extracted_date", "judged_date", "published_at",
]

_TIME_COLUMNS = (
    "supply_status", "extracted_status", "judged_status", "judged_scope",
    "event_phrase", "event_date", "event_start", "event_end", "extracted_date", "judged_date",
    "change", "change_date", "extracted_change", "judged_change",
    "extracted_change_date", "judged_change_date", "extracted_item", "judged_item",
)
_JUDGED = ("judged_status", "judged_scope", "judged_date",
           "judged_item", "judged_change", "judged_change_date")

# FACT_COLUMNS already includes the additive quality/provenance fields.
QUALITY_FACT_COLUMNS = list(FACT_COLUMNS)


def _coalesce(value: Any, fallback: Any) -> Any:
    """Treat nullable Parquet/pandas scalars as absent without touching containers."""
    if value is None:
        return fallback
    try:
        if bool(pd.isna(value)):
            return fallback
    except (TypeError, ValueError):
        pass
    return value

ONTOLOGY_REPAIR_PROMPT = """\
You are repairing ONE ontology-invalid supply-chain relation.
Use ONLY the evidence below. Do not invent facts from outside knowledge.

Subject: {subject_name} ({subject_type})
Invalid relation: {relation}
Object: {object_name} ({object_type})
Evidence: {evidence}

Allowed patterns (source_type, relation, target_type):
{patterns}

Decide:
- "repair" with a different allowed relation if the evidence clearly supports it
  (example: Company suppliesTo Product may become Company produces Product)
- "reject" if the evidence does not support any allowed relation
- "keep" only if the original relation is actually allowed (should be rare)

Return JSON only:
{{"decision": "keep|repair|reject", "relation": "produces|null", "evidence_support": true|false}}
"""

EVIDENCE_BATCH_PROMPT = """\
You validate whether the quoted evidence entails EACH proposed supply-chain relation.
The relation itself must be stated in that candidate's "evidence" (treat subject/object
names as the exact endpoints). No outside knowledge.
Use "context" only to resolve pronouns, company names and dates.
Use "published" only to interpret relative dates such as "next month". Do not approve because the broader document
is about a related topic or because another company in the same article fits better.

For each candidate, decide:
- "supports" only if the evidence EXPLICITLY supports THIS exact
  subject --relation--> object tuple
- "contradicts" if the evidence contradicts that exact tuple
- "unclear" if the evidence is insufficient for that exact tuple

SUPPLY OVER TIME (suppliesTo only):
- Judge whether the supply relation is stated for ANY time: past, present or agreed
  future. A sentence saying supply has ended, will end or has not started yet still
  "supports" the tuple. Time goes in "status", not in "decision".
- "contradicts" is for a wrong direction, wrong companies, or a text saying the supply
  relation never existed.
- Talks, bids, or a deal that collapsed before signing do not support it.
- For every supported suppliesTo, also return:
  "status": what the evidence says, exactly one of
    active         supply is happening now
    started        the text says deliveries have begun
    planned_start  agreed, announced or selected, not yet delivering
    renewed        an existing supply contract was extended
    planned_end    supply will stop at a future time
    ended          supply stopped, was cancelled, or was replaced
    past_only      described only as past, no ending event stated
  "scope": "relation" if supply between the two companies ends, even if the evidence names
    the product or the contract; "part" only if the evidence or context shows that other
    supply between them goes on, or if only one of several products, contracts or sites
    ends; "unknown" if the text does not say.
  "event_date": the date given for that status, as written; "" if none.
- A new supplier, a dispute, a threat or a bankruptcy alone is not "ended".
- Take "status" and "event_date" from "evidence" alone, even if "context" reports a
  later or different event.
- If the evidence reports two events for the pair, return the one named in "event_hint".
- A sentence saying A no longer supplies B "supports" A suppliesTo B with status
  "ended". It never "contradicts" it.
- A temporary stop (strike, fire, suspension) is still "active".
- Prototype or evaluation samples and possible future orders are "unclear".

Exact tuple entailment:
- A quote about Foryou Multimedia supplying Great Wall Motor does NOT support
  Crystal-Optech suppliesTo Great Wall Motor merely because Crystal-Optech appears
  elsewhere in the same document.
- Subject and object must be the actors in the evidence, not nearby names.

Relation meanings (do not stretch):
- suppliesTo: supplier → customer receiving supply inputs. NOT partnership,
  collaboration, investment, reseller/distributor/aftermarket sales of a brand's
  parts to shops/consumers, or "parts for Brand X vehicles" without Brand X as
  the receiving customer. Sample/evaluation/C-sample/prototype alone is unclear.
- owns: CURRENT ownership/control. Planned/announced/bid-to-acquire is unclear
  or contradicts owns.
- produces: actual manufacturing. Offering, selling, co-designing, or using is
  not produces unless manufacturing is established.
- locatedIn: the entity itself is based/has a facility there. Mentions of partner
  or project locations, or ambiguous "the company", are unclear.

If no ontology relation is supported for the pair: decision must be unclear or
contradicts — never invent a substitute relation.

Active relation-specific policy (positive cues are hints, never proof):
{relation_policy}

Candidates:
{candidates}

Return JSON only:
{{"results": [{{"candidate_fact_id": "...", "decision": "supports|contradicts|unclear",
  "status": "...", "scope": "relation|part|unknown", "event_date": "..."}}]}}
"""

# With temporal.read_products_and_changes: the same prompt with three more answers.
SUPPLY_DETAILS_PROMPT = reworded(
    EVIDENCE_BATCH_PROMPT,
    RENEWED_OR_KEPT,
    ("""  "scope": "relation" if supply between the two companies ends, even if the evidence names
    the product or the contract; "part" only if the evidence or context shows that other
    supply between them goes on, or if only one of several products, contracts or sites
    ends; "unknown" if the text does not say.
""", """  "scope": "relation" if the statement covers the whole supply relation, "product" if it
    covers all supply of one product, "part" if it covers only one contract, vehicle model,
    plant or region, "unknown" if the text does not say.
"""),
    ("""  "event_date": the date given for that status, as written; "" if none.
""", """  "event_date": the date given for that status, as written; "" if none.
  "supplied_item": the product, material or part that is supplied, in the words of the
    evidence; "" if the evidence does not name it.
  "change": "paused" if the evidence reports a temporary stop, "reduced" if it reports
    that the customer gets less than before, otherwise "".
  "change_date": the date given for that change, as written; "" if none.
"""),
    ('"scope": "relation|part|unknown", "event_date": "..."}}',
     '"scope": "relation|product|part|unknown", "event_date": "...",\n'
     '  "supplied_item": "...", "change": "paused|reduced|", "change_date": "..."}}'),
)


def ontology_patterns(ontology: dict[str, Any]) -> set[tuple[str, str, str]]:
    patterns = set()
    for entry in ontology.get("patterns") or []:
        if len(entry) == 3:
            patterns.add((str(entry[0]), str(entry[1]), str(entry[2])))
    return patterns


# Category phrases that must not become Company entities: a word for a kind of company,
# described only by words from the second list ("major supplier", "global company").
_COMPANY_NOUNS = frozenset(
    "supplier suppliers manufacturer manufacturers vendor vendors provider providers partner "
    "partners company companies firm firms automaker automakers carmaker carmakers maker makers "
    "producer producers contractor contractors customer customers oem oems".split())
_CATEGORY_WORDS = frozenset(
    "the this that these those a an its their our some several many various other another "
    "global international multinational worldwide foreign local domestic regional national "
    "major leading large larger largest small big key main top new existing former current "
    "specialist specialized specialised unnamed undisclosed independent third-party single "
    "auto automotive car vehicle ev battery cell chip semiconductor electronics component "
    "components part parts raw material materials metal steel software technology logistics "
    "food grain ingredient ingredients packaging chemical chemicals plastics textile fabric "
    "drug pharmaceutical medical energy aerospace "
    "industrial industry equipment machinery tier one two three 1 2 3 first second "
    "tier-1 tier-2 tier-3 oem "
    "chinese japanese korean german french italian spanish american european asian indian "
    "british swedish taiwanese mexican canadian".split())


def is_generic_company_phrase(name: Optional[str]) -> bool:
    """True for a category phrase that is not a named organization.

    "Major supplier", "global company" and "BMW suppliers" are blocked. "Acme Suppliers"
    and "Supplier Holdings Inc" are names: the noun is part of a proper name.
    """
    words = str(name or "").split()
    if not words or words[-1].casefold() not in _COMPANY_NOUNS:
        return False
    if len(words) > 2 and words[-1] == "Company" and all(word[0].isupper() for word in words):
        return False  # "National Steel Company"
    if all(word.casefold() in _CATEGORY_WORDS for word in words[:-1]):
        return True
    # "BMW suppliers" is a group; a proper name writes its last word with a capital.
    return words[-1].islower() and words[-1].endswith("s")


def is_ontology_valid(
    subject_type: str, relation: str, object_type: str, ontology: dict[str, Any]
) -> bool:
    patterns = ontology_patterns(ontology)
    if not patterns:
        # Fall back to type lists only.
        return (
            subject_type in (ontology.get("entity_types") or [])
            and object_type in (ontology.get("entity_types") or [])
            and relation in (ontology.get("relation_types") or [])
        )
    return (subject_type, relation, object_type) in patterns


def _upsert_rejected(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if frame.empty and not path.exists():
        atomic_write_parquet(pd.DataFrame(columns=REJECTED_COLUMNS), path)
        return
    if path.exists():
        frame = pd.concat([pd.read_parquet(path), frame], ignore_index=True)
    frame = frame.drop_duplicates(subset="candidate_fact_id", keep="last").reset_index(drop=True)
    atomic_write_parquet(frame, path)


def _reject_row(row: dict[str, Any], stage: str, reason: str, repair_attempted: bool = False,
                repair_result: Optional[str] = None) -> dict[str, Any]:
    return {
        "candidate_fact_id": row.get("candidate_fact_id") or candidate_fact_id(
            row.get("doc_id", ""), row.get("subject_id", ""), row.get("relation", ""),
            row.get("object_id", ""), row.get("evidence", ""), event_key(row),
        ),
        "doc_id": row.get("doc_id"),
        "chunk_index": row.get("chunk_index"),
        "subject_id": row.get("subject_id"),
        "subject_name": row.get("subject_name"),
        "subject_type": row.get("subject_type"),
        "relation": row.get("relation"),
        "object_id": row.get("object_id"),
        "object_name": row.get("object_name"),
        "object_type": row.get("object_type"),
        "evidence": row.get("evidence"),
        "original_evidence": _coalesce(row.get("original_evidence"), row.get("evidence")),
        "evidence_repair_attempted": bool(row.get("evidence_repair_attempted", False)),
        "evidence_repair_status": row.get("evidence_repair_status") or "not_needed",
        "evidence_repair_reason": row.get("evidence_repair_reason"),
        "source_url": row.get("source_url") or row.get("retrieval_url"),
        "canonical_source_url": row.get("canonical_source_url"),
        "source_domain": row.get("source_domain"),
        "rejection_stage": stage,
        "rejection_reason": reason,
        "repair_attempted": repair_attempted,
        "repair_result": repair_result,
        "model": row.get("model"),
        "judge_model": row.get("judge_model"),
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        **{key: row.get(key) for key in (
            "extracted_status", "judged_status", "judged_scope",
            "event_phrase", "event_date", "extracted_date", "judged_date", "published_at",
        )},
    }


def _repair_relation(llm, row: dict[str, Any], ontology: dict[str, Any]) -> Optional[str]:
    patterns = "\n".join(
        f"- {a} --{b}--> {c}" for a, b, c in sorted(ontology_patterns(ontology))
    )
    prompt = ONTOLOGY_REPAIR_PROMPT.format(
        subject_name=row.get("subject_name"),
        subject_type=row.get("subject_type"),
        relation=row.get("relation"),
        object_name=row.get("object_name"),
        object_type=row.get("object_type"),
        evidence=row.get("evidence") or "",
        patterns=patterns or "(none)",
    )
    try:
        with llm_call_context(
            prompt_template_id="ONTOLOGY_REPAIR_PROMPT",
            prompt_template_hash=prompt_hash(ONTOLOGY_REPAIR_PROMPT),
            candidate_fact_id=row.get("candidate_fact_id"),
            repair_type="ontology_relation",
        ):
            raw = llm.invoke(prompt).content
        payload = json.loads(repair_json(raw))
    except Exception as error:  # noqa: BLE001
        raise RuntimeError("ontology repair failed; document remains retryable") from error
    decision = str(payload.get("decision") or "").lower()
    if decision == "reject" or payload.get("evidence_support") is not True:
        return None
    if decision == "keep":
        return row.get("relation")
    repaired = payload.get("relation")
    return str(repaired) if repaired else None


def _needs_evidence_check(row: dict[str, Any], config: dict[str, Any], repaired: bool) -> bool:
    evidence_cfg = (config.get("validation") or {}).get("evidence") or {}
    if evidence_cfg.get("enabled", True) is False:
        return False
    if repaired:
        return True
    relation = row.get("relation")
    if evidence_cfg.get("validate_tier_advancing_edges", True) and relation == "suppliesTo":
        if row.get("subject_type") in ("Company", "Mine") and row.get("object_type") == "Company":
            return True
    risky = set(
        evidence_cfg.get("validate_risky_relations")
        or ["owns", "locatedIn", "produces"]
    )
    return relation in risky


def _request_evidence_decisions(
    llm,
    rows: list[dict[str, Any]],
    *,
    attempt: int,
    audit=None,
) -> tuple[dict[str, str], set[str], dict[str, Any]]:
    """Request one batch and classify every response defect without losing good rows."""
    if not rows:
        return {}, set(), {}
    for row in rows:
        row.update(dict.fromkeys(_JUDGED))
    row_by_id = {str(row["candidate_fact_id"]): row for row in rows}
    lines = []
    for row in rows:
        lines.append(
            json.dumps(
                {
                    "candidate_fact_id": row["candidate_fact_id"],
                    "subject": f"{row.get('subject_name')} ({row.get('subject_type')})",
                    "relation": row.get("relation"),
                    "object": f"{row.get('object_name')} ({row.get('object_type')})",
                    "evidence": row.get("evidence") or "",
                    "event_hint": text_of(row.get("event_phrase")),
                    "context": row.get("_context") or "",
                    "published": text_of(row.get("published_at")),
                },
                ensure_ascii=False,
            )
        )
    policy = rows[0].get("_relation_policy") or load_relation_evidence()
    details = bool((rows[0].get("_semantic_validation_options") or {}).get("supply_details"))
    template = SUPPLY_DETAILS_PROMPT if details else EVIDENCE_BATCH_PROMPT
    prompt = template.format(
        candidates="\n".join(lines),
        relation_policy=render_relation_policy(policy, [str(row.get("relation") or "") for row in rows]),
    )
    try:
        with llm_call_context(
            prompt_template_id="SUPPLY_DETAILS_PROMPT" if details else "EVIDENCE_BATCH_PROMPT",
            prompt_template_hash=prompt_hash(template),
            candidate_fact_ids=[row["candidate_fact_id"] for row in rows],
            semantic_validation_attempt=attempt,
        ):
            raw = llm.invoke(prompt).content
    except Exception as error:  # noqa: BLE001
        # Transport/service failures remain operational. They must not silently turn
        # into negative scientific evidence.
        raise RuntimeError("evidence validation failed; document remains retryable") from error
    try:
        payload = json.loads(repair_json(raw))
        results = payload.get("results", []) if isinstance(payload, dict) else None
    except (TypeError, ValueError, json.JSONDecodeError):
        results = None

    expected = {str(row["candidate_fact_id"]) for row in rows}
    decisions: dict[str, str] = {}
    invalid_ids: set[str] = set()
    duplicate_ids: set[str] = set()
    unknown_ids: list[str] = []
    malformed_items = 0
    if not isinstance(results, list):
        malformed_items = 1
    else:
        seen: set[str] = set()
        for item in results:
            if not isinstance(item, dict):
                malformed_items += 1
                continue
            raw_cid = item.get("candidate_fact_id")
            if not isinstance(raw_cid, str) or not raw_cid.strip():
                malformed_items += 1
                continue
            cid = raw_cid.strip()
            if cid not in expected:
                unknown_ids.append(cid)
                continue
            if cid in seen:
                duplicate_ids.add(cid)
                decisions.pop(cid, None)
                continue
            seen.add(cid)
            raw_decision = item.get("decision")
            if not isinstance(raw_decision, str):
                invalid_ids.add(cid)
                continue
            decision = raw_decision.strip().lower()
            if decision not in ("supports", "contradicts", "unclear"):
                invalid_ids.add(cid)
                continue
            decisions[cid] = decision
            if row_by_id[cid].get("relation") == "suppliesTo":
                scope = text_of(item.get("scope")).casefold()
                row_by_id[cid].update(
                    judged_status=read_status(item.get("status")),
                    judged_scope=scope if scope in (
                        ("relation", "product", "part") if details else ("relation", "part")
                    ) else "unknown",
                    judged_date=text_of(item.get("event_date")) or None,
                    judged_item=text_of(item.get("supplied_item")) or None,
                    judged_change=text_of(item.get("change")) or None,
                    judged_change_date=text_of(item.get("change_date")) or None,
                )

    unresolved = expected - decisions.keys()
    unresolved.update(invalid_ids)
    unresolved.update(duplicate_ids)
    issues = {
        "requested_candidate_fact_ids": sorted(expected),
        "valid_candidate_fact_ids": sorted(decisions),
        "missing_candidate_fact_ids": sorted(expected - seen),
        "invalid_candidate_fact_ids": sorted(invalid_ids),
        "duplicate_candidate_fact_ids": sorted(duplicate_ids),
        "unknown_candidate_fact_ids": sorted(set(unknown_ids)),
        "malformed_item_count": malformed_items,
    }
    if audit is not None:
        audit.emit(
            "semantic_validation_batch_response",
            stage="validation",
            attempt_number=attempt,
            requested_count=len(expected),
            valid_count=len(decisions),
            unresolved_candidate_fact_ids=sorted(unresolved),
            **issues,
        )
    return decisions, unresolved, issues


def _batch_evidence_validate(llm, rows: list[dict[str, Any]]) -> dict[str, str]:
    """Validate a batch with bounded retries only for unresolved candidate IDs.

    Valid decisions from an incomplete response are retained. Missing, duplicate,
    unknown, malformed, or invalid entries can never become an implicit approval.
    What the judge says about time is written onto the rows (judged_status, judged_scope).
    """
    if not rows:
        return {}
    options = rows[0].get("_semantic_validation_options") or {}
    audit = rows[0].get("_audit_trace")
    max_attempts = max(1, int(options.get("max_attempts", 2)))
    retry_batch_size = max(1, int(options.get("retry_batch_size", 1)))

    # Overlapping chunks can propose the same candidate twice; ask about it once.
    by_id = {str(row["candidate_fact_id"]): row for row in rows}
    decisions, unresolved, _ = _request_evidence_decisions(
        llm, list(by_id.values()), attempt=1, audit=audit,
    )
    attempt = 1
    while unresolved and attempt < max_attempts:
        attempt += 1
        retry_ids = sorted(unresolved)
        if audit is not None:
            audit.emit(
                "semantic_validation_targeted_retry",
                stage="validation",
                attempt_number=attempt,
                candidate_fact_ids=retry_ids,
                retry_batch_size=retry_batch_size,
                preserved_decision_count=len(decisions),
            )
        next_unresolved: set[str] = set()
        for start in range(0, len(retry_ids), retry_batch_size):
            retry_rows = [by_id[cid] for cid in retry_ids[start:start + retry_batch_size]]
            recovered, still_unresolved, _ = _request_evidence_decisions(
                llm, retry_rows, attempt=attempt, audit=audit,
            )
            decisions.update(recovered)
            next_unresolved.update(still_unresolved)
        unresolved = next_unresolved

    if unresolved:
        for cid in unresolved:
            decisions[cid] = "incomplete"
        if audit is not None:
            audit.emit(
                "semantic_validation_unresolved",
                stage="validation",
                candidate_fact_ids=sorted(unresolved),
                attempts=max_attempts,
                final_policy="reject_fail_closed",
                reason="semantic_validation_incomplete",
            )
    for row in rows:
        judged = by_id[str(row["candidate_fact_id"])]
        row.update({key: judged.get(key) for key in _JUDGED})
    return decisions


def normalize_evidence_text(value: Any) -> str:
    """Match source quotes with Unicode NFKC and whitespace normalization only.

    Case, punctuation, negation and numbers remain significant. No fuzzy matching
    can turn a hallucinated paraphrase into source evidence.
    """
    return " ".join(unicodedata.normalize("NFKC", str(value or "")).split())


_SENTENCE_GAP = re.compile(r"(?<=[.!?])\s+|\s*[\r\n]+\s*")
_TITLE_END = re.compile(r"\b(?:Mr|Mrs|Ms|Dr|Prof|St|No|Nos|vs|e\.g|i\.e)\.$|(?<![\w.])[A-Z]\.$")
_COMPANY_END = re.compile(r"\b(?:Inc|Ltd|Co|Corp|Bros|approx|U\.S|U\.K)\.$")
_COMPANY_TAIL = re.compile(r"[a-z,&]|(?:Ltd|Limited|Inc|LLC|KG|KGaA)\b")
# A longer "sentence" is a table or text without punctuation, not a sentence.
_MAX_SENTENCE_CHARS = 600
_CONTEXT_SENTENCES = 2


def _source_passages(source: str) -> list[str]:
    """Source sentences and lines, unchanged.

    "Co. Limited" and a line that a PDF wrapped in mid-sentence are not boundaries.
    """
    source = source or ""
    passages: list[str] = []
    start = 0
    for gap in _SENTENCE_GAP.finditer(source):
        before, after = source[start:gap.start()], source[gap.end():gap.end() + 8]
        lines = gap.group().count("\n")
        if lines < 2 and (
            _TITLE_END.search(before)
            or (_COMPANY_END.search(before) and _COMPANY_TAIL.match(after))
            or (lines and after[:1].islower() and not before.endswith((".", "!", "?", ":", ";")))
        ):
            continue
        passages.append(before)
        start = gap.end()
    passages.append(source[start:])
    return [passage.strip() for passage in passages if passage.strip()]


def _sentence_around(
    quote: str, sentences: list[str], names: Iterable[str] = (),
) -> tuple[Optional[str], str]:
    """The complete source sentence that contains ``quote``, and it with its neighbours.

    ``quote`` and ``sentences`` are normalized. A model may cut "until 2015" off a quote;
    the sentence comes from the source, so nothing can be missing. When a document repeats
    the sentence, the place whose neighbours mention most of ``names`` is used.
    """
    def around(first: int, last: int) -> str:
        return " ".join(sentences[max(0, first - _CONTEXT_SENTENCES):last + 1 + _CONTEXT_SENTENCES])

    if quote in sentences:
        places = [index for index, sentence in enumerate(sentences) if sentence == quote]
        first = last = max(places, key=lambda index: (
            sum(_surface_present(around(index, index), [name]) for name in names), -index))
    else:
        begin = " ".join(sentences).find(quote)
        if not quote or begin < 0:
            return None, ""
        first = last = None
        position = 0
        for index, sentence in enumerate(sentences):
            stop = position + len(sentence)
            if first is None and begin <= stop:
                first = index
            if begin + len(quote) <= stop:
                last = index
                break
            position = stop + 1
    return " ".join(sentences[first:last + 1]), around(first, last)


def _settle_date(row: dict[str, Any]) -> None:
    """The event date of a fact, from both models' readings and the sentence itself."""
    published = parse_event_date(row.get("published_at"))
    row["event_date"], period = event_date_in_sentence(
        (row.get("extracted_date"), row.get("judged_date")),
        normalize_evidence_text(row.get("evidence")), published[0] if published else None,
    )
    row["event_start"] = period[0].isoformat() if period else None
    row["event_end"] = period[1].isoformat() if period else None
    # A pause or a reduction counts only when both models read it.
    change = read_change(row.get("extracted_change"))
    row["change"] = change if change == read_change(row.get("judged_change")) else None
    _, period = event_date_in_sentence(
        (row.get("extracted_change_date"), row.get("judged_change_date")),
        normalize_evidence_text(row.get("evidence")), published[0] if published else None,
    ) if row["change"] else (None, None)
    row["change_date"] = format_period(period)


def redate_facts(facts: pd.DataFrame, doc_id: str, published: str) -> pd.DataFrame:
    """The facts with the publication day of one document corrected.

    Dates such as "next month" are read again, from the stored answers of the models.
    """
    facts = facts.astype({
        column: object for column in ("published_at", *_TIME_COLUMNS) if column in facts.columns})
    for index in facts.index[facts.doc_id == doc_id]:
        facts.at[index, "published_at"] = published
        row = facts.loc[index].to_dict()
        if row["relation"] != "suppliesTo" or "event_start" not in row:
            continue
        if not (text_of(row.get("extracted_date")) or text_of(row.get("judged_date"))):
            row["extracted_date"] = row.get("event_date")  # stored before both were kept
        _settle_date(row)
        for column in ("event_date", "event_start", "event_end", "change", "change_date"):
            facts.at[index, column] = row[column]
    return facts


def _settle_time(row: dict[str, Any]) -> None:
    """Fix what an accepted supply fact says about time, from both models' readings."""
    _settle_date(row)
    if row.get("extracted_item") or row.get("judged_item"):
        row["supplied_item"] = settle_item(
            row.get("extracted_item"), row.get("judged_item"),
            normalize_evidence_text(row.get("evidence")))
    readings = [text_of(row.get(key)) or None for key in ("extracted_status", "judged_status")]
    # Both models are asked for a status. Facts read from a supplier list are not.
    unread = not any(readings) and row.get("extraction_path") != "structured_supplier_list"
    row["supply_status"] = row.get("supply_status") or (
        UNCERTAIN if unread else settle_status(*readings))


def _unidentified_side(llm, config: dict[str, Any], row: dict[str, Any], context: str) -> Optional[str]:
    """The side the evidence sentence does not name and the text does not identify.

    "This plant also supplied Ford" names no supplier. The model is asked who is meant
    without seeing our proposal, because a judge that sees a name tends to confirm it.
    """
    from ..llm.adjudication import company_meant
    from .resolve import identity_plausible

    for side, role in (("subject", "supplier"), ("object", "customer")):
        names = [name for key in ("mention", "name") if (name := text_of(row.get(f"{side}_{key}")))]
        if _surface_present(str(row.get("evidence") or ""), names):
            continue
        meant = company_meant(llm, config, str(row.get("evidence") or ""), context, role)
        if meant is None or not any(identity_plausible(meant, name) for name in names):
            return side
    return None


def _surface_present(passage: str, values: list[Any]) -> bool:
    normalized = normalize_evidence_text(passage).casefold()
    return any(
        contains_name(normalized, normalize_evidence_text(value).casefold())
        for value in values
        if normalize_evidence_text(value)
    )


def _token_overlap(left: str, right: str) -> float:
    tokens_left = set(re.findall(r"\w+", normalize_evidence_text(left).casefold()))
    tokens_right = set(re.findall(r"\w+", normalize_evidence_text(right).casefold()))
    return len(tokens_left & tokens_right) / max(1, len(tokens_left | tokens_right))


_DENIAL = re.compile(
    r"\b(?:not|never|neither|no longer|doesn't|does not|do not|did not|"
    r"isn't|is not|are not|was not|were not|won't|will not|cannot|can't)\b")


def recover_evidence_quote(
    row: dict[str, Any],
    document_text: str,
    *,
    policy: dict[str, Any],
) -> tuple[Optional[str], str]:
    """Recover one exact source passage under strict endpoint/relation constraints.

    Similarity ranks already-semantic candidates only; it can never make a passage
    eligible by itself.  Ambiguous ties fail closed.
    """
    # Prefer the literal extracted mentions.  Falling back to a shorter canonical
    # name when a mention is present could confuse similarly named organizations
    # (for example, "BMW" versus "BMW Financial Services").
    subject_forms = [row.get("subject_mention") or row.get("subject_name")]
    object_forms = [row.get("object_mention") or row.get("object_name")]
    model_evidence = str(row.get("evidence") or "")
    if not (
        _surface_present(model_evidence, subject_forms)
        and _surface_present(model_evidence, object_forms)
    ):
        return None, "model_evidence_missing_endpoints"
    claims_ending = text_of(row.get("extracted_status")) in CLOSED | {"planned_end"}
    passages = _source_passages(document_text)
    # The model closed the quote with a full stop where the source goes on. The words are
    # exact, so the whole sentence is taken, with whatever follows, and judged as usual.
    quote = normalize_evidence_text(model_evidence).rstrip(" .!?\"'\u201d\u2019")
    whole = [passage for passage in passages if len(quote) >= 20 and re.search(
        re.escape(quote) + r"(?!\w)", normalize_evidence_text(passage))]
    if len(whole) == 1 and (claims_ending or not _DENIAL.search(
            normalize_evidence_text(whole[0]).casefold())):
        return whole[0], "whole_sentence_of_an_exact_quote"
    candidates: list[tuple[float, str]] = []
    for passage in passages:
        if not _surface_present(passage, subject_forms):
            continue
        if not _surface_present(passage, object_forms):
            continue
        # Recovery is deliberately stricter than ordinary lexical screening.  A
        # passage containing an explicit negative must never be used to repair a
        # positive assertion, even if it also contains the expected verb/endpoints.
        # "A no longer supplies B" is what a claimed ending looks like, not a denial.
        if not claims_ending and _DENIAL.search(normalize_evidence_text(passage).casefold()):
            continue
        lexical_ok, _reason = lexical_relation_gate(
            str(row.get("relation") or ""),
            passage,
            policy=policy,
        )
        if lexical_ok is not True:
            continue
        candidates.append((_token_overlap(str(row.get("evidence") or ""), passage), passage))
    if not candidates:
        return None, "no_source_passage_with_endpoints_and_relation_cue"
    candidates.sort(key=lambda item: (-item[0], len(item[1]), item[1]))
    if len(candidates) > 1 and candidates[0][0] == candidates[1][0]:
        return None, "ambiguous_source_passages"
    recovered = candidates[0][1]
    if normalize_evidence_text(recovered) not in normalize_evidence_text(document_text):
        return None, "recovered_passage_failed_exact_grounding"
    return recovered, "deterministic_endpoint_and_relation_match"


def validate_facts_frame(
    facts: pd.DataFrame,
    *,
    config: dict[str, Any],
    ontology: dict[str, Any],
    llm=None,
    document_text: Optional[str] = None,
    audit=None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Validate candidate facts; return (accepted, rejected)."""
    if facts is None or facts.empty:
        empty_rej = pd.DataFrame(columns=REJECTED_COLUMNS)
        return pd.DataFrame(columns=QUALITY_FACT_COLUMNS), empty_rej

    validation = config.get("validation") or {}
    ontology_cfg = validation.get("ontology") or {}
    ontology_enabled = ontology_cfg.get("enabled", True)
    repair_enabled = ontology_cfg.get("repair_invalid_relation", True) and llm is not None
    max_repair = int(ontology_cfg.get("max_repair_attempts", 1))
    evidence_cfg = validation.get("evidence") or {}
    evidence_batch = int(evidence_cfg.get("batch_size", 10))
    resolve_unnamed_actor = bool(evidence_cfg.get("resolve_unnamed_actor", False))
    supply_details = bool((config.get("temporal") or {}).get("read_products_and_changes", False))
    incomplete_batch_attempts = int(evidence_cfg.get("incomplete_batch_max_attempts", 2))
    incomplete_retry_batch = int(evidence_cfg.get("incomplete_retry_batch_size", 1))
    policy = load_relation_evidence(evidence_cfg.get("policy_file"))

    # Normalize once per document; whitespace variation from PDF/text splitting is harmless.
    source_text = normalize_evidence_text(document_text) if document_text is not None else None
    sentences = [normalize_evidence_text(part) for part in _source_passages(document_text or "")]
    require_quote = evidence_cfg.get("require_source_quote", True)
    recovery_enabled = evidence_cfg.get("recover_source_quote", True)

    accepted_rows: list[dict[str, Any]] = []
    rejected_rows: list[dict[str, Any]] = []
    pending_evidence: list[dict[str, Any]] = []
    check_order = [
        "grounding", "entity_type", "generic_entity", "ontology",
        "lexical_evidence", "direction", "semantic_entailment",
    ]

    def trace_check(row: dict[str, Any], name: str, *, executed: bool,
                    decision: str, reason: str, details: Optional[dict[str, Any]] = None) -> None:
        if audit is None:
            return
        audit.emit(
            "validation_check",
            stage="validation",
            candidate_fact_id=row.get("candidate_fact_id"),
            fact_id=row.get("fact_id"),
            check=name,
            executed=executed,
            decision=decision,
            reason=reason,
            input_evidence=(row.get("evidence") if audit.capture_content else None),
            details=details or {},
            related_llm_call_ids=audit.contextual_llm_call_ids(
                "validation", "candidate_fact_id", row.get("candidate_fact_id"),
            ) + audit.contextual_llm_call_ids(
                "validation", "candidate_fact_ids", row.get("candidate_fact_id"),
            ),
        )

    def trace_skipped(row: dict[str, Any], after: str) -> None:
        start = check_order.index(after) + 1
        for name in check_order[start:]:
            trace_check(
                row, name, executed=False,
                decision="skipped_due_to_earlier_rejection",
                reason=f"rejected_at_{after}",
            )

    for raw in facts.to_dict(orient="records"):
        row = dict(raw)
        row["candidate_fact_id"] = candidate_fact_id(
            str(row.get("doc_id") or ""),
            str(row.get("subject_id") or ""),
            str(row.get("relation") or ""),
            str(row.get("object_id") or ""),
            str(row.get("evidence") or ""),
            event_key(row),
        )
        if audit is not None:
            audit.emit(
                "validation_candidate_started",
                stage="validation",
                candidate_fact_id=row["candidate_fact_id"],
                fact_id=row.get("fact_id"),
                subject_id=row.get("subject_id"), relation=row.get("relation"),
                object_id=row.get("object_id"),
                evidence=(row.get("evidence") if audit.capture_content else None),
            )
        row["original_evidence"] = _coalesce(
            row.get("original_evidence"), row.get("evidence") or "",
        )
        row["evidence_repair_attempted"] = False
        row["evidence_repair_status"] = "not_needed"
        row["evidence_repair_reason"] = None
        if row.get("validation_status") is None:
            row["validation_status"] = "accepted"
        if row.get("ontology_valid") is None:
            row["ontology_valid"] = True
        if row.get("evidence_validated") is None:
            row["evidence_validated"] = False
        if row.get("direction_explicit") is None:
            row["direction_explicit"] = None
        # Never inherit stale validation assertions from an input frame.
        row.update(dict.fromkeys(_JUDGED), supply_status=None,
                   extracted_date=row.get("event_date"))
        row["ontology_valid"] = is_ontology_valid(
            str(row.get("subject_type")), str(row.get("relation")),
            str(row.get("object_type")), ontology,
        ) if ontology_enabled else False
        row["evidence_validated"] = False
        quote = normalize_evidence_text(row.get("evidence"))
        row["evidence_quote_grounded"] = bool(quote and quote in source_text) if source_text is not None else None
        if require_quote and source_text is not None and not row["evidence_quote_grounded"]:
            row["evidence_repair_attempted"] = bool(recovery_enabled and document_text)
            recovered = None
            recovery_reason = "recovery_disabled"
            if row["evidence_repair_attempted"]:
                recovered, recovery_reason = recover_evidence_quote(
                    row,
                    document_text or "",
                    policy=policy,
                )
            if recovered is None:
                row["evidence_repair_status"] = "failed"
                row["evidence_repair_reason"] = recovery_reason
                if audit is not None:
                    audit.emit(
                        "grounding_checked",
                        stage="grounding",
                        candidate_fact_id=row["candidate_fact_id"],
                        exact_match=False,
                        repair_attempted=row["evidence_repair_attempted"],
                        outcome="rejected",
                    )
                    audit.emit(
                        "evidence_repair_failed",
                        stage="grounding",
                        candidate_fact_id=row["candidate_fact_id"],
                        original_evidence=row["original_evidence"] if audit.capture_content else None,
                        reason=recovery_reason,
                    )
                rejected_rows.append(_reject_row(row, "grounding", "evidence_not_in_source"))
                trace_check(
                    row, "grounding", executed=True, decision="fail",
                    reason="evidence_not_in_source",
                    details={"repair_attempted": row["evidence_repair_attempted"],
                             "repair_reason": recovery_reason},
                )
                trace_skipped(row, "grounding")
                continue
            row["evidence"] = recovered
            row["evidence_quote_grounded"] = True
            row["evidence_repair_status"] = "succeeded"
            row["evidence_repair_reason"] = recovery_reason
            row["validation_status"] = "repaired"
            row["fact_id"] = row_fact_id(row)
            if audit is not None:
                audit.emit(
                    "grounding_checked",
                    stage="grounding",
                    candidate_fact_id=row["candidate_fact_id"],
                    exact_match=False,
                    repair_attempted=True,
                    outcome="recovered_exact_source_passage",
                )
                audit.emit(
                    "evidence_repair_succeeded",
                    stage="grounding",
                    candidate_fact_id=row["candidate_fact_id"],
                    method="deterministic_source_extraction",
                    reason=recovery_reason,
                    original_evidence=row["original_evidence"] if audit.capture_content else None,
                    grounded_evidence=recovered if audit.capture_content else None,
                )
            trace_check(
                row, "grounding", executed=True, decision="pass",
                reason="recovered_exact_source_passage",
                details={"repair_attempted": True, "repair_reason": recovery_reason},
            )
        elif audit is not None:
            audit.emit(
                "grounding_checked",
                stage="grounding",
                candidate_fact_id=row["candidate_fact_id"],
                exact_match=bool(row["evidence_quote_grounded"]),
                repair_attempted=False,
                outcome=("grounded" if row["evidence_quote_grounded"] else "not_checked"),
            )
        if not (require_quote and source_text is not None and not quote):
            if row.get("evidence_repair_status") != "succeeded":
                trace_check(
                    row, "grounding",
                    executed=bool(require_quote and source_text is not None),
                    decision=("pass" if row.get("evidence_quote_grounded") else "not_applicable"),
                    reason=("exact_source_quote" if row.get("evidence_quote_grounded")
                            else "source_quote_check_not_required"),
                )
        evidence_repaired = row["evidence_repair_status"] == "succeeded"
        repaired = evidence_repaired

        # Evidence is always the complete source sentence; the model's own quote stays in
        # original_evidence.
        row["_context"] = ""
        if row["evidence_quote_grounded"]:
            quote_now = normalize_evidence_text(row["evidence"])
            sentence, row["_context"] = _sentence_around(quote_now, sentences, [
                str(row.get(f"{side}_mention") or row.get(f"{side}_name") or "")
                for side in ("subject", "object")
            ])
            if (
                sentence and len(sentence) <= _MAX_SENTENCE_CHARS
                and re.search(r"\w", sentence.replace(quote_now, "", 1))
            ):
                row["evidence"] = sentence
                row["fact_id"] = row_fact_id(row)

        # Defense for both the production resolver and direct/legacy fact callers.
        type_rejected = False
        for side in ("subject", "object"):
            surface = str(row.get(f"{side}_mention") or row.get(f"{side}_name") or "")
            target_type, type_reason = company_type_hint(surface)
            if row.get(f"{side}_type") == "Product" and target_type == "Product" and row.get("relation") == "suppliesTo":
                # Also covers a model already repaired by resolve_entities.
                rejected_rows.append(_reject_row(row, "entity_type", f"invalid_product_supply_role:{side}"))
                type_rejected = True
                trace_check(row, "entity_type", executed=True, decision="fail",
                            reason=f"invalid_product_supply_role:{side}")
                break
            if row.get(f"{side}_type") != "Company":
                continue
            if target_type:
                logger.info("entity type repair %s: Company -> %s (%s)", surface, target_type, type_reason)
                row[f"{side}_type"] = target_type
                row[f"{side}_name"] = surface
                row[f"{side}_id"] = canonical_id(target_type, surface)
                row["validation_status"] = "repaired"
                repaired = True
                # Type repair cannot turn supplying a model into manufacturing it.
                if row.get("relation") == "suppliesTo":
                    rejected_rows.append(_reject_row(row, "entity_type", f"{type_reason}:{side}",
                                                     repair_attempted=True, repair_result=target_type))
                    type_rejected = True
                    trace_check(row, "entity_type", executed=True, decision="fail",
                                reason=f"{type_reason}:{side}",
                                details={"repair_attempted": True,
                                         "proposed_type": target_type})
                    break
            elif type_reason:
                rejected_rows.append(_reject_row(row, "entity_type", f"{type_reason}:{side}"))
                type_rejected = True
                trace_check(row, "entity_type", executed=True, decision="fail",
                            reason=f"{type_reason}:{side}")
                break
        if type_rejected:
            trace_skipped(row, "entity_type")
            continue
        trace_check(row, "entity_type", executed=True, decision="pass",
                    reason="entity_types_compatible")
        if repaired:
            row["fact_id"] = row_fact_id(row)
            row["ontology_valid"] = is_ontology_valid(row["subject_type"], row["relation"],
                                                      row["object_type"], ontology)

        # Reject generic category phrases labelled as Company (auditable rejection).
        generic_side = None
        generic_name = None
        for side, etype, ename in (
            ("subject", row.get("subject_type"), row.get("subject_name")),
            ("object", row.get("object_type"), row.get("object_name")),
        ):
            if etype == "Company" and is_generic_company_phrase(ename):
                generic_side = side
                generic_name = ename
                break
        if generic_side is not None:
            rejected_rows.append(
                _reject_row(
                    row, "generic_entity",
                    f"generic_company_phrase:{generic_side}:{generic_name}",
                )
            )
            trace_check(row, "generic_entity", executed=True, decision="fail",
                        reason=f"generic_company_phrase:{generic_side}:{generic_name}")
            trace_skipped(row, "generic_entity")
            continue
        trace_check(row, "generic_entity", executed=True, decision="pass",
                    reason="named_entities")

        if ontology_enabled and not is_ontology_valid(
            str(row.get("subject_type")), str(row.get("relation")),
            str(row.get("object_type")), ontology,
        ):
            row["ontology_valid"] = False
            new_relation = None
            if repair_enabled and max_repair >= 1:
                calls_before = set(audit.llm_call_ids("validation")) if audit is not None else set()
                original_relation = row.get("relation")
                new_relation = _repair_relation(llm, row, ontology)
                repaired = True
                if audit is not None:
                    audit.emit(
                        "ontology_repair_attempted", stage="validation",
                        candidate_fact_id=row.get("candidate_fact_id"),
                        repair_trigger="ontology_invalid",
                        original_fact=(dict(row) if audit.capture_content else None),
                        original_relation=original_relation,
                        proposed_relation=new_relation,
                        attempt_number=1,
                        accepted=bool(new_relation and is_ontology_valid(
                            str(row.get("subject_type")), str(new_relation),
                            str(row.get("object_type")), ontology,
                        )),
                        related_llm_call_ids=[
                            call_id for call_id in audit.llm_call_ids("validation")
                            if call_id not in calls_before
                        ],
                    )
            if new_relation and is_ontology_valid(
                str(row.get("subject_type")), new_relation,
                str(row.get("object_type")), ontology,
            ):
                logger.debug(
                    "repaired %s --%s--> %s into %s",
                    row.get("subject_name"), row.get("relation"),
                    row.get("object_name"), new_relation,
                )
                row["relation"] = new_relation
                row["fact_id"] = row_fact_id(row)
                row["ontology_valid"] = True
                row["validation_status"] = "repaired"
                trace_check(
                    row, "ontology", executed=True, decision="pass",
                    reason="ontology_relation_repaired",
                    details={"repair_attempted": True, "repaired_relation": new_relation},
                )
            else:
                rejected_rows.append(
                    _reject_row(
                        row, "ontology", "ontology_invalid",
                        repair_attempted=repaired,
                        repair_result=new_relation,
                    )
                )
                trace_check(
                    row, "ontology", executed=True, decision="fail",
                    reason="ontology_invalid",
                    details={"repair_attempted": repaired, "repair_result": new_relation},
                )
                trace_skipped(row, "ontology")
                continue
        else:
            trace_check(
                row, "ontology", executed=ontology_enabled,
                decision="pass" if ontology_enabled else "not_applicable",
                reason="ontology_pattern_allowed" if ontology_enabled else "ontology_check_disabled",
            )

        # Deterministic relation-cue gate (assists; does not alone accept).
        lexical_ok, lexical_reason = lexical_relation_gate(
            str(row.get("relation") or ""),
            str(row.get("evidence") or ""),
            policy=policy,
        )
        trace_check(
            row, "lexical_evidence", executed=True,
            decision="pass" if lexical_ok is True else "fail" if lexical_ok is False else "indeterminate",
            reason=lexical_reason,
        )
        if lexical_ok is False:
            rejected_rows.append(_reject_row(row, "evidence", lexical_reason))
            trace_skipped(row, "lexical_evidence")
            continue

        # Directional suppliesTo: deterministic first; LLM adjudicates genuine ambiguity.
        if row.get("relation") == "suppliesTo":
            direction_ok, direction_reason = check_supplies_to_direction(
                str(row.get("subject_name") or ""),
                str(row.get("object_name") or ""),
                str(row.get("evidence") or ""),
                policy=policy,
                subject_aliases=[
                    str(row.get("subject_mention") or ""),
                    str(row.get("subject_name") or ""),
                ],
                object_aliases=[
                    str(row.get("object_mention") or ""),
                    str(row.get("object_name") or ""),
                ],
            )
            row["direction_explicit"] = bool(direction_ok)
            if not direction_ok and direction_reason == "ambiguous_supply_direction":
                retrieval_cfg = (config.get("expansion") or {}).get("retrieval") or {}
                if retrieval_cfg.get("semantic_direction_adjudication", True) and llm is not None:
                    from ..llm.adjudication import adjudicate_supply_direction
                    context = ""
                    if source_text and quote:
                        idx = source_text.find(quote)
                        if idx >= 0:
                            context = source_text[max(0, idx - 240): idx + len(quote) + 240]
                    verdict = adjudicate_supply_direction(
                        llm, config,
                        subject=str(row.get("subject_name") or ""),
                        obj=str(row.get("object_name") or ""),
                        evidence=str(row.get("evidence") or ""),
                        context=context,
                    )
                    if verdict.get("status") == "resolved" and verdict.get("supported"):
                        supplier = normalization_key(str(verdict.get("supplier") or ""))
                        customer = normalization_key(str(verdict.get("customer") or ""))
                        # The judge reads the quote, so it may answer with the name used
                        # there instead of the canonical one. Shared names prove nothing.
                        subj, objn = (
                            {
                                normalization_key(str(row.get(f"{side}_{form}") or ""))
                                for form in ("name", "mention")
                            } - {""}
                            for side in ("subject", "object")
                        )
                        subj, objn = subj - objn, objn - subj
                        # Accept only when adjudicated roles match the proposed edge.
                        if supplier in subj and customer in objn:
                            direction_ok = True
                            direction_reason = "llm_direction_resolved"
                            row["direction_explicit"] = True
                        elif supplier in objn and customer in subj:
                            # The swapped edge is a new candidate: Mine -> Company is
                            # allowed, but Company -> Mine is not.
                            if ontology_enabled and not is_ontology_valid(
                                str(row.get("object_type")), "suppliesTo",
                                str(row.get("subject_type")), ontology,
                            ):
                                direction_reason = "flipped_direction_ontology_invalid"
                            else:
                                # Flip subject/object to match adjudicated direction.
                                for a, b in (
                                    ("subject_name", "object_name"),
                                    ("subject_id", "object_id"),
                                    ("subject_type", "object_type"),
                                    ("subject_mention", "object_mention"),
                                ):
                                    row[a], row[b] = row[b], row[a]
                                direction_ok = True
                                direction_reason = "llm_direction_flipped"
                                row["direction_explicit"] = True
                                row["validation_status"] = "repaired"
                                row["fact_id"] = row_fact_id(row)
                                row["expansion_relevant"] = is_expansion_relevant_fact(
                                    relation="suppliesTo",
                                    object_id=str(row.get("object_id") or ""),
                                    subject_type=str(row.get("subject_type") or ""),
                                    origin_entity=row.get("origin_entity"),
                                )
                    elif verdict.get("status") == "unsupported":
                        direction_reason = "ambiguous_supply_direction"
            trace_check(
                row, "direction", executed=True,
                decision="pass" if direction_ok else "fail", reason=direction_reason,
            )
            if not direction_ok:
                rejected_rows.append(_reject_row(row, "evidence", direction_reason))
                trace_skipped(row, "direction")
                continue
        else:
            row["direction_explicit"] = True
            trace_check(row, "direction", executed=False, decision="not_applicable",
                        reason="relation_is_not_suppliesTo")

        if _needs_evidence_check(row, config, repaired=repaired or row.get("validation_status") == "repaired"):
            row["_relation_policy"] = policy
            pending_evidence.append(row)
        else:
            trace_check(row, "semantic_entailment", executed=False,
                        decision="not_applicable", reason="selective_validation_not_required")
            row["evidence_validated"] = False
            row["validation_status"] = row.get("validation_status") or "accepted"
            accepted_rows.append(row)

    # Batched evidence checks.
    for start in range(0, len(pending_evidence), max(1, evidence_batch)):
        batch = pending_evidence[start:start + max(1, evidence_batch)]
        if llm is None:
            # Retain deterministic-only candidates for offline inspection without
            # asserting model entailment or allowing them to pass the frontier gate.
            for row in batch:
                if row.get("evidence_repair_status") == "succeeded":
                    row["evidence_repair_status"] = "failed"
                    row["evidence_repair_reason"] = "semantic_validation_unavailable"
                    rejected_rows.append(
                        _reject_row(
                            row,
                            "grounding",
                            "evidence_repair_semantic_unverified",
                        )
                    )
                    trace_check(
                        row, "semantic_entailment", executed=False, decision="fail",
                        reason="evidence_repair_semantic_unverified",
                    )
                    continue
                trace_check(row, "semantic_entailment", executed=False,
                            decision="not_instrumented",
                            reason="semantic_validator_unavailable")
                row["evidence_validated"] = False
                row["validation_status"] = "unchecked"
                accepted_rows.append(row)
            continue
        for row in batch:
            row["_semantic_validation_options"] = {
                "max_attempts": incomplete_batch_attempts,
                "retry_batch_size": incomplete_retry_batch,
                "supply_details": supply_details,
            }
            row["_audit_trace"] = audit
        decisions = _batch_evidence_validate(llm, batch)
        judge_model = getattr(llm, "model_name", None)
        for row in batch:
            row.pop("_semantic_validation_options", None)
            row.pop("_audit_trace", None)
        for row in batch:
            decision = decisions.get(row["candidate_fact_id"], "unclear")
            row["judge_model"] = judge_model
            if (
                resolve_unnamed_actor and decision == "supports"
                and row.get("relation") == "suppliesTo"
                and (side := _unidentified_side(llm, config, row, str(row.get("_context") or "")))
            ):
                trace_check(row, "actor_identity", executed=True, decision="fail",
                            reason="actor_not_identified", details={"side": side})
                rejected_rows.append(_reject_row(row, "evidence", f"actor_not_identified:{side}"))
            elif decision == "supports":
                trace_check(row, "semantic_entailment", executed=True,
                            decision="pass", reason="evidence_entailed")
                row["evidence_validated"] = True
                row["validation_status"] = row.get("validation_status") or "accepted"
                accepted_rows.append(row)
            elif decision == "contradicts" and row.get("judged_status") in CLOSED:
                # Read as a denial, but the reported status is an ending: keep the fact as
                # uncertain instead of losing the news that supply may have stopped.
                trace_check(row, "semantic_entailment", executed=True,
                            decision="indeterminate", reason="ending_read_as_contradiction")
                row["supply_status"] = UNCERTAIN
                row["validation_status"] = "unchecked"
                accepted_rows.append(row)
            elif decision == "unclear":
                # Optional second question to the judge; when it is off, an unclear fact is
                # kept in rejected_facts as evidence_not_entailed.
                from ..llm.adjudication import second_pass_evidence
                second = second_pass_evidence(llm, config, row)
                if second == "YES":
                    trace_check(
                        row, "semantic_entailment", executed=True,
                        decision="pass", reason="second_pass_evidence_entailed",
                        details={"first_pass": "unclear", "second_pass": second},
                    )
                    row["evidence_validated"] = True
                    row["validation_status"] = row.get("validation_status") or "accepted"
                    accepted_rows.append(row)
                else:
                    rejection_reason = (
                        "evidence_not_entailed"
                        if second in ("AMBIGUOUS", "DISABLED") else "evidence_contradicts"
                    )
                    trace_check(
                        row, "semantic_entailment", executed=True,
                        decision="fail", reason=rejection_reason,
                        details={"first_pass": "unclear", "second_pass": second},
                    )
                    rejected_rows.append(
                        _reject_row(
                            row, "evidence", rejection_reason,
                        )
                    )
            elif decision == "incomplete":
                trace_check(
                    row, "semantic_entailment", executed=True, decision="fail",
                    reason="semantic_validation_incomplete",
                    details={"policy": "reject_fail_closed"},
                )
                rejected_rows.append(
                    _reject_row(row, "evidence", "semantic_validation_incomplete")
                )
            else:
                trace_check(
                    row, "semantic_entailment", executed=True, decision="fail",
                    reason=("evidence_not_entailed" if decision == "unclear"
                            else "evidence_contradicts"),
                )
                rejected_rows.append(
                    _reject_row(row, "evidence", "evidence_contradicts")
                )

    for row in accepted_rows:
        if row.get("relation") == "suppliesTo":
            _settle_time(row)
        else:
            row.update(dict.fromkeys(_TIME_COLUMNS))
    accepted = pd.DataFrame(accepted_rows)
    if not accepted.empty:
        for column in QUALITY_FACT_COLUMNS:
            if column not in accepted.columns:
                accepted[column] = None
        accepted = accepted[QUALITY_FACT_COLUMNS]
    else:
        accepted = pd.DataFrame(columns=QUALITY_FACT_COLUMNS)
    rejected = pd.DataFrame(rejected_rows, columns=REJECTED_COLUMNS)
    repaired_n = (
        int((accepted.validation_status == "repaired").sum()) if not accepted.empty else 0
    )
    if len(accepted) or len(rejected):
        logger.info(
            "document validation accepted=%d rejected=%d repaired=%d",
            len(accepted), len(rejected), repaired_n,
        )
    return accepted, rejected


def persist_rejected(config: dict[str, Any], rejected: pd.DataFrame) -> None:
    if rejected is None or rejected.empty:
        return
    path = storage_path(config, "rejected_facts")
    _upsert_rejected(rejected, path)
