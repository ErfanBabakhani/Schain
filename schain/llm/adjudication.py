"""Strong-LLM semantic adjudication for direction and unclear evidence.

Deterministic safety remains authoritative for quote grounding and ontology.
These judges only resolve genuine ambiguity; they never invent unsupported facts.
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
from pathlib import Path
from typing import Any, Optional

from json_repair import repair_json

from ..audit import prompt_hash
from ..config import storage_path
from ..kg.temporal import contains_name

logger = logging.getLogger(__name__)

DIRECTION_PROMPT = """\
Decide whether the evidence establishes a directional suppliesTo relation.

Proposed subject (claimed supplier): {subject}
Proposed object (claimed customer): {object}
Evidence quote:
\"\"\"{evidence}\"\"\"
Limited context:
\"\"\"{context}\"\"\"

Return JSON only:
{{
  "supported": true/false,
  "supplier": "name or null",
  "customer": "name or null",
  "status": "resolved|ambiguous|unsupported",
  "correct_relation": "suppliesTo|none",
  "reason": "short grounded reason"
}}

Rules:
- Use ONLY the supplied evidence/context. Do not use outside knowledge.
- suppliesTo means supplier → customer receiving supply inputs.
- A supply relation that has ended or has not started yet still counts.
  Judge who supplied whom, not whether it is still active.
- Distributor/reseller/aftermarket of a brand's parts is NOT suppliesTo the brand
  unless the brand is clearly the receiving customer.
- Partnership / collaboration / strategic pact without clear supplier roles =
  ambiguous or unsupported.
- If supplier/customer roles are clear for a real supply relationship, status=resolved.
- If a supply deal is mentioned but roles are unclear, status=ambiguous.
- If no supply relationship is established, status=unsupported and correct_relation=none.
"""

EVIDENCE_SECOND_PASS_PROMPT = """\
Does this exact evidence establish the proposed relation between these exact endpoints?

Subject: {subject} ({subject_type})
Relation: {relation}
Object: {object} ({object_type})
Evidence:
\"\"\"{evidence}\"\"\"

Answer JSON only:
{{
  "supported": true/false,
  "decision": "YES"|"NO"|"AMBIGUOUS",
  "correct_relation": "suppliesTo|owns|produces|locatedIn|none",
  "correct_direction": true/false/null,
  "reason": "brief grounded explanation"
}}

Rules:
- Use only the evidence. Do not invent facts from model memory.
- YES only if THIS subject --relation--> object is directly supported.
- A supply relation that has ended or has not started yet still counts.
  Judge who supplied whom, not whether it is still active.
- Distributor/reseller/aftermarket sales of a brand's parts to shops/consumers
  is NOT suppliesTo the brand unless the brand is clearly the receiving customer.
- Planned acquisition is NOT owns. Co-design/offer without manufacturing is NOT produces.
- If unsupported, set correct_relation to none (or the single relation that IS supported).
"""


def _cache_path(config: dict[str, Any], kind: str, key: str) -> Path:
    root = storage_path(config, "state_db").parent / "llm_adjudication" / kind
    root.mkdir(parents=True, exist_ok=True)
    return root / f"{key}.json"


def _parse_object(raw: str) -> dict[str, Any]:
    payload = json.loads(repair_json(raw))
    if not isinstance(payload, dict):
        raise ValueError("judge did not return a JSON object")
    return payload


UNNAMED_ACTOR_PROMPT = """\
Read the passage and answer one question about the marked sentence.
Return JSON only.

Passage:
{context}

Marked sentence:
{sentence}

Question: the marked sentence does not name the {role}. It uses a pronoun or a
description instead. Which company is meant?

Return:
{{
  "actor": "the words of the marked sentence that stand for the {role}",
  "company": "its name as written in the passage, or unknown",
  "quote": "the words of the passage that say this actor is that company, word
    for word, or empty"
}}

Rules:
- Use only the passage. Never use outside knowledge.
- "quote" must connect the actor to the company and contain the company's name:
  "ABC owns the Leipzig plant" explains "this plant". A sentence that only
  mentions a company does not. Without such words answer unknown.
- A plant, site or factory stands for a company only if the passage says which
  company owns or runs it.
- A company that sells software, equipment or services to a plant does not run it.
- The publisher or owner of the web page is not the answer unless the passage
  says so.
- If more than one company is possible, answer unknown.
"""


_SITES = (r"(?:plant|factory|factories|gigafactory|facility|facilities|site|mill|refinery|"
          r"smelter|foundry|mine|shipyard|works)s?")
_SITE = re.compile(rf"\b{_SITES}\b", re.I)
# Words that tie a site to its company. Selling it, or installing robots there, does not.
_RUNS_SITE = re.compile(
    r"\b(?:owns?|owned|owner|operat\w+|runs?|running|run|opens?|opened|acquired|bought)\b"
    rf"|(?:['\u2019]s?|\bits|\btheir)\s+(?:[\w-]+\s+){{0,4}}{_SITES}\b", re.I)


def _hash_key(*parts: str) -> str:
    return hashlib.sha256("|".join(parts).encode("utf-8")).hexdigest()[:24]


def _judge_identity(llm, prompt: str) -> tuple[str, str]:
    """A cached answer is valid only for the model and prompt that gave it."""
    return str(getattr(llm, "model_name", "")), prompt_hash(prompt)


def adjudicate_supply_direction(
    llm,
    config: dict[str, Any],
    *,
    subject: str,
    obj: str,
    evidence: str,
    context: str = "",
) -> dict[str, Any]:
    """LLM direction judge. Returns status resolved|ambiguous|unsupported."""
    retrieval = (config.get("expansion") or {}).get("retrieval") or {}
    if not retrieval.get("semantic_direction_adjudication", True) or llm is None:
        return {"supported": False, "status": "ambiguous", "reason": "adjudication_disabled",
                "supplier": None, "customer": None}
    prompt = DIRECTION_PROMPT.format(
        subject=subject, object=obj, evidence=evidence or "", context=(context or "")[:1200],
    )
    # The whole question: two texts that differ only at the end are two questions.
    key = _hash_key("direction", *_judge_identity(llm, DIRECTION_PROMPT), prompt)
    path = _cache_path(config, "direction", key)
    if path.exists():
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except (ValueError, OSError):
            pass
    previous = getattr(llm, "stage", None)
    judged = False
    try:
        if hasattr(llm, "stage"):
            llm.stage = "direction_judge"
        payload = _parse_object(llm.invoke(prompt).content)
        judged = True
    except Exception as error:  # noqa: BLE001
        logger.warning("direction adjudication failed: %s", error)
        payload = {
            "supported": False, "supplier": None, "customer": None,
            "status": "ambiguous", "reason": f"adjudication_error:{type(error).__name__}",
        }
    finally:
        if hasattr(llm, "stage") and previous is not None:
            llm.stage = previous
    status = str(payload.get("status") or "ambiguous").casefold()
    if status not in ("resolved", "ambiguous", "unsupported"):
        status = "ambiguous"
    result = {
        "supported": bool(payload.get("supported")) and status == "resolved",
        "supplier": payload.get("supplier"),
        "customer": payload.get("customer"),
        "status": status,
        "reason": str(payload.get("reason") or "")[:300],
    }
    # A failed call rejects this candidate now but is not a judgment to remember.
    if judged:
        try:
            path.write_text(json.dumps(result, indent=2), encoding="utf-8")
        except OSError:
            pass
    return result


def second_pass_evidence(
    llm,
    config: dict[str, Any],
    row: dict[str, Any],
) -> str:
    """Return YES / NO / AMBIGUOUS for an evidence_unclear candidate, or DISABLED.

    Off by default: asking the same judge again mostly turned unsupported relations
    into accepted ones. Set ``expansion.retrieval.evidence_second_pass`` to enable it.

    Semantic unsupported/ambiguous answers are final decisions — callers must not
    retry them as transport failures. The cached JSON also stores the full judge
    contract (supported, correct_relation, correct_direction, reason).
    """
    retrieval = (config.get("expansion") or {}).get("retrieval") or {}
    if not retrieval.get("evidence_second_pass", False):
        return "DISABLED"
    if llm is None:
        return "AMBIGUOUS"
    prompt = EVIDENCE_SECOND_PASS_PROMPT.format(
        subject=row.get("subject_name"),
        subject_type=row.get("subject_type"),
        relation=row.get("relation"),
        object=row.get("object_name"),
        object_type=row.get("object_type"),
        evidence=row.get("evidence") or "",
    )
    key = _hash_key("evidence", *_judge_identity(llm, EVIDENCE_SECOND_PASS_PROMPT), prompt)
    path = _cache_path(config, "evidence", key)
    if path.exists():
        try:
            return str(json.loads(path.read_text(encoding="utf-8")).get("decision") or "AMBIGUOUS")
        except (ValueError, OSError):
            pass
    previous = getattr(llm, "stage", None)
    decision = "AMBIGUOUS"
    judged = False
    payload: dict[str, Any] = {
        "supported": False,
        "decision": "AMBIGUOUS",
        "correct_relation": "none",
        "correct_direction": None,
        "reason": "",
    }
    try:
        if hasattr(llm, "stage"):
            llm.stage = "evidence_judge"
        parsed = _parse_object(llm.invoke(prompt).content)
        judged = True
        decision = str(parsed.get("decision") or "AMBIGUOUS").upper()
        if decision not in ("YES", "NO", "AMBIGUOUS"):
            decision = "AMBIGUOUS"
        correct_relation = str(parsed.get("correct_relation") or "none")
        if correct_relation not in ("suppliesTo", "owns", "produces", "locatedIn", "none"):
            correct_relation = "none"
        direction = parsed.get("correct_direction", None)
        if direction not in (True, False, None):
            direction = None
        # A YES that denies the same relation or direction elsewhere is not a YES.
        if decision == "YES" and (
            parsed.get("supported") is False
            or direction is False
            or parsed.get("correct_relation") not in (None, row.get("relation"))
        ):
            decision = "AMBIGUOUS"
        payload = {
            "supported": bool(parsed.get("supported")) if decision == "YES" else False,
            "decision": decision,
            "correct_relation": correct_relation,
            "correct_direction": direction,
            "reason": str(parsed.get("reason") or "")[:300],
        }
    except Exception as error:  # noqa: BLE001
        logger.warning("evidence second-pass failed: %s", error)
        decision = "AMBIGUOUS"
        payload["reason"] = f"adjudication_error:{type(error).__name__}"
    finally:
        if hasattr(llm, "stage") and previous is not None:
            llm.stage = previous
    if judged:
        try:
            path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        except OSError:
            pass
    return decision


def company_meant(
    llm, config: dict[str, Any], sentence: str, context: str, role: str,
) -> Optional[str]:
    """The company a sentence means by "it" or "the plant", or None when the text is unclear.

    The answer counts only with words of the passage that name the company and, when the
    sentence speaks of a plant, say that the company owns or runs a plant.
    """
    prompt = UNNAMED_ACTOR_PROMPT.format(context=context, sentence=sentence, role=role)
    key = _hash_key("actor", *_judge_identity(llm, UNNAMED_ACTOR_PROMPT), prompt)
    path = _cache_path(config, "actor", key)
    parsed: dict[str, Any] = {}
    if path.exists():
        try:
            parsed = json.loads(path.read_text(encoding="utf-8"))
        except (ValueError, OSError):
            pass
    if not parsed:
        previous = getattr(llm, "stage", None)
        try:
            if hasattr(llm, "stage"):
                llm.stage = "evidence_judge"
            parsed = _parse_object(llm.invoke(prompt).content)
            path.write_text(json.dumps(parsed, indent=2), encoding="utf-8")
        except Exception as error:  # noqa: BLE001
            logger.warning("the question who is meant failed: %s", error)
        finally:
            if hasattr(llm, "stage") and previous is not None:
                llm.stage = previous
    passage, place = " ".join(context.split()).casefold(), " ".join(sentence.split()).casefold()
    actor, company, quote = (
        " ".join(str(parsed.get(key) or "").split()) for key in ("actor", "company", "quote"))
    if not (actor and company and quote) or company.casefold() == "unknown":
        return None
    explained = (
        contains_name(place, actor.casefold()) and quote.casefold() in passage
        and contains_name(quote.casefold(), company.casefold())
        and (not _SITE.search(actor) or (_SITE.search(quote) and _RUNS_SITE.search(quote))))
    return company if explained else None
