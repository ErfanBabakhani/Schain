"""The V1 static ontology and Prompt 1.

Entity types, relation types and the allowed (source, relation, target) patterns are
declared in ``config/ontology.yaml`` so they are stated once, in one readable place.
They are static for V1: nothing here grows the ontology at runtime.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Optional

from neo4j_graphrag.components.schema import (
    GraphSchema,
    NodeType,
    PropertyType,
    RelationshipType,
)
from neo4j_graphrag.generation.prompts import ERExtractionTemplate

from .config import REPO_ROOT, _read_yaml, resolve_path

DEFAULT_ONTOLOGY_PATH = REPO_ROOT / "config" / "ontology.yaml"


def load_ontology(config: Optional[dict[str, Any]] = None) -> dict[str, Any]:
    """Load the ontology block, from the path named in ``config.ontology_file``."""
    if config and config.get("ontology"):
        ontology = config["ontology"]
    else:
        path = resolve_path((config or {}).get("ontology_file", DEFAULT_ONTOLOGY_PATH))
        ontology = _read_yaml(Path(path)).get("ontology", {})

    missing = [key for key in ("entity_types", "relation_types") if not ontology.get(key)]
    if missing:
        raise ValueError(f"ontology is missing {', '.join(missing)}")
    return ontology


# Extra answers about a supply relation, see SupplyDetailsTemplate.
SUPPLY_DETAILS = ("supplied_item", "change", "change_date")


def build_graph_schema(ontology: dict[str, Any], supply_details: bool = False) -> GraphSchema:
    """Build the schema handed to the extractor.

    Every entity carries ``name``; every relation carries ``evidence``, the verbatim
    sentence supporting it, which is what makes an extracted fact auditable later.
    """
    node_types = [
        NodeType(label=label, properties=[PropertyType(name="name", type="STRING", required=True)])
        for label in ontology["entity_types"]
    ]
    relationship_types = [
        RelationshipType(
            label=label,
            properties=[
                PropertyType(name=name, type="STRING")
                for name in (
                    ("status", "event_date", "event_phrase",
                     *(SUPPLY_DETAILS if supply_details else ()), "evidence")
                    if label == "suppliesTo" else ("evidence",)
                )
            ],
        )
        for label in ontology["relation_types"]
    ]
    patterns = tuple(tuple(pattern) for pattern in ontology.get("patterns", []) or [])
    return GraphSchema(
        node_types=node_types,
        relationship_types=relationship_types,
        patterns=patterns,
    )


def render_schema(schema: dict) -> str:
    """Render the schema as a short readable block instead of a raw dict dump.

    The library passes ``schema.model_dump()`` into the prompt, which is verbose and
    hard to read. Compacting it keeps the prompt reviewable by a human and shorter.
    """

    def props(entry: dict) -> str:
        names = [p["name"] for p in entry.get("properties", [])]
        return f"({', '.join(names)})" if names else ""

    lines = ["Node labels:"]
    for node in schema.get("node_types", []):
        lines.append(f"  {node['label']}{props(node)}")
    lines.append("Relationship types:")
    for rel in schema.get("relationship_types", []):
        lines.append(f"  {rel['label']}{props(rel)}")
    patterns = schema.get("patterns", ())
    if patterns:
        lines.append("Allowed patterns:")
        for pattern in patterns:
            # model_dump() turns each pattern into a dict; a plain tuple is also accepted.
            if isinstance(pattern, dict):
                source, relation, target = (
                    pattern["source"],
                    pattern["relationship"],
                    pattern["target"],
                )
            else:
                source, relation, target = pattern
            lines.append(f"  ({source})-[:{relation}]->({target})")
    return "\n".join(lines)


# Worked examples for Prompt 1 — positive cases and near-miss non-relations.
EXTRACTION_EXAMPLES = """\
Input text: "CATL supplies battery cells to BMW. CATL operates a plant in Germany."
Output:
{"nodes": [
  {"id": "0", "label": "Company", "properties": {"name": "CATL"}},
  {"id": "1", "label": "Company", "properties": {"name": "BMW"}},
  {"id": "2", "label": "Location", "properties": {"name": "Germany"}}
],
"relationships": [
  {"type": "suppliesTo", "start_node_id": "0", "end_node_id": "1",
   "properties": {"status": "active", "event_date": "", "event_phrase": "supplies", "evidence": "CATL supplies battery cells to BMW."}},
  {"type": "locatedIn", "start_node_id": "0", "end_node_id": "2",
   "properties": {"evidence": "CATL operates a plant in Germany."}}
]}

Input text: "Northstar Cells manufactures battery modules. Arbor Mobility builds the A4 electric vehicle. Northstar supplies modules to Arbor, but it does not manufacture the A4. Arbor could manufacture cells someday."
Output:
{"nodes": [
  {"id": "0", "label": "Company", "properties": {"name": "Northstar Cells"}},
  {"id": "1", "label": "Material", "properties": {"name": "battery modules"}},
  {"id": "2", "label": "Company", "properties": {"name": "Arbor Mobility"}},
  {"id": "3", "label": "Product", "properties": {"name": "A4 electric vehicle"}}
],
"relationships": [
  {"type": "produces", "start_node_id": "0", "end_node_id": "1",
   "properties": {"evidence": "Northstar Cells manufactures battery modules."}},
  {"type": "produces", "start_node_id": "2", "end_node_id": "3",
   "properties": {"evidence": "Arbor Mobility builds the A4 electric vehicle."}},
  {"type": "suppliesTo", "start_node_id": "0", "end_node_id": "2",
   "properties": {"status": "active", "event_date": "", "event_phrase": "supplies", "evidence": "Northstar supplies modules to Arbor, but it does not manufacture the A4."}}
]}

Input text: "AutoParts Plus is a distributor of BMW replacement parts for independent repair shops."
Output:
{"nodes": [
  {"id": "0", "label": "Company", "properties": {"name": "AutoParts Plus"}},
  {"id": "1", "label": "Company", "properties": {"name": "BMW"}}
],
"relationships": []}

Input text: "Apollo Funds plans to acquire BatteryCo next year."
Output:
{"nodes": [
  {"id": "0", "label": "Company", "properties": {"name": "Apollo Funds"}},
  {"id": "1", "label": "Company", "properties": {"name": "BatteryCo"}}
],
"relationships": []}
"""


class SupplyChainERTemplate(ERExtractionTemplate):
    """Prompt 1 - schema-constrained entity and relation extraction.

    Extends the library template with supply-chain framing, explicit ontology
    relation meanings, and the evidence requirement. The ``{schema}``,
    ``{examples}`` and ``{text}`` placeholders are required by the library.
    """

    DEFAULT_TEMPLATE = """\
Extract a supply-chain knowledge graph. Return JSON only:
{{"nodes": [{{"id": "0", "label": "Company", "properties": {{"name": "CATL"}}}},
{{"id": "1", "label": "Company", "properties": {{"name": "BMW"}}}}],
"relationships": [{{"type": "suppliesTo", "start_node_id": "0", "end_node_id": "1",
"properties": {{"status": "active", "event_date": "", "event_phrase": "supplies", "evidence": "CATL supplies battery cells to BMW."}}}}]}}

Allowed schema:
{schema}

ONTOLOGY RELATION MEANINGS (exact; do not stretch meanings):

suppliesTo (A → B):
- Means A is a supplier/vendor providing a product, component, material, or other
  supply input TO B as the customer/recipient in the supply chain.
- Direction is always supplier → customer.
- Evidence must establish that B receives / is supplied by A (for example:
  "A supplies components to B", "B selected A as a supplier",
  "A will deliver parts to B plants").
- Do NOT use suppliesTo for: partnership, collaboration, strategic alliance,
  cooperation, investment, generic commercial association, using a product,
  selling a branded product in the market, being a reseller/distributor/stockist
  of replacement/aftermarket parts, retailing parts FOR a brand's vehicles to
  shops/consumers, or servicing products.
- Critical: "A sells BMW parts" or "A is a distributor of BMW parts" usually means
  A sells parts for BMW vehicles to the aftermarket — NOT that A supplies BMW.
  Only create A --suppliesTo--> BMW when BMW / BMW Group / its manufacturing
  operation is clearly the receiving customer.
- Sample shipments, prototypes, C-samples, qualification/evaluation batches, or
  prospective supply talks alone do NOT establish commercial suppliesTo.
- A bid, tender or order that was lost or never signed is NOT suppliesTo.

TIME STATUS (required for every suppliesTo):
- Extract the relationship even if it has ended, is ending, or has not started.
  Direction stays supplier → customer, whichever side ended it.
- Add to "properties":
  "status", exactly one of:
    active         supply is happening now
    started        the text says deliveries have begun
    planned_start  agreed, announced or selected, not yet delivering
    renewed        an existing supply contract was extended
    planned_end    supply will stop at a future time
    ended          supply stopped, was cancelled, or was replaced
    past_only      described only as past, no ending event stated
  "event_date": the date given for that status, as written; "" if none.
    For a finished period give its last date. Never guess a date.
  "event_phrase": the few words of the text that state the status.
  "evidence": the complete sentence, word for word.
- If the text reports two events for one pair (selected, later cancelled),
  return one relationship per event.
- A new supplier, a dispute or a bankruptcy alone does not mean "ended".
  A temporary stop (strike, fire, suspension) is still "active".
  Buying less or a price change is still "active".

owns (A → B):
- Means CURRENT ownership or control of B by A.
- Accept completed acquisition / subsidiary / controlled-by language.
- Do NOT use owns for: proposed/announced/planned acquisition, agreement to
  acquire, bid, investment without control, partnership, employment, management.

produces (A → B):
- Means A actually manufactures / produces / makes B.
- Extract each explicit current manufacturing statement, including "manufactures",
  "makes", "builds", "fabricates", and "produces", even when the same passage also
  contains suppliesTo, locatedIn, or owns facts.
- A component maker produces the component, not the customer's final vehicle.
- Negated, hypothetical, planned, corrected, or explicitly discredited manufacturing
  claims do not establish a positive produces relation.
- Do NOT use produces for: uses, sells, distributes, offers, integrates,
  co-designs, develops jointly, buys, supplies, advertises, or merely lists B
  in a product ecosystem — unless manufacturing is explicitly established.

locatedIn (A → Location):
- Means A itself has an established physical / headquarters / facility location.
- Do NOT attach a location because the article mentions it, a partner is there,
  a project/event happened there, or an acquisition target is based there.
- Resolve pronouns ("the company") only when the antecedent is unambiguous.
  If multiple organizations are possible, omit locatedIn.

Additional rules:
- Extract only facts stated in the input text. Never use outside knowledge.
- Use the entity name as written; do not expand or abbreviate it.
- In "X supplies Y to Z", the relationship is X suppliesTo Z (Y is product/material).
- Vehicle model names (BMW i7, Tesla Model 3) are Product, not Company.
- A Product or Material is NEVER a suppliesTo customer.
- If the text only supports partnership / distribution / investment / planned
  acquisition / co-design / usage, and NO ontology relation fits: output NO
  relationship for that pair. Do not force the closest ontology type.
- Publisher names in titles/bylines are provenance, not actors, unless the
  evidence describes their own supply-chain activity.
- Prefer specific named organizations over category phrases.
- Before returning, scan the text once for every allowed relation type. Do not stop
  after finding supply relationships; include all independently supported facts.
- Every relationship must include an "evidence" property with the verbatim
  supporting sentence from the input text.
- Assign unique string ids to nodes and reuse them in relationships.
- Skip anything that does not fit the allowed labels, types and patterns.
- Return the JSON object alone, with no backticks and no commentary.

Examples:
{examples}

Input text:

{text}
"""

    def format(self, *args, **kwargs):  # type: ignore[override]
        """Compact the schema dict the extractor passes in before rendering."""
        schema = kwargs.get("schema")
        if isinstance(schema, dict):
            kwargs["schema"] = render_schema(schema)
        return super().format(*args, **kwargs)


def reworded(text: str, *changes: tuple[str, str]) -> str:
    """The prompt with some passages replaced; an error if one of them is not there."""
    for old, new in changes:
        if old not in text:
            raise ValueError(f"the prompt no longer contains {old[:60]!r}")
        text = text.replace(old, new)
    return text


RENEWED_OR_KEPT = ("an existing supply contract was extended",
                   "a supply contract was extended, or a decision to end it was withdrawn")


class SupplyDetailsTemplate(SupplyChainERTemplate):
    """Prompt 1 that also asks what is supplied and whether supply is paused or reduced."""

    DEFAULT_TEMPLATE = reworded(
        SupplyChainERTemplate.DEFAULT_TEMPLATE,
        RENEWED_OR_KEPT,
        ("""  "evidence": the complete sentence, word for word.
""", """  "supplied_item": the product, material or part that A supplies to B, in the words of
    that sentence; "" if the sentence does not name it.
  "change": "paused" if the sentence reports a temporary stop, "reduced" if it reports
    that B gets less than before, otherwise "".
  "change_date": the date given for that change, as written; "" if none.
  "evidence": the complete sentence, word for word.
"""),
        ("""  return one relationship per event.
""", """  return one relationship per event. If a sentence says different things about two
  products, return one relationship per product.
"""),
        ('"event_phrase": "supplies", "evidence"',
         '"event_phrase": "supplies", "supplied_item": "battery cells", "change": "", '
         '"change_date": "", "evidence"'),
    )


SUPPLY_DETAILS_EXAMPLES = reworded(
    EXTRACTION_EXAMPLES,
    ('"event_phrase": "supplies", "evidence": "CATL',
     '"event_phrase": "supplies", "supplied_item": "battery cells", "change": "", '
     '"change_date": "", "evidence": "CATL'),
    ('"event_phrase": "supplies", "evidence": "Northstar',
     '"event_phrase": "supplies", "supplied_item": "modules", "change": "", '
     '"change_date": "", "evidence": "Northstar'),
)
