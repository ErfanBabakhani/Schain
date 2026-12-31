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


def build_graph_schema(ontology: dict[str, Any]) -> GraphSchema:
    """Build the schema handed to the extractor.

    Every entity carries ``name``; every relation carries ``evidence``, the verbatim
    sentence supporting it, which is what makes an extracted fact auditable later.
    """
    node_types = [
        NodeType(label=label, properties=[PropertyType(name="name", type="STRING", required=True)])
        for label in ontology["entity_types"]
    ]
    relationship_types = [
        RelationshipType(label=label, properties=[PropertyType(name="evidence", type="STRING")])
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
Input text: "Arden Steel supplies coils to Luma Motors. Arden Steel operates a plant in Germany."
Output:
{"nodes": [
  {"id": "0", "label": "Company", "properties": {"name": "Arden Steel"}},
  {"id": "1", "label": "Company", "properties": {"name": "Luma Motors"}},
  {"id": "2", "label": "Location", "properties": {"name": "Germany"}}
],
"relationships": [
  {"type": "suppliesTo", "start_node_id": "0", "end_node_id": "1",
   "properties": {"evidence": "Arden Steel supplies coils to Luma Motors."}},
  {"type": "locatedIn", "start_node_id": "0", "end_node_id": "2",
   "properties": {"evidence": "Arden Steel operates a plant in Germany."}}
]}

Input text: "Northstar Cells manufactures battery modules. Arbor Mobility builds the A4 electric vehicle. Northstar Cells supplies modules to Arbor Mobility, but it does not manufacture the A4. Arbor Mobility could manufacture cells someday."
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
   "properties": {"evidence": "Northstar Cells supplies modules to Arbor Mobility, but it does not manufacture the A4."}}
]}

Input text: "AutoParts Plus distributes BMW replacement parts to repair shops."
Output:
{"nodes": [
  {"id": "0", "label": "Company", "properties": {"name": "AutoParts Plus"}},
  {"id": "1", "label": "Company", "properties": {"name": "BMW"}}
],
"relationships": []}

Input text: "Apollo Foods plans to acquire River Mill next year."
Output:
{"nodes": [
  {"id": "0", "label": "Company", "properties": {"name": "Apollo Foods"}},
  {"id": "1", "label": "Company", "properties": {"name": "River Mill"}}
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
Read the passage and extract a directed supply-chain graph.
Use only facts stated in the passage. Identify entities, then
scan the text once for every allowed relation type.

Allowed schema:
{schema}

Nodes
- Give each entity a unique string id, a label from the schema and
  properties.name exactly as written. Prefer specific names over categories.
- Company: a business or commercial organization. Person: an individual.
  Mine: an extraction site. Location: a geographic place.
- Product: a manufactured good, such as a vehicle model.
  Material: a production input, such as copper or battery modules.
  Use the role described in the passage.

Relationships
- Use type, start_node_id (source), end_node_id (target) and
  properties.evidence. Reuse node ids and follow the allowed patterns.
  Quote the complete supporting sentence verbatim for each relationship.
- suppliesTo: supplier → customer. In "X supplies Y to Z", link X to Z.
  A Company or Mine can supply a Company. Selection as a supplier
  or a firm delivery commitment counts.
- A reseller or distributor selling aftermarket parts for a brand
  does not supply that brand unless the brand or its manufacturing
  operation is the receiving customer.
- Partnership, investment, product use, servicing, samples, prototypes,
  qualification batches and talks alone do not establish supply.
- A failed bid or an unsigned proposal alone does NOT establish suppliesTo.
- owns: current ownership or control, including completed acquisitions
  and subsidiaries. Exclude plans, bids and investments without control.
- produces: actual current manufacturing. A component maker produces the component,
  not the customer's finished product. Exclude negated,
  hypothetical, planned or corrected claims. Sales, use, supply and
  co-design alone are insufficient.
- locatedIn: the entity has a physical base or facility there.
  Exclude partner, event and project locations. Resolve pronouns
  only when the referent is clear.
- Treat publishers as sources unless the passage describes their
  own activity. Omit unsupported links.

Output
Return exactly one valid JSON object with "nodes" and "relationships".
Use double quotes, no comments, no trailing commas and no Markdown.
Use [] for an empty array. Follow the examples below.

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
