# How the pipeline works

Reference for what SChain does to documents and to the graph. Setup and commands are in
the [README](../README.md); the frozen V1 scope is in
[PROJECT_DECISIONS.md](PROJECT_DECISIONS.md).

## The four modes

| Mode | Input | Path |
|---|---|---|
| `INGEST` | documents you already have | normalize → deduplicate → Prompt 1 → Prompt 2 → validation → facts → Neo4j `MERGE` (optional). No search. |
| `EXPAND` | seed companies | persistent frontier → tier-aware queries → retrieval → relevance and origin filters → Prompt 1 → Prompt 2 → ontology/evidence validation → facts → edge support → valid `suppliesTo` suppliers join the frontier at the next tier → Neo4j `MERGE` (optional), up to `max_tier`. |
| `HYBRID` | documents you already have, plus the company to start from (`--seed`) | `INGEST`, then `EXPAND` on the same checkpoint. See below. |
| `UPDATE` | the stored graph, and optionally new documents or a web search | only what is new is read; every state is computed again as of the day. See below. |

### HYBRID

`python -m schain hybrid --input docs/ --seed "BMW"` reads the documents first. The supply
relations they contain enter the tiers exactly like discovered ones, so a supplier of the
seed that only the documents name becomes Tier 1. Then the web search of `EXPAND` runs.

- **Names stay private.** A web search sends a company's name to the search providers. A
  company is searched only if you named it (`--seed`, `--allow-name`) or an accepted fact
  from a web page already contains it. The others stay queued, the run stops with
  `names_withheld`, and `hybrid_report.json` lists them under `names_not_searched`. Rerun
  with `--allow-name NAME` or `--search-private-names` to continue; nothing is read twice.
- **Evidence is labelled.** Every edge has `evidence_origin`: `documents`, `web` or `both`.
- **The report** (`data/hybrid/state/hybrid_report.json`) lists what the web confirmed (it
  says the same as the documents), says differently or leaves unclear, what it added, which relations changed state (for example `active` in the documents and `ended`
  with the web), and which companies had no known supplier before and after.

Both kinds of evidence count the same, and the dates decide the state of a relation. Search
effort is that of `EXPAND`; the gaps in the documents are reported. With `--fill-gaps N` they
are also searched first: companies without a known supplier, then up to N relations whose last
confirmation is over a year old, then those with one source.

Smoke, deep discovery, Colab and distributed runs are all `EXPAND` with a different
configuration; see [config/README.md](../config/README.md).

### UPDATE

`python -m schain update --as-of 2026-12-24 --input new_docs/ --search 10` continues the graph
of a `HYBRID` run. Each source is optional: without `--search` and `--discover` nothing is
sent to the internet, and without `--input` no document is needed.

1. **New documents.** A document read before is skipped. A file is known by its path inside
   the input folder and a page by its address. When its text has changed it is read as a new
   version. A sentence that was already in an older version keeps the day of that version, so
   an old page with a new footer cannot confirm a relation again. If the page still shows its
   first date, new sentences get the day on which we saw them, and keep it when the page is
   read again. A page that only lost or moved sentences is listed in the report and not read.
2. **Supplier lists.** A pair that is gone from the new version of a list is reported and
   changes nothing. With `complete: true` in the column file it becomes `uncertain`, never
   `ended`, and the list may then be empty. A list that could not be read is not compared, and
   the report names the rows that could not be read. A list with such a row takes nobody off;
   the next one without a gap is compared with the last one without a gap. When an older content of a list comes back,
   this counts as a new version of that day. A list that did not change confirms nothing.
3. **Search for known relations** (`--search N`). The N relations that nothing has confirmed
   or looked at for longest get one neutral query and one about an ending. With
   `relation_search.order: priority` four ranks count equally: this one, the place in the
   network, open doubt, and few sources. On made-up worlds the simple order was a little
   better in every setting, so it is the default. A tenth of the searches asks
   whether an important ended relation has started again (`ended_share`). The rules on
   private names are those of `HYBRID`, and both names must be public.
4. **New companies** (`--discover`) continues the search of `EXPAND`.
5. **The folder of the week** (`outputs/weekly/<day>/`) holds `graph.json`, the resilience
   report, `relations.json`, `searches.json`, and `changes.md` / `changes.json` with every
   change since the week before.

A week without news changes no relation. Running a week again asks the same searches from the
stored results and adds nothing. The day of the event, of the publication (`published_at`) and
of our first look (`observed_on`) are stored apart: `temporal.known_by: observed` builds the
graph as it could have been known here, the default as it could have been known to a reader.
In both cases every number about a past day, also the count of sources, leaves later news out.

`scripts/weekly_experiments.py` compares the temporal rule with the others in
`schain/weekly/rules.py`, "oldest first" with the priority order and a random choice, and our
limit of 90 days for an undated end with 30 and 180 days, on made-up worlds with a known truth.
`--seed` picks the world whose texts `--texts` writes: one world for choosing prompts, another one
for the final run.

## Expansion depth

Tier is **graph distance along `supplier --suppliesTo--> customer`**, never industrial
role: a mining company selling directly to an OEM is Tier 1, not a deep tier. Only
`suppliesTo` advances depth; `locatedIn`, `owns` and `produces` describe an entity without
adding any.

The default experiment has four OEM seeds and `max_tier: 5`: Tiers 0–4 are searched and
Tier 5 is terminal (stored, never searched). Per-tier document targets and maxima, the
per-run document ceiling (`expansion.max_documents`) and the wall-clock budget
(`runtime.max_minutes`) are all in the config files, and are cumulative across resumes.

## Retrieval sources

Four providers, all feeding **one** pipeline — there is no separate handling per source:

| Family | Providers | Default ceiling per query |
|---|---|---|
| News | Google News (RSS search), GDELT (DOC 2.0 API) | 10 and 16 candidates |
| General web | `general_web` — supplier/sourcing pages, press releases, investor relations, annual and sustainability reports, filings | 18 candidates |
| Reference | Wikipedia (MediaWiki search API) | 4 candidates |

News carries new supply agreements; the general web carries the older, more stable
sourcing information. `general_web` defaults to a DuckDuckGo backend needing no
credentials, and uses the official Brave Search API instead when `backend: brave` is set
and `BRAVE_SEARCH_API_KEY` is present. A failing or disabled provider never affects the
others; its query is recorded as failed and retried on the next run.

**Wikipedia has no special role.** It is a search provider like the others: a generated
query such as `"BMW" suppliers` goes to its search endpoint and the matching articles come
back. The pipeline never assumes the entity's own page is the document to fetch.

Limits are ceilings on candidates **per provider, per query** — not a target number of
relevant documents. Every candidate goes through the same path: URL dedup → cheap
title/snippet relevance check → origin relevance → ranking → full-text fetch where
possible → content dedup → Prompt 1. Aliases recorded by entity disambiguation for the
entity being expanded count as mentions of it throughout.

**Known limitation.** Google News RSS returns redirect/wrapper links, so an article body
often cannot be extracted. The document then falls back to title + snippet rather than
being dropped, and records which it was:

```text
content_source = full_text | title_snippet | file
```

visible in `data/processed/documents.parquet` and in the search-results layer. Extraction
from a headline simply yields fewer facts. V1 does not attempt to defeat the redirects —
no scraping stack, no browser automation.

## What one document may contribute

There is no per-document cap on facts. Prompt 1 extracts everything the usable text
evidences within the static ontology, so one document may yield two entities and one
relation, or a dozen entities and several relations. Long documents are split by the
configured chunking; after chunks are combined, repeated entities and facts collapse (a
fact id is derived from document, canonical endpoints, relation, evidence sentence and
reported event), and evidence is retained.

## Reading only a part of a long document

`chunk_selection` (off by default) picks chunks before extraction: `bm25` by words that announce
supply or a change of it, `random` as the control with the same limit. The opening of the
document and the neighbours of a chosen chunk are kept. What was left out is unexamined.

`scripts/retrieval_check.py` measures, without a model, how many of the sentences that prove a
label survive. It may be tried with the model only if it saves 30% of the text, loses at most
2 points of recall and misses no further ending, each time against the full reading of the same
texts. An ending is missed when none of its sentences is read. Reading half of the text, `bm25` keeps 99% of
the proofs when a short report is buried in 40,000 characters about other things, and 53% when
the whole document is about supply. So it fits annual reports, not news digests. Short documents
are always read completely.

## When a fact is accepted

A fact is accepted when the retrieved text explicitly supports it: **one valid source is
enough**. SChain does not require several independent websites to agree; multi-source
verification is disabled (`verification.enabled: false`, and `schain/verification.py` is
a no-op stub kept for imports).

A `suppliesTo` edge advances the frontier when the subject is a `Company`, the ontology
pattern is valid, evidence validation supports the relation, and the subject is not a
generic category phrase such as "chip suppliers" or a country. Title/snippet evidence counts when it is
explicit.

Source reputation (`config/source_reputation.yaml`, `schain/sources/reputation.py`) is
informational. Scores appear on documents, facts, evidence and the graph export, but they
never reject a fact, block an edge, change frontier eligibility or require full text; a
Google News wrapper may score `0` and still yield an accepted edge. Each exported edge
carries a quality object:

```json
"quality": {
  "status": "accepted",
  "verification_status": "not_required",
  "max_source_score": 94,
  "average_source_score": 72,
  "ontology_valid": true,
  "evidence_validated": true,
  "frontier_eligible": true,
  "contested": false
}
```

`support_count` is the number of unique accepted documents behind the semantic edge;
`independent_support_count` is deprecated and exported as `null`. URL, content-hash,
document-id and fact-id deduplication still run.

## What V1 does to the graph, exactly

After Prompt 1 and Prompt 2, four things happen and nothing else:

1. **MERGE node** — on `canonical_id`. A new canonical entity is created; an existing one
   is reused. Stable identity is preserved and properties are not blindly overwritten;
   aliases accumulate as a union.
2. **MERGE relationship** — a new structural relationship is created; an existing one is
   reused. Several documents supporting the same relationship do **not** produce several
   edges: `source_doc_ids` accumulates on the one edge.
3. **Persist evidence** — document id, source URL, evidence text, model and retrieval
   metadata, in the facts Parquet layer.
4. **Expand** — an eligible new `Company` discovered through `suppliesTo` enters the
   persistent frontier when its tier is within `max_tier`.

**MERGE means "do not duplicate canonical nodes and edges". It does not mean "update the
real world".** No edge, node or sentence is ever deleted or overwritten. If an older
document says CATL supplies BMW and a newer one reports the agreement ended, both stay as
evidence, and the state of the relation is computed from them as described next.

## Supply relations over time

Each accepted `suppliesTo` fact records what its sentence says: `supply_status` (`active`,
`started`, `planned_start`, `renewed`, `planned_end`, `ended`, `past_only`, or `uncertain`
when the extractor and the judge read an ending differently), the event date as written and
as a first/last day, and the publication date of the document. The evidence is always the
complete source sentence, taken from the document by code; the model's own quote is kept in
`original_evidence`.

`schain/kg/temporal.py` then computes the state of each relation as of one day
(`temporal.as_of`, today by default). The models never decide it:

| State | Meaning |
|---|---|
| `active` | supply is stated and no explicit ending outweighs it |
| `ending` | an end is announced and that day has not passed; without a date, for 90 days (`temporal.undated_end_days`), then `uncertain` |
| `ended` | a source states the end of the whole relation |
| `planned` | agreed or selected, deliveries not reported yet |
| `contested` | sources disagree after an ending |
| `uncertain` | only unclear evidence, or a planned end has passed without confirmation |

- Silence never ends a relation. It stays `active` with a `last_confirmed` date.
- Events are ordered by event date, else publication date, never by discovery order.
- The end of one product or contract does not end the relation, and a new supplier does not
  replace an old one unless the text says so.
- After an ending, only an explicit restart or renewal, or supply dated later, reopens the
  relation. Another page that just says "A supplies B" makes it `contested`: it may repeat
  old wording. Every later period (plan, ending, restart) follows the same rules.
- Only an ending that both models read ends a relation. "A supplied B in 2020" alone gives
  `uncertain`, and needs review when one of the models read an ending. An ending of unclear
  scope never ends the relation. When it is due and no newer supply is reported, the relation
  is `uncertain`.
- A renewal for a later date does not show supply before that date, and that the date has
  passed does not show that supply began. If nothing else is known, or if supply was announced
  to stop before that date, the relation is `uncertain` until a source reports supply.
- An event date is kept only if the evidence sentence states it, otherwise it stays empty.
  The answers of both models stay in `extracted_date` and `judged_date`.
- A publication date given later (`--document-date`) corrects a document that was already
  read, without asking the models again.
- An undated document supports the relation but leaves `last_confirmed` empty.

`edge_support.parquet` and each exported `suppliesTo` edge (`temporal`) carry the state,
its reason, `start_date`, `end_date`, `last_confirmed` and `needs_review`. Suppliers whose state
is not in `temporal.expandable_states` stay in the graph but are not searched further.
Neo4j relationships carry the status and dates of each sentence in `evidence_records` and,
written at the end of a run, the computed state with its day (`state_as_of`).

**Products and pauses.** With `temporal.read_products_and_changes: true` both models also say
what is supplied (`supplied_item`) and whether supply is `paused` or `reduced`. The state of each
product is kept next to the state of the relation (`products` in `edge_support` and in the graph
export); the end of one product closes that product only. Off by default, because both prompts
become longer. Facts from tables carry their product in any case.

## Resume, document by document

Every expensive stage records its completion in the state database, so nothing
expensive runs twice:

| Document state | Meaning | A resumed run does |
|---|---|---|
| `PENDING` | registered only | Prompt 1 |
| `EXTRACTED` | Prompt 1 done, output on disk | Prompt 2 onwards — Prompt 1 is **not** repeated |
| `RESOLVED` | facts written to Parquet | the Neo4j write only — no LLM call at all |
| `COMMITTED` | merged into Neo4j | skips the document |
| `FAILED` | Prompt 1 never completed | retries Prompt 1 |

The `EXPAND` frontier and every search query are persisted too, so a crash mid-run does
not re-issue searches or re-expand finished companies. An experiment's identity (seeds,
`max_tier`, model and generation settings, ingest and validation policy, ontology) is
recorded on the first run; resuming with a different identity is refused, while
operational limits may change and are recorded as config revisions.

## Retrieval audit manifest

Each `EXPAND` run writes `logs/retrieval_manifest_<run_id>.csv` — one row per candidate a
provider returned, including candidates that were deduplicated, judged irrelevant, failed
to fetch, or never reached the LLM. Columns cover the query and provider, title, URL,
domain, publication and retrieval time, snippet and content lengths, `fetch_status`,
`http_status`, `content_mode`, `dedup_status`, `relevance_status`, `llm_status` and a
short `error` code. Article text is not copied into it.

It is for audit and debugging only — SQLite and Parquet remain the source of truth, and
rows are keyed so a resumed run updates them instead of appending duplicates. A compact
summary (raw candidates, unique URLs, fetch outcomes, full-text vs snippet-only,
relevance, how many reached Prompt 1, per provider and per tier) is printed at the end of
every run.

## Optional audit trace

`SCHAIN_AUDIT_TRACE=1` writes one self-contained audit JSON beside each graph export
(`outputs/run.v1.json` gets `outputs/run.v1.audit.json`). It adds no model calls and
changes no decision. `SCHAIN_AUDIT_FULL_CONTENT=1` also stores source and chunk text, the
exact model inputs and responses, parsed graphs, evidence and resolution payloads. The
YAML equivalents are `audit.enabled` and `audit.capture_content`.

The JSON (schema version `1.0`) has sections for the run, configuration, documents,
chunks, LLM calls, extraction graphs, integrity checks, entity resolution, candidate,
accepted and rejected facts, validation decisions, repair attempts, relationship
outcomes, graph export, events, errors and a summary. The chronological `events` list is
the lossless source, and stable IDs join documents, chunks, LLM calls, facts and exported
edges. Anything the model interface does not expose, such as the raw HTTP body or token
usage, is marked unavailable rather than reconstructed. Events are journalled during the
run and the final JSON is assembled atomically; a failed run sets `run.complete: false`.

Full-content traces can contain confidential documents, prompts and responses: keep them
in the ignored `outputs/` directory and never commit them. Secrets in the configuration
are redacted.

## Evaluating extraction quality

`python -m schain evaluate` scores accepted relations against a held-out, fully labelled
gold file:

```json
{
  "documents": [
    {
      "doc_id": "actual-document-id",
      "triples": [
        {"subject_id": "actual-supplier-canonical-id", "relation": "suppliesTo", "object_id": "actual-customer-canonical-id"}
      ]
    },
    {"doc_id": "actual-negative-document-id", "triples": []}
  ]
}
```

Label every ontology-allowed relation in each included document, including documents
with none, and keep these documents out of prompt tuning. Then:

```bash
python -m schain evaluate --config config/ingest.yaml --gold path/to/gold.json --output outputs/evaluation.json
```

It reports exact directed precision, recall and F1. Duplicate evidence does not inflate
the score, and predictions in documents outside the gold set are excluded. It does not
judge isolated entities, source truth or temporal validity. `python -m schain validate`
is different: it measures overlap with an external reference dataset (see
[EXTERNAL_DATASETS.md](EXTERNAL_DATASETS.md)), not precision.

## Products over time

For `produces` no model is asked about time. Fixed rules read the evidence sentence
(`schain/kg/production.py`): "will build ... from 2028" is `planned`, "stopped making ..." is
`ended`, "denied that it makes ..." is `uncertain`, anything else is `active`. The end at one
plant or in one country does not end the product. `temporal.production_states: false` turns this
off.

## Experiments that need a GPU

`python scripts/gpu_day.py --texts TEXTS` prints the plan and starts nothing without `--go`.
First it compares every text with the hash in its label file and stops if one differs. The runs
change one thing at a time:

- the small and the large reader, each checking itself and with the separate judge;
- no second reading of the sentences (only the fixed rules; the reader still merges names), and
  a zero-shot baseline;
- each addition to the prompts alone, and both;
- the same texts with invented company names, the choice of chunks on long texts, and the
  made-up weeks.

`--smoke` does each labelled run on two texts, to see that the models start and answer. Each run
has its own storage, reads only the texts of its part, and is not repeated after a stop. When
the code, a model, a setting, a text or a label has changed, the old result is moved to `old` and
the run is done again. A run in which a model did not answer for some text gives no result. One
repeat is the default; `--only NAME --repeats 3` adds repeats where two runs are close.

Each run keeps every question and answer of the models and records its time, its model calls and
the largest GPU memory of its own servers. The models run on vLLM; with `SCHAIN_GGUF_DIR` set they
run on llama.cpp with compressed weights, and the results carry the names and the checksums of
those files. The final states are read on one fixed day in every run.

The main scores are counted over all labels: F1 of the relations, F1 of the statuses, F1 of the
products, and the accuracy of the final states. An event that a run leaves as `uncertain` counts
as found and is never right; `found_as_uncertain` says how many there were. Scores that look only at the relations a run
found are kept under `conditional`, because a run that finds less can look better there.
Everything is chosen on the "tune" part of the labels. `--final NAME` then runs the chosen one,
the old system and the baseline on the "test" part, and refuses a second choice.

## Resilience analysis

`python -m schain analyze --input <graph JSON> --output <folder>` reads an exported graph and
writes `resilience.md`, `resilience.json`, `companies.csv` and a chart. It answers which
companies are the only known link for others, what is left when suppliers or whole regions
fail, which relations should be checked first, and whether errors in the graph would change the
ranking. The weekly report also follows last week's suppliers as a fixed group, because one that
leaves the graph would otherwise leave the numbers too. Ended, planned and paused
relations are left out; `contested` and `uncertain` ones count only in scenarios of their
own. If there are contested relations, the failures are also given with them, next to the main
numbers and never mixed into them. `schain/analysis/flows.py` does the same for weighted tables with one layer, where
paths and betweenness say nothing. [SOURCES.md](SOURCES.md) lists where each measure comes
from and which rules are our own.

## Tables and Word files

`ingest` and `hybrid` also read `.docx`, `.xlsx` and `.csv`. Word text keeps its order, with
table rows as lines. For Excel and CSV no model runs. A file next to the table,
`orders.xlsx.columns.yaml`, says which column is the supplier, the customer and so on; the
format is described in `schain/tabular.py`. Without it the table is refused, because a
guessed column could turn customers into suppliers. `python -m schain analyze --describe
orders.xlsx` prints the column names and no data.

Each supplier, customer and product gives one fact. Its evidence is the latest row, with
file name and row number, its quantity is the sum, and the date of that row counts as the
last confirmation. Rows that cannot be read are listed by number in the run summary.
`python -m schain analyze --table orders.xlsx` reports concentration and what is lost when a
supplier, or a port or route named under `groups`, fails. `--fail port=NAME` adds a scenario;
repeat it for things that fail together. It says who is hit and how much the other suppliers
could replace if each delivered 10, 25, 50 or 100% more than now.

## Weekly grain graphs

`python -m schain grain` builds one graph per week of U.S. grain exports from USDA's
inspections table: export region to country, one edge per grain, with tonnes and carriers.
`examples/grain/` holds eight weeks of 2024, 2025 and 2026; `--download FIRST:LAST` fetches
others. With `--events` the model reads USDA's weekly news. An event is kept only with a
sentence that stands in the text. It is linked to a region, grain or country that this
sentence or the title names, and enters the graph of the week in which it was published. A
restriction, a tariff or a rule stays until its end, or for 90 days if none is stated; a sale
or a weekly price does not. A later recovery at the same place marks it as perhaps over, and an
event that starts later is listed as planned. Forecasts, estimates and proposals are stored but
enter no graph.
`insights.md` puts news and changes side by side and claims no cause.

## Inspecting the graph in Neo4j

Use Neo4j Browser at http://localhost:7474.

```cypher
// the supply network
MATCH (supplier:Company)-[r:suppliesTo]->(customer:Company)
RETURN supplier.name, customer.name, r.evidence LIMIT 50;

// who supplies BMW
MATCH (s)-[:suppliesTo]->(c:Company {canonical_id: 'company:bmw'}) RETURN s.name;

// entities and their recorded aliases
MATCH (e:Entity) RETURN labels(e), e.name, e.aliases LIMIT 50;

// which documents support an edge
MATCH ()-[r:suppliesTo]->() RETURN r.evidence, r.source_doc_ids LIMIT 25;
```

## Design notes

- **Reused from neo4j-graphrag 1.19.0**: `FixedSizeSplitter`, `LLMEntityRelationExtractor`
  (Prompt 1), `GraphSchema`, `PdfLoader`, `OpenAILLM`, and the official Neo4j driver.
  `SimpleKGPipeline` is not used: it mandates an embedder and a chunk-embedding stage that
  V1 has no use for.
- **Custom Neo4j writer.** The library's `Neo4jWriter` issues `CREATE` and relies on a later
  resolver pass (`apoc.refactor.mergeNodes`) to collapse duplicates.
  [PROJECT_DECISIONS.md](PROJECT_DECISIONS.md) §9 requires the opposite: canonical ids
  plus `MERGE`, so a duplicate is never created. APOC is not required.
- **Custom Prompt 2.** The library ships exact/fuzzy/spaCy resolvers, not an LLM
  disambiguator. Four stages run cheapest-first: the persisted resolution cache,
  deterministic normalization (case, punctuation, accents, legal suffixes), the known-alias
  map in `config/ontology.yaml`, and only then one LLM call per entity type.
- **Stable canonical ids.** A group's canonical name is the longest mention in it, not
  whatever the model calls it, and a group reaching an already-known entity reuses that
  entity's id. Repeated runs therefore cannot produce duplicate nodes.
- **Two independent JSON controls.** `llm.json_mode` asks the server for guaranteed
  parseable JSON and applies to both prompts. `llm.structured_output` additionally
  constrains Prompt 1 with the full JSON schema. It is on by default and needs a grammar
  backend on the server.
- **Two readings of time.** The extractor and the judge state the status of a supply
  relation independently: the judge is not shown the extractor's answer. An ending counts
  only when both see it; otherwise the fact is kept as `uncertain` and closes nothing.
  `judge_llm` lets a second model do the judging.
- **No lexical graph in Neo4j.** `create_lexical_graph=False`, so Neo4j holds only the
  static ontology; the evidence trail lives in the facts Parquet layer.

## Code layout

```text
schain/
├── __main__.py             CLI: ingest | expand | hybrid | update | export | view | analyze | grain | validate | evaluate
├── config.py               config loading, include merge, search-limit precedence
├── pipeline.py             the per-document path shared by both modes
├── ingest.py               INGEST driver
├── hybrid.py               HYBRID driver: INGEST, then EXPAND, then the comparison report
├── documents.py            loading, normalization, hashing, raw/normalized layers
├── tabular.py              Excel and CSV tables as facts, without a model
├── names.py                deterministic name normalization and canonical ids
├── ontology.py             static ontology -> GraphSchema, and Prompt 1
├── state.py                SQLite checkpoint/resume state
├── state_backend.py        local SQLite versus distributed PostgreSQL state
├── run_config.py           experiment identity, safe config snapshots, provenance
├── checkpoint.py           atomic writes for expensive intermediate results
├── durable.py              durable snapshots for ephemeral runtimes (Colab)
├── async_runtime.py        one long-lived event loop for async clients
├── audit_trace.py          optional run-scoped audit trace
├── graph_export.py         frontend-ready semantic graph JSON (derived artifact)
├── viewer.py               offline HTML graph explorer (assets in viewer_assets/)
├── verification.py         no-op stub (multi-source verification removed)
├── llm/                    provider factory (vLLM or a hosted OpenAI-compatible API)
├── kg/                     extraction, resolution, validation, facts, support, writer
├── sources/                retrieval providers, ranking, origin relevance, reputation
├── expansion/              frontier, tier queries, escalation, budgets, the EXPAND loop
├── distributed/            PostgreSQL leases, outbox and maintenance for many workers
├── analysis/               resilience metrics, disruption tests and their report
├── weekly/                 UPDATE driver, versions, targeted search, made-up world, experiments
├── retrieval/              choice of chunks before extraction, and its check without a model
├── grain/                  weekly graphs of U.S. grain exports from USDA tables and news
└── validation/             external reference comparison and gold-set evaluation
```

Outside the package: `config/` (see [config/README.md](../config/README.md)),
`scripts/` (the GPU server runner, status and preflight; the experiments), `notebooks/` (Colab),
`examples/` and `demo/` (standalone graph explorers), and `tests/`. Everything under
`data/` and `outputs/` is generated and gitignored.

Keep modules narrow: `sources/` only retrieves and scores domains, `llm/` only builds the
model client, `kg/` holds extraction through the idempotent writer, `expansion/` decides
what is processed next, `state.py` only persists, and `pipeline.py`, `ingest.py` and
`expansion/loop.py` orchestrate. The package lives in `schain/` rather than `src/` so that
`python -m schain` works as the CLI.
