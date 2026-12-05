# Online SChain selection comparison

Use `config/online_selection_benchmark.yaml` to compare the existing rule-based SChain Legacy baseline with the existing Adaptive LinUCB policy. Both use native Expand with the same seed companies, LLM and tokenizer, validation settings, providers, and candidate ceilings. Legacy keeps its usual ranking, bulk retrieval, per-company limits, and diminishing-return rules. Adaptive uses title/snippet contexts, Skip, Snippet and Full Text, and native Snippet batching and online learning. Both processing is disabled.

Each arm starts from its own seed frontier with no imported facts. The config gives each arm 10,000,000 input tokens and 600 minutes of cumulative active runtime, with seed 42 and an Adaptive warm-up of 200 decisions. Expand searches tiers **0 through 5** because `max_tier: 6` places the exclusive cutoff at tier 6. The config supplies explicit tier-5 query templates.

## Server setup

Use one new writable workspace with enough storage for article bodies, model traces, and checkpoints. Its filesystem must support file locking and atomic replacement across Slurm sessions. Give the service account access to this directory and keep it private. The online cache stores extracted text and provenance. The arm traces store model prompts and responses.

Install the project's server and adaptive extras and provision the configured tokenizer, BGE embedding model and spaCy NER on the server. Use the same model, tokenizer and vLLM configuration for both jobs. The shipped config uses a 16,384-token context window including output allowance. The model endpoint must support that window. Use an experiment config overlay if the local endpoint or model paths need to differ from the included config, and use that same overlay for both arms and all resumes.

- `BRAVE_SEARCH_API_KEY` is required for the configured Brave backend. Google News RSS, GDELT and Wikipedia use public endpoints. Check provider access before creating the comparison workspace.
- `LLM_API_KEY` is required for `llm.provider: api` and optional for the shipped local vLLM configuration. `LLM_API_BASE_URL` can supply the endpoint when `llm.base_url` is unset. Supply credentials through the server environment or an untracked `.env`.

## Commands

From the repository root, set `WORKSPACE` to a new persistent experiment directory. Preserve that path for both policies and all resumes. Run Legacy first, then Adaptive against the same model service. These commands also work as the final `exec` command in a Slurm job script.

```bash
export WORKSPACE="$PWD/data/experiments/online-42"
CFG=config/online_selection_benchmark.yaml

# Start Legacy, then start Adaptive after Legacy has stopped.
.venv/bin/python -m schain.benchmark run --mode online-full-pipeline --config "$CFG" --workspace "$WORKSPACE" --policy legacy
.venv/bin/python -m schain.benchmark run --mode online-full-pipeline --config "$CFG" --workspace "$WORKSPACE" --policy adaptive_linucb

# Resume the individual arms with their current limits.
.venv/bin/python -m schain.benchmark run --mode online-full-pipeline --config "$CFG" --workspace "$WORKSPACE" --policy legacy --resume
.venv/bin/python -m schain.benchmark run --mode online-full-pipeline --config "$CFG" --workspace "$WORKSPACE" --policy adaptive_linucb --resume

# Extend either arm explicitly. Keep the original settings in CFG.
.venv/bin/python -m schain.benchmark run --mode online-full-pipeline --config "$CFG" --workspace "$WORKSPACE" --policy legacy --resume --extend-budget 15000000 --extend-minutes 900
.venv/bin/python -m schain.benchmark run --mode online-full-pipeline --config "$CFG" --workspace "$WORKSPACE" --policy adaptive_linucb --resume --extend-budget 15000000 --extend-minutes 900

# Export both reports and compare accepted graph growth at equal consumed input tokens.
.venv/bin/python -m schain.benchmark report --workspace "$WORKSPACE" --token-checkpoint 1000000 --token-checkpoint 5000000
```

For example, with the LLM service available from the job allocation, submit a bounded job using the cluster's required partition, account and resource options. If jobs have a shorter wall-time limit, set `--session-minutes` below that limit and resume later. The cumulative allowance stays in the experiment state.

```bash
sbatch --job-name=framewise-compare-legacy --time=10:10:00 --signal=B:TERM@180 \
  --wrap='exec .venv/bin/python -m schain.benchmark run --mode online-full-pipeline --config config/online_selection_benchmark.yaml --workspace "$WORKSPACE" --policy legacy'

# Submit after Legacy stops. Add --reset-prompt-cache if the configured local vLLM
# exposes the management endpoint and this experiment has exclusive use of it.
sbatch --job-name=framewise-compare-adaptive --time=10:10:00 --signal=B:TERM@180 \
  --wrap='exec .venv/bin/python -m schain.benchmark run --mode online-full-pipeline --config config/online_selection_benchmark.yaml --workspace "$WORKSPACE" --policy adaptive_linucb'
```

The optional `--reset-prompt-cache` flag issues one bounded vLLM management request before the first Adaptive session, without a model inference request. Use it only with an isolated endpoint that exposes this API. [vLLM cache management documentation](https://docs.vllm.ai/en/stable/serving/openai_compatible_server/#server-in-development-mode)

The runner serializes arms in a workspace. A Slurm termination signal requests a checkpointed stop. Give in-flight provider or model requests time to return. Resume restores the same model/checkpoint identity and excludes downtime from active runtime. For an abrupt kill, active time can be recovered only through the last durable activity record.

## Reports and interpretation

Each arm writes `report.json`, `report.csv`, `minutes.csv`, `candidates.csv` and `online_events.sqlite3` alongside its normal SQLite, Parquet, and audit artifacts. `minutes.csv` contains per-minute and cumulative counters on the active-runtime clock. Request durations can overlap. Use elapsed active time for wall-clock comparisons and compare cache-hit and cache-miss durations separately. `online_token_checkpoints.csv` compares the accepted graph recorded at or below each token checkpoint reached by both arms. Both effective configurations and the Legacy-first order are recorded in the experiment manifest. Shared retrieval and model caches can give the second arm a timing advantage.

The shared SQLite retrieval archive freezes provider outcomes, including successful empty responses and failures. Both arms can reuse only searches and downloads they request themselves. A failed cached request stays failed within that experiment. To compare under repaired provider access, start a new workspace. Provider problems are reported separately from genuine frontier exhaustion. The token ledger charges the configured tokenizer's input count before model I/O and records available provider-reported output usage separately. A stopped arm reports its actual consumption and stop reason. Accepted relations are system-validated unless independently labeled.
