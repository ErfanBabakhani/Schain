# Sequential multi-action SChain

`aligned_linucb` implements the singleton, immediate-feedback selector in §5 of `SChain_Multi_Action_Alignment.pdf`. Offline diagnostics use Theorems 1 and 2 of `SChain_Theorem_M_Gap_Closure.pdf`. Existing Legacy is SChain's rule-based baseline. Existing `adaptive_linucb` retains its candidate-level queue, fixed confidence coefficient, warm-up, and native snippet batching.

## Known-charge replay

`theory-replay` runs without an LLM, tokenizer, or network. A SHA-256 sealed JSON manifest defines K, the fixed global budget, an initial graph by origin, arrival IDs and order, cheap candidate metadata, eligible modes and positive integer charges. It also supplies a resolved outcome for each pair. The runner makes available only the current menu's metadata and reveals the selected outcome after the decision is checkpointed. Every run creates its own graph, learner, journal and budget. IDs are consumed within an arrival, including all of a purchased document's alternative modes. Evidence is namespaced by origin.

The outcome contract is `completed` with explicit added or removed eligible keys, or `failed_zero` with confirmed absence of graph effects. Both pay the declared charge. Charges are labeled `synthetic` or `permanently_charged_reservation`. The runtime never reports these as measured LLM input tokens. Archived feature vectors must supply all eight coordinates. Optional archived organization mentions and 384-dimensional embeddings allow the last two novelty features to react to purchases. Live mode computes the features with the existing BGE and NER code.

From the repository root, use a new writable directory for reproducible offline fixtures.

```bash
PY=.venv/bin/python
CFG=config/aligned_theory_benchmark.yaml
OUT="$PWD/data/experiments/aligned-synthetic"

"$PY" -m schain.benchmark theory-fixture --kind additive --batches 4 --output "$OUT/additive.json"
"$PY" -m schain.benchmark run --mode theory-replay --config "$CFG" --dataset "$OUT/additive.json" \
  --workspace "$OUT/runs" --policy aligned_linucb --seed 42 --replay-order shuffled --parameter-norm-bound 1
"$PY" -m schain.benchmark run --mode theory-replay --config "$CFG" --dataset "$OUT/additive.json" \
  --workspace "$OUT/runs" --policy sequential_aligned_linucb --seed 42 --replay-order shuffled --parameter-norm-bound 1
"$PY" -m schain.benchmark theory-diagnostics --dataset "$OUT/additive.json" \
  --run-dir "$OUT/runs/theory-replay/seed-42-shuffled-aligned_linucb" --output "$OUT/additive-diagnostics.json" --exact-oracle
"$PY" -m schain.benchmark report --workspace "$OUT/runs"

"$PY" -m schain.benchmark theory-fixture --kind counterexample --batches 3 --output "$OUT/counterexample.json"
"$PY" -m schain.benchmark theory-diagnostics --dataset "$OUT/counterexample.json" \
  --output "$OUT/counterexample-diagnostics.json" --exact-oracle
```

Use the same run command with `--resume` after interruption. Repeat with another seed or `--replay-order chronological` to create a different run. The constant bound of 1 in the additive fixture covers its known bias-only coefficients. Supply a justified parameter-norm bound, scalar or per action in YAML, for other theoretical claims. The overlap, periodic and stationary fixtures are stress cases for diagnostics, with no realizability assertion. `sequential_aligned_linucb` gets one document at a time and uses the same arrival clock. `legacy` and `adaptive_linucb` in this replay are fixed-charge adapters for their ranking or score rules. Their exact retrieval and LLM batching paths run in the online experiment. There is no AUPD comparison.

The exact tiny oracle knows the supplied deterministic-mark law and maximizes causal clipped credit under the *same* manifest charges. In shuffled replay it averages over the next revealed menu before optimizing its actions. It uses no realized future permutation. It supports up to eight arrivals and 18 opportunities with graph additions. The singleton counterexample gives the greedy control exact instantaneous marginal credit. The oracle can buy the two complementary documents each round. The greedy control loses at least K/5 with the original clipped reward.

An independent audit JSON can be supplied with `theory-diagnostics --reference FILE`. Set `dataset_sha256` to the manifest hash and provide `signatures[arrival_id][document_id][mode]` for every eligible action. Synthetic fixtures explicitly designate their sealed marks as their reference. An optional `menu_law.stage_marginals` is a list of probability maps keyed by archive arrival ID. A `menu_law.conditional_on_observed_history` map can supply probability maps by one-based stage for the observed path. Chronological outcomes alone leave conditional deficits unavailable. The finite-population bound uses all slope breakpoints and population variance for a uniformly shuffled complete marked archive. Selected-path graph discrepancies and revision events are audit measurements. They cannot certify the graph error over unexecuted pairs or counterfactual histories.

## Actual-token Expand

The matched three-paid-mode experiment compares native Adaptive and Aligned in sequence. Both can choose Snippet, Full Text or Both. Skip is implicit. Each policy starts in its own workspace subdirectory, using the existing shared online retrieval cache when it makes matching requests. Use the same config and workspace to resume. [Online benchmark setup and Slurm commands](ONLINE_SELECTION_BENCHMARK.md)

```bash
CFG=config/aligned_live_benchmark.yaml
WORKSPACE="$PWD/data/experiments/aligned-three-mode"
.venv/bin/python -m schain.benchmark run --mode online-full-pipeline --config "$CFG" --workspace "$WORKSPACE" --policy adaptive_linucb
.venv/bin/python -m schain.benchmark run --mode online-full-pipeline --config "$CFG" --workspace "$WORKSPACE" --policy aligned_linucb
.venv/bin/python -m schain.benchmark run --mode online-full-pipeline --config "$CFG" --workspace "$WORKSPACE" --policy aligned_linucb --resume
.venv/bin/python -m schain.benchmark run --mode online-full-pipeline --config "$CFG" --workspace "$WORKSPACE" --policy aligned_linucb --resume --extend-budget 15000000 --extend-minutes 900
.venv/bin/python -m schain.benchmark report --workspace "$WORKSPACE" --token-checkpoint 1000000
```

`config/online_selection_benchmark.yaml` also accepts `--policy aligned_linucb` after Legacy and Adaptive in its two-paid-mode workspace. Existing arms retain their two-mode configuration. The explicit `expected_batches: 50` is an operational forecast and `confidence.mode: heuristic` is an operational setting. The value 50 is illustrative and carries no theoretical or empirical optimality claim. Override it before creating a new workspace if the expected number of company menus differs. A different live preset may use self-normalized confidence with explicit norm bounds, but censored labels still limit interpretation.

In live Expand one arrival is one frontier company and its first completed retrieval menu. The stable company key identifies the arrival. Retrieval and deduplication finish before it opens. The menu is frozen through all transactions and scheduler resumptions. Aligned closes that company once, including empty arrivals. It does not open separate arrivals for rescue stages or for repeated visits. New companies discovered by native Expand after earlier purchases become later arrivals. This forecast and policy-dependent frontier are practical deviations from fixed-K exogenous replay.

The controller stores raw charges. Scores use normalized costs and queue values with `V' = gain_coefficient × sqrt(horizon)` and `V_raw = V' × cost_reference_tokens²`. Spending can exceed the nominal batch target. There is one global request gate in the existing tokenizer ledger. Estimated costs determine ranking and, by default, affordability. They do not guarantee that the transaction can complete. Optional `cost_model.transaction_token_cap` reserves an input-token ceiling for extraction, retries, resolution and validation and refuses requests that would breach it. It is an enforced expenditure cap rather than a completion guarantee. Query-planning tokens are classified as non-selection input tokens, counted against the physical budget and excluded from batch settlement. Budget extensions keep the opening target for an already open arrival, apply the new target to later arrivals, and log both values. Fixed-charge runs allow neither budget nor horizon extensions.

Successful graph checkpoints can be settled on resume without a second model call. A dispatch with a recorded debit and no resolved document stops as `unresolved_transaction`. Inspect the request ledger, graph and `aligned_events` in the arm SQLite database before resolving it. After confirming that no more requests remain in flight, an operator may resume with `--acknowledge-censored DECISION_ID`. This leaves incurred cost charged, consumes the opportunity, preserves any persisted graph effects, and adds no training label. Defined download failures with no graph effects train on zero. Graceful token or transaction-cap truncation can produce a censored label. Counts and refunds are reported separately from successful learning.

## Implementation and theory alignment

| Condition | Status | Scope |
| --- | --- | --- |
| One paid mode per document, stable ties and positive affordable-pair maximum | Enforced | Aligned in both regimes. The sequential comparator sees one document at a time. |
| Full current-menu preview, hidden outcomes, immediate feedback | Enforced | The chooser sees only cheap metadata and current contexts. Checkpoints retain the selected pre-action vector. |
| Eight bounded coordinates, action-specific ridge updates, time-uniform clipped UCB | Enforced | Self-normalized mode uses Cholesky solves and union over enabled paid modes. Live heuristic mode is labeled separately. |
| One transferable hard budget and one queue update per arrival close | Enforced | No compulsory batch cap. Live has a separate tokenizer-counted gate for all requests. |
| Known positive charges, fixed K and zero warm-up | Controlled by design | Sealed replay. Live charges and K are operational estimates or forecasts. |
| Identical exogenous menus and initial graph across arms | Controlled by design | Sealed replay. Shared cache hits in live mode do not imply identical menus. |
| Uniform hidden order conditional on the observed prefix | Controlled by design, conditional assumption | Shuffled replay uses a seeded permutation. Theorem 2 requires that data or feedback do not leak the unexposed order. |
| Linear conditional reward means, parameter norms and noise assumption | Unverified statistical assumption | Numerical bounds are inputs. Coordinates bounded by one give a feature norm at most √8. A 0.5 noise scale applies to fully observed bounded labels under the conditional-mean model. |
| Complete observed feedback | Controlled by design in replay, open limitation live | Sealed marks are resolved. Live can censor feedback after a failure or interruption. |
| Small structural error over oracle histories | Open limitation | Complete marks support overlap and repeat terms. Selected-path discrepancy measurements do not certify the graph envelope. |
| Small chronological allocation error | Open limitation | Requires an arrival law or conditional estimates. A single observed path leaves it unidentified. |
| Theorem M regret rate or superiority over another baseline | Unverified | Depends on the stated statistical and structural conditions. The implementation and synthetic counterexample do not establish it for live Expand. |
