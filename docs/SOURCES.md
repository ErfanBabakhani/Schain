# Where methods and code come from

Each entry names the source, its licence, what SChain uses, and what is different here.
"Own rule" marks a choice of this project that no source backs; it needs its own test.

## Resilience metrics (`schain/analysis/`)

| Part | Source | Use here |
|---|---|---|
| Betweenness, dominators, components, density | [NetworkX](https://github.com/networkx/networkx), BSD-3-Clause | library, optional dependency `schain[analysis]` |
| In-degree, out-degree, betweenness as supply load, demand load and operational role | Kim, Choi, Yan, Dooley (2011), *J. Operations Management* 29, 194-211 | betweenness on ordered pairs, divided by (n-1)(n-2) |
| Degree centralization | Kim et al. (2011), after Freeman (1979) | also given without the seeds, because a graph built from a seed is centred on it |
| Network resilience: disruptions that leave a path, divided by all disruptions | Kim, Chen, Linderman (2015), *J. Operations Management* 33-34, 43-59 | `network_resilience`; failure probability 0.5, which the paper does not state |
| Reachability of the seeds | adapted from availability in Zhao, Kumar, Harrison, Yen (2011), *IEEE Systems Journal* 5, 28-39 | they count demand nodes with access to supply, SChain counts suppliers with a path to a seed; fixed denominator |
| Failure at random and by rank | Albert, Jeong, Barabasi (2000), *Nature* 406, 378-382 | the ranking is taken once, on the intact graph |
| Herfindahl-Hirschman index, largest share | common measures of concentration, used for trade dependence in the [OECD Supply Chain Resilience Review](https://www.oecd.org/en/publications/2025/06/oecd-supply-chain-resilience-review_9930d256/full-report.html) (2025) | over all flows, and per destination and product |

**Check of the 2015 paper.** Its block-diagonal and centralized networks were rebuilt from
Fig. 3. Arcs, walks, density, mean betweenness and centralization match Table 3 for both.
The resilience of the block-diagonal network matches too (0.11). The centralized network
gives 0.37 here and 0.16 in the paper. If every failure is independent, no probability gives less
than 0.23 for this network, so the paper must count disruptions in another way for it. No test
expects either value, and Table 3 is not claimed as reproduced.

Own rules:

- `cut_off`: the share of suppliers that did not fail but lost every path. It separates the
  damage that spreads from the failure itself.
- `cuts_off`: how many suppliers depend on one company, read from the dominator tree.
- The scenarios: `active` and `ending` relations count, `contested` and `uncertain` ones only
  in the scenarios that name them, a paused relation never.
- Last week's suppliers followed as a fixed group; the label for relations without a
  confirmation for 365 days.
- `ranking_stability`: 10 to 30% of the relations left out, or as many false ones added.

## Grain (`schain/grain/`, `examples/grain/`)

| Part | Source | Use here |
|---|---|---|
| Weekly exports by region, grain, country and carrier | USDA Federal Grain Inspection Service, [Grain Inspections](https://agtransport.usda.gov/Exports/Grain-Inspections/sruw-w49i/about_data) | summed per week; `INTERIOR` is cargo inspected inland and never fails as one place |
| News | USDA Agricultural Marketing Service, [Grain Transportation Report](https://www.ams.usda.gov/services/transportation-analysis/gtr) items, dataset `yqrm-f7hp` | read by the model, checked by code |
| Which port belongs to which export region | USDA FGIS, [Export report region definitions](https://fgisonline.ams.usda.gov/F_DEC/exportRegionDefinitionTables0801.pdf) | used to link a named port to its region; the word list and the date rules for months without a year are our own |

Own rules: the list of names under which the news mentions a region (`MENTIONS`); an event
belongs to the places in its own sentence or the title, and to those of the sentence before only
if these name none; a date found elsewhere in the item is not used if it stands in the sentence
of an event of another kind; words such as "could", "estimated" and "proposed" make a forecast; a
start date after publication, or "will be" before the verb, makes an event "announced"; a date in
a sentence about another place is not used; disruptions, capacity, rules and set prices last until
the stated end or for 90 days; a later recovery at the same place marks them as perhaps over.

## Tables (`schain/tabular.py`)

No outside method. Own rules: columns are never guessed; a number like `1.234,5`, which can be
read in two ways, is not read. Replacement assumes that every flow that is left can grow by a
stated share (10 to 100%), because no table gives a spare capacity.

## Labels and scores (`docs/ANNOTATION_GUIDE.md`, `schain/validation/labelled.py`, `examples/labels/`)

| Part | Source | Use here |
|---|---|---|
| Name grouping score | Bagga and Baldwin 1998, B-cubed | over the names a run used for labelled companies |
| Pairing of labelled and found events | the assignment problem, `linear_sum_assignment` in [SciPy](https://github.com/scipy/scipy), BSD-3-Clause | library; what makes two events comparable is our own rule |
| Documents | 60 public articles and company releases, 2013 to 2026, from Electrek, CnEVPost, The Korea Herald, GlobeNewswire, MacRumors, 9to5Mac | only address, text hash and the sentences that prove a label are stored |

| Baseline without checks (`scripts/zero_shot_baseline.py`) | AlMahri, Xu, Brintrup, [arXiv:2408.07705](https://arxiv.org/abs/2408.07705), CC BY-NC-ND | inspired by it, not a copy: zero-shot extraction, then a second prompt that merges names, no time; the prompts are written anew, and the model is ours instead of GPT-4 |
| Texts with invented names (`scripts/rename_texts.py`) | the question of CovEReD: Modarressi, Köksal, Schütze (2024), [arXiv:2407.06699](https://arxiv.org/abs/2407.06699) | they swap entities to make counterfactual documents; here every labelled company gets one made-up name everywhere. Names, rules and code are ours |

Own rules: entities, relations, events and evidence are matched separately; relations marked as
doubtful while labelling are left out in both directions; intervals are drawn over event groups,
so two reports of one event never count as two independent cases; "uncertain" and "contested"
answers lower the coverage and are reported beside the accuracy. Two events are paired only if
they share a sentence, or have the same status and dates that agree; the pairing with the most
right statuses is used. The same status in another sentence, without a date, is reported and not
counted. A labelled event without a partner is missed, a found one without a partner is wrong, and
both lower the F1 of the statuses. The precision of endings counts invented relations as well. A relation that was not found is a wrong final state; the `if_found` numbers leave it out. When several documents about
one relation disagree, its final state is scored only against a `timelines` entry. The labels are provisional
until a person has checked them.

## Products, pauses and reductions (`schain/kg/products.py`)

No outside method. Own rules: a product counts only when both models name it in the words of the
sentence; only spellings of the same words are one product, so "steel" and "stainless steel" stay
apart; a pause counts from its first day; the end at one plant or
of one contract does not end the product; when all known products have ended and nobody said that
the relation has, the relation is `uncertain`; newer news of supply keeps the relation active but
does not reopen an ended product; a pause holds until normal supply is reported again; of several
reports of one kind the newest counts, from the day it names.

## Weekly graph and its experiments (`schain/weekly/`)

| Part | Source | Use here |
|---|---|---|
| Date rule of the baseline "Graphiti-inspired" | [getzep/graphiti](https://github.com/getzep/graphiti), commit `25279ec4`, Apache-2.0, `apply_temporal_invalidation` and `resolve_edge_contradictions` | copied to `graphiti_rule.py`; the changes are listed in the file |
| Merge of the baseline "ATOM-inspired" | [AuvaLab/itext2kg](https://github.com/AuvaLab/itext2kg), commit `840aba2c`, Apache-2.0, `combine_timestamps` | written again: lists of start and end times. ATOM does not say which time counts, so the last step is ours |

Own rules: what counts as a new version and which day its sentences get; a pair missing from a
list; the 90 days after which an announced end without a date becomes uncertain; the four equal
ranks and the network weight of the targeted search; the made-up world and all its rates. The
baselines ignore an announced end without a date and replace a plan by an earlier real stop; both
readings are ours. "90 days" after their name means that they get our limit as well. A contradiction is the same for every rule, an ending of the whole relation. The
experiments therefore compare rules on identical claims, not Graphiti or ATOM as systems. A
report that an announced end is withdrawn is given to every rule. The made-up world has one
relation per pair of companies and does not use the state rules of this project.

What the experiments show, on made-up worlds only (seven settings, 20 worlds each, macro-F1 on
"does it hold today"):

- Our rule is slightly better than the Graphiti-inspired one: +0.007 to +0.017. With the same
  90-day limit for both, +0.002 to +0.014, and in two of the seven settings the interval
  includes zero.
- It is not the best rule everywhere. With many old texts the ATOM-inspired rule is better by
  0.08, and when most endings are never reported a window of 26 weeks is better by 0.04.
- Leaving `contested` relations out of the graph would raise the score in six of the seven
  settings (by 0.02 to 0.12) and lower it when texts are misread more often (by 0.01). But then
  9 to 22% of the running relations are missing instead of 3 to 7%, so they stay in, marked.
- It says where it is not sure: 10 to 20% of the answers. The other answers are right in 83 to
  90% of the cases, against 81 to 86% over all answers.
- 30 or 180 days instead of 90 change the score by 0.005 at most.
- Searching for the relation that was confirmed longest ago is better than the priority order
  (+0.004 to +0.011), a random choice (+0.008 to +0.012) and no search (+0.03 to +0.05).

## Choice of chunks (`schain/retrieval/`)

| Part | Source | Use here |
|---|---|---|
| Ranking | Robertson and Zaragoza 2009, Okapi BM25; read for comparison: [rank_bm25](https://github.com/dorianbrown/rank_bm25), commit `47aa3ddf`, Apache-2.0 | written again in 15 lines with an idf that cannot be negative, because a common word would otherwise count against a chunk |

Own rules: the time words; the opening is always read; neighbours of a chosen chunk; the three
conditions for using it, fixed before the first measurement. All labelled texts are short, so the
long ones in the check are made: short texts joined (hard) or buried in unrelated text (easy).
Real annual reports will lie between the two.

## Industry profiles, allowed sites, gaps

No outside method. A profile cannot change models, rules, ontology or storage. Own rule for the
gaps of documents: companies without a supplier, then stale relations, then single sources.
