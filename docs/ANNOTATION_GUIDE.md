# Labelling supply relations

The label file is the yardstick, so it is written from the text alone. The labeller does not
look at what SChain found. Every label rests on a sentence of the document.

## What to label

All supply relations of the document, not only the one it is about. A document without any
relation is labelled with an empty list; those documents show false finds.

**Relation.** `supplier -> customer`: the first company delivers goods, parts, materials or
production services to the second. Label it only if both companies are named somewhere in the
document and the text states or clearly describes the supply.

| Not a supply relation | Example |
|---|---|
| ownership, joint venture, investment | "Alpha holds 30% of Beta" |
| joint development without delivery | "Alpha and Beta will research batteries" |
| talks, rumours, offers, analysts' guesses | "Alpha may supply Beta" |
| what a reader wrote in a comment | "Top comment: Alpha surely supplies Beta" |
| supply denied | "Beta has never bought from Alpha" |
| a country, a region or an unnamed group as one side | "Beta buys from Korean suppliers" |

**Companies.** One entry in `entities` for each company, with every name that the documents
use. Names are fixed before any output of SChain is seen. A parent and its subsidiary are two
companies (Panasonic, Panasonic Energy). A short name that means another company in one
document only, or a short form of a group name, is given there: `"names": {"Volvo": "volvo_group"}`. If the text names the subsidiary, label the
subsidiary. A brand stands for its company only if no separate company of that name exists.

## Events

One relation can have several events in one document: a start, an extension, an end. List each
one once, with every sentence that proves it.

| Status | The text says | Example |
|---|---|---|
| `active` | supply runs, no start or change is reported | "Alpha supplies Beta with seats" |
| `started` | supply began | "Alpha began deliveries to Beta in May" |
| `planned_start` | agreed or awarded, not yet running | "Alpha will supply Beta from 2028" |
| `renewed` | extended, prolonged, resumed, or a decision to stop was withdrawn | "Beta extended its contract with Alpha" |
| `planned_end` | an end is decided but lies ahead | "Beta will stop buying from Alpha next year" |
| `ended` | supply stopped | "Alpha no longer supplies Beta" |
| `past_only` | supply in the past, nothing about its end | "Alpha supplied Beta in 2020" |

- "Alpha previously supplied Beta" is `ended`: "previously" says that it no longer does.
- "Alpha supplied Beta from 2015 to 2021" is `ended` with the date 2021.
- "Alpha supplied Beta in 2020" is `past_only`.
- A signed contract is `planned_start` until the text says that deliveries began. If the text
  says that supply already runs, a new contract with the same partner is `renewed`. A contract
  for another product or plant, with deliveries that have not begun, is a `planned_start` of its own.
- A plan that both companies deny stays in the list with `"change": "denied"`, and the state is
  `contested`.
- A paused or reduced supply is not an end. Label it `active` and add `"change": "paused"` or
  `"reduced"`.

**Date.** When the event happened, as precisely as the text says and not more: `2026-03-01`,
`2026-03`, `2026`. A year is never turned into 1 January. "Next month" is counted from the
publication day. For a `planned_start` it is the day on which supply is to begin, or the day of
the agreement if the text gives only that. Without a date the field is left out.

**Scope.** `whole`: the whole business between the two. `part`: one product, plant or model.
`unknown`: the text leaves it open. Only for ends and planned ends. When "the supply agreement"
between two companies ends and the text mentions no other business between them, it is `whole`;
when it ends one of several contracts or orders, `part`.

**Product.** `product`: what is supplied, in the shortest words of the sentence that still say
which product it is: "seat frame" for "lightweight seat frame", but "copper foil" and
not "foil". If two sentences about one event word it differently, both forms are given as a list.
Left out if no sentence says it; then a product that a run gives is neither right nor wrong. A
run may give more words than the label, but not fewer: "steel" is not "stainless steel".

**Evidence.** Complete sentences, copied word for word. If one sentence needs another to be
understood ("The plant also supplied Ford"), the one with the claim is the evidence.

**Doubt.** `"doubt": true` marks a relation that two careful readers could judge differently.
It is left out of the scores in both directions and counted on its own. It is set while
labelling, never after a run was seen.

**State.** `state`: what a careful reader would say about the relation on the publication day,
after reading only this document: `active`, `ending`, `ended`, `planned`, `contested`,
`uncertain`. Do not work it out with SChain's rules.

A relation in several documents also needs its state after all of them, in `timelines` at the
top of the file: `{"supplier": "a", "customer": "b", "state": "contested"}`. It is judged by
reading the documents together, not by taking the newest one.

## Files and splits

`labels.json` holds `status` (`provisional` until a person has checked every document),
`entities` and `documents`. A document has `doc_id`, `url`, `title`, `published_at`,
`category`, `event_group`, `split` and `relations`. The full text stays out of the repository.
Two reports of the same event share an `event_group` and always stay in the same split:
`tune` for choosing models and prompts, `test` for the final numbers only. The split is fixed
before the first comparison of models; what is chosen on `tune` must have examples there.

If two people label the same documents, they do it separately. Their agreement is measured
before they discuss the differences.

On 2026-12-25 another language model, which had seen neither the project nor our labels,
labelled 15 of the 60 documents (8 tune, 7 test) from the texts and this guide. Before any
correction, with the doubtful relations included, 35 relations were in both lists of 36 (F1
0.97), 32 of these 35 had the same state (Cohen's kappa 0.84), and the F1 of the event statuses
was 0.84. Six points were then corrected from the texts, before any output on the test part. A
model is not a human expert, so this does not replace the check by a person.

```bash
python -m schain evaluate --gold labels.json --split tune
```
