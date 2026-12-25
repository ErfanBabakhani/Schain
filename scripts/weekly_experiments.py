#!/usr/bin/env python
"""Run both experiments on the made-up supply world and write one JSON file and one page.

    python scripts/weekly_experiments.py --output outputs/weekly_experiments
    python scripts/weekly_experiments.py --texts data/synthetic_weeks    # only write the texts

No model, network or GPU is used.
"""
from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

from schain.weekly.replay import compare_rules, compare_search, differences
from schain.weekly.synthetic import World, write_texts

# One world would only show what suits that world, so its main assumptions are varied.
WORLDS = {
    "base": {},
    "slow news": {"delay_days": 45.0},
    "quiet endings": {"silent": 0.6},
    "many old texts": {"stale_rate": 0.06},
    "more misreading": {"misread": 0.10, "doubtful": 0.10},
    "shared suppliers": {"shared": 0.4},
}
EVERY_WEEK = ", asked every week"     # the other settings are asked every fourth week
FIELDS = {
    "macro_f1": "macro-F1", "macro_f1_by_importance": "macro-F1 by importance", "accuracy": "accuracy", "ending_recall": "not shown after an end",
    "ending_named": "endings called ended", "running_not_shown": "running but not shown", "median_delay_days": "delay (days)",
    "unsure_share": "not sure", "accuracy_when_sure": "accuracy when sure",
}


def _one(job: tuple[str, str, int, dict]) -> tuple[str, str, int, dict]:
    kind, world, seed, options = job
    settings = replace(World(), **WORLDS[world.removesuffix(EVERY_WEEK)])
    run = compare_rules if kind == "rules" else compare_search
    return kind, world, seed, run(settings, range(seed, seed + 1), **options)


def _table(rows: dict[str, dict]) -> str:
    shown = [field for field in FIELDS if any(row.get(field) for row in rows.values())]
    lines = ["| method | " + " | ".join(FIELDS[field] for field in shown) + " |",
             "|---|" + "---:|" * len(shown)]
    for name, row in rows.items():
        cells = ["" if not row.get(field) else
                 f"{row[field]['mean']:.{0 if field.endswith('days') else 3}f}" for field in shown]
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--output", type=Path, default=Path("outputs/weekly_experiments"))
    parser.add_argument("--seeds", type=int, default=20, help="made-up worlds per setting")
    parser.add_argument("--budget", type=int, default=5, help="relations searched per week")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--only", choices=("rules", "search"), default=None)
    parser.add_argument("--texts", type=Path, default=None, metavar="FOLDER")
    parser.add_argument("--seed", type=int, default=0,
                        help="which made-up world --texts writes; the final test needs another one")
    args = parser.parse_args()
    if args.texts:
        count = write_texts(World(relations=40, weeks=26, end_rate=0.015), args.seed, args.texts)
        print(f"{count} texts and truth.json in {args.texts}")
        return 0

    from schain.weekly.replay import _summary
    jobs = [("rules", world, seed, {}) for world in WORLDS for seed in range(args.seeds)]
    jobs += [("search", world, seed, {"budget": args.budget})
             for world in WORLDS for seed in range(args.seeds)]
    jobs += [("rules", "base" + EVERY_WEEK, seed, {"step": 1}) for seed in range(args.seeds)]
    jobs = [job for job in jobs if args.only in (None, job[0])]
    collected: dict[str, dict[str, dict[str, list]]] = {"rules": {}, "search": {}}
    with ProcessPoolExecutor(args.workers) as pool:
        for kind, world, _, result in pool.map(_one, jobs, chunksize=2):
            for name, rows in result["runs"].items():
                collected[kind].setdefault(world, {}).setdefault(name, []).extend(rows)

    report: dict = {"synthetic": True, "seeds": args.seeds, "worlds": {
        name: vars(replace(World(), **changes)) for name, changes in WORLDS.items()}}
    page = ["# Which temporal rule, and which search?", "",
            f"Made-up worlds, {args.seeds} per setting; no result here is about real companies.",
            "The rules are compared on identical claims. They are not the systems they are named after.",
            "Our 90 days for an announced end without a date were chosen on this kind of world, in which "
            "such ends come within 150 days. The rules marked '90 days' get the same limit; the rows "
            "'SChain, 30 days' and 'SChain, 180 days' show how much the choice matters.", ""]
    for kind, title, ours in (("rules", "Temporal rule", "SChain"),
                              ("search", f"Search for {args.budget} known relations per week", "oldest first")):
        report[kind] = {}
        for world, runs in collected[kind].items():
            gaps = differences(runs, ours, "macro_f1")
            report[kind][world] = {"methods": _summary(runs), "macro_f1_ours_minus": gaps}
            page += [f"## {title}: {world}", "", _table(report[kind][world]["methods"]), "",
                     f"Macro-F1 of {ours} minus: " + "; ".join(
                         f"{name} {gap['mean']:+.3f} [{gap['low']:+.3f}, {gap['high']:+.3f}]"
                         for name, gap in gaps.items()), ""]
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "results.json").write_text(json.dumps(report, indent=1, default=str), encoding="utf-8")
    (args.output / "results.md").write_text("\n".join(page), encoding="utf-8")
    print("\n".join(page))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
