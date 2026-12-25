#!/usr/bin/env python
"""All experiments that need a GPU, in one command that can be stopped and continued.

    python scripts/gpu_day.py --texts labels/texts                    # check the input, print the plan
    python scripts/gpu_day.py --texts labels/texts --smoke --go       # two texts per run, to see that all works
    python scripts/gpu_day.py --texts labels/texts --go               # run it on this machine
    python scripts/gpu_day.py --texts labels/texts --go --repeats 3 --only NAME   # repeat what is close

Nothing starts without --go, and the script never submits a batch job. Each finished run
leaves a result file and is not repeated. Models are loaded once per group of runs.

Every run differs from "new model, new judge" or from "old model alone" in one thing. Prompts
and models are chosen on the "tune" part of the labels. Then --final NAME runs the chosen one,
the old system and the baseline once on the "test" part.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import statistics
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any, Optional

import yaml

ROOT = Path(__file__).resolve().parent.parent
LABELS = ROOT / "examples/labels/labels.json"
sys.path.insert(0, str(ROOT))

OLD = "Qwen/Qwen3-4B-Instruct-2507"
NEW, JUDGE = "Qwen/Qwen3.6-35B-A3B", "openai/gpt-oss-20b"
# Group of runs -> the model servers it needs, with their share of the GPU memory.
SERVERS: dict[str, list[tuple[str, int, float]]] = {
    "old": [(OLD, 8000, 0.90)],
    "old with judge": [(OLD, 8000, 0.30), (JUDGE, 8001, 0.32)],
    "new alone": [(NEW, 8000, 0.90)],
    "new with judge": [(NEW, 8000, 0.60), (JUDGE, 8001, 0.32)],
}
AS_IT_IS: dict[str, Any] = {}
# The two additions to the prompts, alone and together, so that each has its own effect.
PRODUCTS: dict[str, Any] = {"temporal": {"read_products_and_changes": True}}
ACTOR: dict[str, Any] = {"validation": {"evidence": {"resolve_unnamed_actor": True}}}
BOTH: dict[str, Any] = {**PRODUCTS, **ACTOR}
# The fixed rules (quote in the text, names, direction) stay; no model reads the sentence again.
NO_CHECK: dict[str, Any] = {"validation": {"evidence": {"enabled": False}}}


def _select(method: str) -> dict[str, Any]:
    return {"chunk_selection": {"method": method, "share": 0.5, "min_characters": 12000}}


# name -> (servers, input, settings)
RUNS: dict[str, tuple[str, str, dict[str, Any]]] = {
    # Two readers and two ways to check: "alone" means that the reader checks its own answers.
    "old model alone": ("old", "labels", AS_IT_IS),
    "old model, new judge": ("old with judge", "labels", AS_IT_IS),
    "new model alone": ("new alone", "labels", AS_IT_IS),
    "new model, new judge": ("new with judge", "labels", AS_IT_IS),
    "new model, no check": ("new alone", "labels", NO_CHECK),
    "zero-shot baseline": ("new alone", "labels", AS_IT_IS),
    # The additions to the prompts.
    "old model alone, both additions": ("old", "labels", BOTH),
    "products and pauses": ("new with judge", "labels", PRODUCTS),
    "unnamed actor": ("new with judge", "labels", ACTOR),
    "both additions": ("new with judge", "labels", BOTH),
    # Other texts.
    "invented names": ("new with judge", "renamed", AS_IT_IS),
    "long texts, all": ("new with judge", "long", _select("all")),
    "long texts, bm25": ("new with judge", "long", _select("bm25")),
    "long texts, random": ("new with judge", "long", _select("random")),
    "synthetic weeks": ("new with judge", "weeks", AS_IT_IS),
}
# --final runs these too: a choice means nothing on the test part without them.
COMPARED = ("old model alone", "zero-shot baseline")
SMOKE_TEXTS = 2


def slug(name: str) -> str:
    return "-".join(name.replace(",", "").split())


def write_config(folder: Path, servers: str, settings: dict[str, Any], weekly: bool) -> Path:
    """A complete config with its own storage, so that two runs never share a result."""
    models = SERVERS[servers]
    data = folder / "data"
    storage = {
        "raw_documents": "raw.jsonl", "normalized_documents": "documents.parquet",
        "extracted_facts": "facts.parquet", "extractions": "extractions",
        "search_results": "search_results.parquet", "entity_resolution": "entity_resolution.parquet",
        "rejected_facts": "rejected_facts.parquet", "edge_support": "edge_support.parquet",
        "verification_evidence": "verification_evidence.parquet",
        "extraction_integrity": "extraction_integrity.json", "state_db": "state/state.db",
        "graph_export": "graph.json"}

    def model(entry: tuple[str, int, float]) -> dict[str, Any]:
        block = {"model": entry[0], "base_url": f"http://localhost:{entry[1]}/v1",
                 "request_timeout_seconds": 600}
        if entry[0] == JUDGE:
            block["chat_template_kwargs"] = {"reasoning_effort": "low"}
        return block

    config = {
        "include": ["config/weekly.yaml" if weekly else "config/ingest.yaml"], **settings,
        "llm": {"provider": "local", **model(models[0])},
        "judge_llm": model(models[1]) if len(models) > 1 else None,
        "storage": {key: str((data / name).resolve()) for key, name in storage.items()},
        "save": {"enabled": False},
    }
    if weekly:
        config["weekly"] = {"output": str((folder / "weeks").resolve())}
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "config.yaml"
    path.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    return path.resolve()


def schain(*arguments: str, log: Path) -> None:
    with log.open("a", encoding="utf-8") as handle:
        handle.write(f"\n$ schain {' '.join(arguments)}\n")
        handle.flush()
        code = subprocess.run([sys.executable, "-m", "schain", *arguments], cwd=ROOT,
                              stdout=handle, stderr=subprocess.STDOUT, check=False).returncode
    if code:
        raise RuntimeError(f"schain {arguments[0]} ended with code {code}; see {log}")


def baseline(config: Path, texts: Path, log: Path) -> None:
    with log.open("a", encoding="utf-8") as handle:
        code = subprocess.run(
            [sys.executable, str(ROOT / "scripts/zero_shot_baseline.py"), "--config", str(config),
             "--input", str(texts)], cwd=ROOT, env={**os.environ, "PYTHONPATH": str(ROOT)},
            stdout=handle, stderr=subprocess.STDOUT, check=False).returncode
    if code:
        raise RuntimeError(f"the baseline ended with code {code}; see {log}")


def labelled(kind: str, inputs: dict[str, Any]) -> tuple[Path, Path]:
    """The label file and the folder of the texts that belong to it."""
    if kind == "labels":
        return LABELS, inputs[kind]
    return inputs[kind] / "labels.json", inputs[kind] / "texts"


def input_problems(kind: str, inputs: dict[str, Any]) -> list[str]:
    """What is wrong with one input. A wrong text would only show as a bad score, after the GPU time."""
    if kind == "weeks":
        weeks = inputs[kind] / "weeks"
        empty = [path.name for path in sorted(weeks.glob("*")) if path.is_dir() and not any(path.iterdir())]
        return [*([] if (inputs[kind] / "truth.json").exists() else [f"{inputs[kind]} has no truth.json"]),
                *([] if any(weeks.glob("*/*")) else [f"{weeks} has no texts"]),
                *(f"week {name} is empty" for name in empty)]
    from schain.documents import load_document
    from schain.validation.labelled import load_labels

    gold, texts = labelled(kind, inputs)
    if not gold.exists():
        return [f"{gold} does not exist"]
    problems = []
    for row in load_labels(gold)["documents"]:
        path = texts / f"{row['label']}.txt"
        if not path.exists():
            problems.append(f"{path} does not exist")
            continue
        record = load_document(path)
        if record["doc_id"] != row["doc_id"] or row.get("text_sha256", record["content_hash"]) != record["content_hash"]:
            problems.append(f"{path} is not the text that was labelled")
    return problems


def texts_of_split(source: Path, gold: Path, split: str, folder: Path,
                   limit: Optional[int] = None) -> tuple[Path, Path]:
    """The texts of one part and their labels, so that no GPU time goes to texts without a score."""
    labels = json.loads(gold.read_text(encoding="utf-8"))
    labels["documents"] = [row for row in labels["documents"] if row.get("split", "test") == split][:limit]
    texts = folder / "texts"
    texts.mkdir(parents=True, exist_ok=True)
    for row in labels["documents"]:
        shutil.copyfile(source / f"{row['label']}.txt", texts / f"{row['label']}.txt")
    (folder / "labels.json").write_text(json.dumps(labels, ensure_ascii=False), encoding="utf-8")
    return texts.resolve(), folder / "labels.json"


def run_one(folder: Path, name: str, inputs: dict[str, Path], part: str) -> dict[str, Any]:
    servers, kind, settings = RUNS[name]
    config, log = write_config(folder, servers, settings, kind == "weeks"), folder / "log.txt"
    started = time.monotonic()
    if kind == "weeks":
        weeks = sorted(path for path in (inputs["weeks"] / "weeks").iterdir() if path.is_dir())
        for week in weeks:
            if not (folder / "weeks" / week.name / "relations.json").exists():
                schain("update", "--config", str(config), "--no-save", "--as-of", week.name,
                       "--input", str(week.resolve()), log=log)
        from schain.weekly.replay import score_weeks
        scores = score_weeks(inputs["weeks"] / "truth.json", folder / "weeks")
        found = scores.pop("when_found")
        scores["macro_f1_when_found"] = found["macro_f1"]
    else:
        from schain.validation.labelled import evaluate_labels_file
        gold, source = labelled(kind, inputs)
        split, limit = ("tune", SMOKE_TEXTS) if part == "smoke" else (part, None)
        texts, gold = texts_of_split(source, gold, split, folder, limit)
        if name == "zero-shot baseline":
            baseline(config, texts, log)
        else:
            schain("ingest", "--config", str(config), "--no-save", "--input", str(texts), log=log)
        report = evaluate_labels_file(gold, folder / "data/facts.parquet",
                                      folder / "data/edge_support.parquet", split=split)
        (folder / "report.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
        scores = {
            "relation_precision": report["relations"]["precision"],
            "relation_recall": report["relations"]["recall"], "relation_f1": report["relations"]["f1"],
            "status_accuracy": report["events"]["status_accuracy"],
            "ended_recall": report["events"]["per_status"]["ended"]["recall"],
            "ended_precision": report["events"]["per_status"]["ended"]["precision"],
            "scope_accuracy": report["details"]["scope"]["accuracy"],
            "state_accuracy": report["states"]["accuracy"],
            "final_ending_recall": report["states"]["ending_recall"],
            "characters_read": sum(
                json.loads(path.read_text(encoding="utf-8"))["extraction_metrics"].get("extraction_characters", 0)
                for path in (folder / "data/extractions/metrics").glob("*.json")) or None,
        }
        if settings is NO_CHECK:
            # An ending needs two readings, so without the second one these say nothing.
            scores.update({key: None for key in scores if not key.startswith(("relation", "characters"))})
    return {"name": name, "split": part, "seconds": round(time.monotonic() - started), "scores": scores}


class Servers:
    """The vLLM servers of one group of runs."""

    def __init__(self, group: str, logs: Path) -> None:
        self.group, self.logs, self.processes = group, logs, []

    def __enter__(self) -> "Servers":
        self.logs.mkdir(parents=True, exist_ok=True)
        try:
            # One after the other: two loading models would both count the free memory.
            for entry in SERVERS[self.group]:
                self._start(*entry)
        except BaseException:
            self.__exit__()
            raise
        return self

    def _start(self, model: str, port: int, share: float) -> None:
        if healthy(port):
            raise RuntimeError(f"port {port} already has a server; stop it first")
        log = self.logs / f"{model.split('/')[-1]}.log"
        with log.open("w", encoding="utf-8") as handle:
            process = subprocess.Popen(serve_command(model, port, share), stdout=handle,
                                       stderr=subprocess.STDOUT)
        self.processes.append(process)
        limit = time.monotonic() + float(os.environ.get("SCHAIN_VLLM_STARTUP_TIMEOUT", 1800))
        while not healthy(port):
            if process.poll() is not None or time.monotonic() > limit:
                raise RuntimeError(f"{model} did not start; see {log}")
            time.sleep(5)

    def __exit__(self, *_: Any) -> None:
        for process in reversed(self.processes):
            process.terminate()
            try:
                process.wait(60)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()


def healthy(port: int) -> bool:
    try:
        with urllib.request.urlopen(f"http://localhost:{port}/health", timeout=3) as answer:
            return answer.status == 200
    except OSError:
        return False


def serve_command(model: str, port: int, share: float) -> list[str]:
    binary = Path(sys.executable).with_name("vllm")
    return [str(binary) if binary.exists() else shutil.which("vllm") or "vllm", "serve", model,
            "--port", str(port), "--gpu-memory-utilization", str(share),
            "--max-model-len", os.environ.get("SCHAIN_VLLM_MAX_MODEL_LEN", "16384"),
            *os.environ.get("SCHAIN_VLLM_EXTRA_ARGS", "").split()]


def table(results: list[dict[str, Any]]) -> str:
    """Mean, lowest and highest value of the repeats of each run."""
    lines = ["# GPU experiments", "",
             "Mean of the repeats, with the lowest and the highest one. The labels are provisional "
             "until a person has checked them.", ""]
    for kind, title in (("labels", "Labelled texts"),
                        ("renamed", "The same texts with invented company names"), ("long", "Long texts"),
                        ("weeks", "Synthetic weeks")):
        rows: dict[str, list[dict[str, Any]]] = {}
        for result in results:
            if RUNS[result["name"]][1] == kind:
                rows.setdefault(f"{result['name']} ({result['split']})", []).append(result["scores"])
        if not rows:
            continue
        fields = list(next(iter(rows.values()))[0])
        lines += [f"## {title}", "", "| run | repeats | " + " | ".join(fields).replace("_", " ") + " |",
                  "|---|---:|" + "---:|" * len(fields)]
        for name, scores in rows.items():
            cells = []
            for field in fields:
                values = [score[field] for score in scores if score.get(field) is not None]
                cells.append(f"{statistics.fmean(values):.3g} ({min(values):.3g}-{max(values):.3g})"
                             if values else "")
            lines.append(f"| {name} | {len(scores)} | " + " | ".join(cells) + " |")
        lines.append("")
    return "\n".join(lines)


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--texts", type=Path, required=True, help="the labelled texts, w01.txt and so on")
    parser.add_argument("--long", type=Path, default=None,
                        help="long texts, made by scripts/retrieval_check.py --write")
    parser.add_argument("--renamed", type=Path, default=None,
                        help="texts with invented names, made by scripts/rename_texts.py")
    parser.add_argument("--weeks", type=Path, default=None,
                        help="synthetic weeks, made by scripts/weekly_experiments.py --texts")
    parser.add_argument("--output", type=Path, default=Path("outputs/gpu_day"))
    parser.add_argument("--repeats", type=int, default=1,
                        help="how often each run is done in all; finished ones count")
    parser.add_argument("--only", choices=sorted(RUNS), action="append", default=None, metavar="NAME",
                        help="only this run; can be given more than once")
    part_of = parser.add_mutually_exclusive_group()
    part_of.add_argument("--final", choices=sorted(RUNS), default=None, metavar="NAME",
                         help="run this one and what it is compared with, on the test part")
    part_of.add_argument("--smoke", action="store_true",
                         help=f"each run on {SMOKE_TEXTS} short texts, to see that the models answer")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--go", action="store_true", help="really start the models")
    mode.add_argument("--dry-run", action="store_true", help="only print the plan (the default)")
    args = parser.parse_args(argv)

    inputs = {"labels": args.texts, "renamed": args.renamed, "long": args.long, "weeks": args.weeks}
    part = "test" if args.final else "smoke" if args.smoke else "tune"
    chosen = set(args.only or RUNS)
    if args.final:
        kind = RUNS[args.final][1]
        chosen = {args.final, *(COMPARED if kind == "labels" else ())}
        before = {json.loads(path.read_text(encoding="utf-8"))["name"]
                  for path in args.output.glob("test/*/*/result.json")}
        if other := sorted(name for name in before - chosen if RUNS[name][1] == kind):
            parser.error(f"the test part was already used for {other[0]!r}; choosing again after "
                         "seeing its result would make the test part a second tune part")
    for path in filter(None, inputs.values()):
        if not path.exists():
            parser.error(f"{path} does not exist")
    needed = {RUNS[name][1] for name in chosen if name in RUNS} & {key for key in inputs if inputs[key]}
    if problems := [problem for kind in sorted(needed) for problem in input_problems(kind, inputs)]:
        parser.error(f"{len(problems)} problem(s) with the input, nothing was started:\n  "
                     + "\n  ".join(problems[:10]))
    status = json.loads(LABELS.read_text(encoding="utf-8")).get("status")
    print(f"the input fits the labels; status of the labels: {status}")
    plan: dict[str, list[tuple[str, Path]]] = {}
    for name, (servers, kind, _) in RUNS.items():
        if name not in chosen or args.smoke and kind != "labels":
            continue
        if inputs[kind] is None:
            print(f"left out: {name} (no --{kind})")
            continue
        for repeat in range(1, args.repeats + 1):
            folder = args.output / part / slug(name) / str(repeat)
            if (folder / "result.json").exists():
                print(f"done: {name} {repeat}")
            else:
                plan.setdefault(servers, []).append((name, folder))

    failed = 0
    for servers, runs in plan.items():
        print(f"\nmodels: {servers}")
        for entry in SERVERS[servers]:
            print("  " + " ".join(serve_command(*entry)))
        for name, folder in runs:
            print(f"  run {folder.name}: {name} -> {folder}")
        if not args.go:
            continue
        waiting = len(runs)
        try:
            with Servers(servers, args.output / "server_logs"):
                for name, folder in runs:
                    waiting -= 1
                    try:
                        result = run_one(folder, name, inputs, part)
                    except Exception as error:  # noqa: BLE001 - the other runs must still happen
                        print(f"FAILED {name}: {error}", file=sys.stderr)
                        failed += 1
                        continue
                    # Written last, so an interrupted run is continued next time.
                    temporary = folder / "result.tmp"
                    temporary.write_text(json.dumps(result, indent=1), encoding="utf-8")
                    temporary.replace(folder / "result.json")
                    print(f"  finished {name} in {result['seconds']} s")
        except (OSError, RuntimeError) as error:       # these models did not start; the others may
            print(f"FAILED {servers}: {error}", file=sys.stderr)
            failed += waiting
    if not args.go:
        print("\nNothing was started. Add --go to run this plan.")
        return 0
    results = [json.loads(path.read_text(encoding="utf-8"))
               for path in sorted(args.output.glob("*/*/*/result.json"))]
    (args.output / "tables.md").write_text(table(results), encoding="utf-8")
    print(f"\ntables: {args.output / 'tables.md'}; {failed} run(s) failed")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
