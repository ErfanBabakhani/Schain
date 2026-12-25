#!/usr/bin/env python
"""All experiments that need a GPU, in one command that can be stopped and continued.

    python scripts/gpu_day.py --texts labels/texts                    # only print the plan
    python scripts/gpu_day.py --texts labels/texts --go               # run it on this machine

Nothing starts without --go, and the script never submits a batch job. Each finished run
leaves a result file and is not repeated. Models are loaded once per group of runs.

Prompts and models are chosen on the "tune" part of the labels. Then run the chosen one once
on the rest with --final NAME.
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
    "new alone": [(NEW, 8000, 0.90)],
    "new with judge": [(NEW, 8000, 0.60), (JUDGE, 8001, 0.32)],
}
OLD_PROMPTS: dict[str, Any] = {}
# The two additions to the prompts, alone and together, so that each has its own effect.
PRODUCTS: dict[str, Any] = {"temporal": {"read_products_and_changes": True}}
ACTOR: dict[str, Any] = {"validation": {"evidence": {"resolve_unnamed_actor": True}}}
NEW_PROMPTS: dict[str, Any] = {**PRODUCTS, **ACTOR}


def _select(method: str) -> dict[str, Any]:
    return {**NEW_PROMPTS, "chunk_selection": {"method": method, "share": 0.5, "min_characters": 12000}}


# name -> (servers, input, settings)
RUNS: dict[str, tuple[str, str, dict[str, Any]]] = {
    "old model, old prompts": ("old", "labels", OLD_PROMPTS),
    "old model, new prompts": ("old", "labels", NEW_PROMPTS),
    "new models, old prompts": ("new with judge", "labels", OLD_PROMPTS),
    "new models, products and pauses": ("new with judge", "labels", PRODUCTS),
    "new models, unnamed actor": ("new with judge", "labels", ACTOR),
    "new models, new prompts": ("new with judge", "labels", NEW_PROMPTS),
    "invented names": ("new with judge", "renamed", NEW_PROMPTS),
    "new model without a judge": ("new alone", "labels", NEW_PROMPTS),
    "zero-shot baseline": ("new alone", "labels", OLD_PROMPTS),
    "long texts, all": ("new with judge", "long", _select("all")),
    "long texts, bm25": ("new with judge", "long", _select("bm25")),
    "long texts, random": ("new with judge", "long", _select("random")),
    "synthetic weeks": ("new with judge", "weeks", NEW_PROMPTS),
}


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


def texts_of_split(source: Path, gold: Path, split: str, folder: Path) -> Path:
    """The texts of one part of the labels, so that no GPU time goes to texts without a score."""
    wanted = [f"{row['label']}.txt" for row in json.loads(gold.read_text(encoding="utf-8"))["documents"]
              if row.get("split", "test") == split]
    if missing := [name for name in wanted if not (source / name).exists()]:
        raise FileNotFoundError(f"{len(missing)} labelled text(s) are not in {source}, e.g. {missing[0]}")
    folder.mkdir(parents=True, exist_ok=True)
    for name in wanted:
        shutil.copyfile(source / name, folder / name)
    return folder.resolve()


def run_one(folder: Path, name: str, inputs: dict[str, Path], split: str) -> dict[str, Any]:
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
        own_labels = kind in ("long", "renamed")
        gold = inputs[kind] / "labels.json" if own_labels else LABELS
        texts = texts_of_split(inputs[kind] / "texts" if own_labels else inputs[kind], gold, split,
                               folder / "texts")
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
    return {"name": name, "split": split, "seconds": round(time.monotonic() - started), "scores": scores}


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
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--final", choices=sorted(RUNS), default=None,
                        help="run only this one, on the test part")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--go", action="store_true", help="really start the models")
    mode.add_argument("--dry-run", action="store_true", help="only print the plan (the default)")
    args = parser.parse_args(argv)

    inputs = {"labels": args.texts, "renamed": args.renamed, "long": args.long, "weeks": args.weeks}
    split = "test" if args.final else "tune"
    plan: dict[str, list[tuple[str, Path]]] = {}
    for name, (servers, kind, _) in RUNS.items():
        if args.final and name != args.final:
            continue
        if inputs[kind] is None:
            print(f"left out: {name} (no --{kind})")
            continue
        for repeat in range(1, args.repeats + 1):
            folder = args.output / split / slug(name) / str(repeat)
            if (folder / "result.json").exists():
                print(f"done: {name} {repeat}")
            else:
                plan.setdefault(servers, []).append((name, folder))
    for path in filter(None, inputs.values()):
        if not path.exists():
            parser.error(f"{path} does not exist")

    failed = 0
    for servers, runs in plan.items():
        print(f"\nmodels: {servers}")
        for entry in SERVERS[servers]:
            print("  " + " ".join(serve_command(*entry)))
        for name, folder in runs:
            print(f"  run {folder.name}: {name} -> {folder}")
        if not args.go:
            continue
        with Servers(servers, args.output / "server_logs"):
            for name, folder in runs:
                try:
                    result = run_one(folder, name, inputs, split)
                except Exception as error:  # noqa: BLE001 - the other runs must still happen
                    print(f"FAILED {name}: {error}", file=sys.stderr)
                    failed += 1
                    continue
                # Written last, so an interrupted run is continued next time.
                temporary = folder / "result.tmp"
                temporary.write_text(json.dumps(result, indent=1), encoding="utf-8")
                temporary.replace(folder / "result.json")
                print(f"  finished {name} in {result['seconds']} s")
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
