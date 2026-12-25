"""Command-line entry point.

    python -m schain ingest   --config config/ingest.yaml
    python -m schain expand   --config config/expansion.yaml
    python -m schain validate --config config/ingest.yaml
    python -m schain export   --config config/ingest.yaml
    python -m schain grain    --output outputs/grain
    python -m schain analyze  --input data/processed/graph.json

Resume is the default. Pass --restart for an explicit fresh run.
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any, Optional

from neo4j_graphrag.exceptions import LLMGenerationError

from . import state
from .config import (
    apply_profile, load_config, storage_path, log_effective_expansion_config, save_settings,
    validate_expansion_config,
)
from .durable import DurableCheckpointManager
from .expansion.loop import run_expand
from .hybrid import run_hybrid, validate_hybrid
from .ingest import run_ingest
from .llm.provider import build_judge_llm, build_llm
from .ontology import load_ontology
from .pipeline import clear_generated_data, open_driver

logger = logging.getLogger("schain")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="schain", description=__doc__)
    parser.add_argument(
        "--log-level", default="INFO", choices=["DEBUG", "INFO", "WARNING", "ERROR"]
    )
    subparsers = parser.add_subparsers(dest="mode", required=True)

    def add_common(sub: argparse.ArgumentParser, default_config: str) -> None:
        sub.add_argument("--config", type=Path, default=Path(default_config))
        sub.add_argument("--profile", type=Path, default=None,
                         help="industry profile: seeds, vocabulary, queries and allowed sites "
                              "(config/profiles/)")
        lifecycle = sub.add_mutually_exclusive_group()
        lifecycle.add_argument(
            "--restart", "--new-run", dest="restart", action="store_true",
            help="clear checkpoint state and generated data, then run from scratch",
        )
        lifecycle.add_argument(
            "--resume", action="store_true",
            help="explicitly resume the configured experiment (also the default)",
        )
        save_group = sub.add_mutually_exclusive_group()
        save_group.add_argument(
            "--save", dest="save_override", action="store_true", default=None,
            help="incrementally persist accepted facts to Neo4j",
        )
        save_group.add_argument(
            "--no-save", dest="save_override", action="store_false",
            help="disable Neo4j persistence without disabling local checkpoints",
        )
        save_group.add_argument(
            "--no-neo4j", action="store_true",
            help="legacy alias for --no-save",
        )
        sub.set_defaults(no_neo4j=False)
        sub.add_argument("--experiment-id", default=None)
        sub.add_argument("--checkpoint-store", type=Path, default=None)
        sub.add_argument("--force-checkpoint-unlock", action="store_true")

    def add_expansion_overrides(sub: argparse.ArgumentParser) -> None:
        sub.add_argument("--max-tier", type=int, default=None, help="override expansion.max_tier")
        sub.add_argument(
            "--max-documents", type=int, default=None, help="stop after this many documents"
        )
        seed_override = sub.add_mutually_exclusive_group()
        seed_override.add_argument(
            "--seeds",
            type=str,
            default=None,
            help=(
                "explicit comma-separated seed override (otherwise seeds come from "
                "the config file and are never replaced)"
            ),
        )
        seed_override.add_argument(
            "--seed", action="append", default=None,
            help="repeat for each explicit seed; preserves names containing commas",
        )

    def add_document_date(sub: argparse.ArgumentParser) -> None:
        sub.add_argument(
            "--document-date", type=date.fromisoformat, default=None, metavar="YYYY-MM-DD",
            help="date of the documents, for files that do not state one themselves",
        )

    ingest = subparsers.add_parser("ingest", help="process documents already in hand")
    add_common(ingest, "config/ingest.yaml")
    ingest.add_argument("--input", type=Path, default=None, help="file or directory")
    add_document_date(ingest)

    expand = subparsers.add_parser("expand", help="discover suppliers from seed companies")
    add_common(expand, "config/expansion.yaml")
    add_expansion_overrides(expand)
    expand.add_argument(
        "--tasks-this-session", type=int, default=None,
        help=("distributed mode: stop after this many company tasks "
              "(default = distributed.tasks_per_session; 0 = until idle)"),
    )
    expand.add_argument(
        "--worker-id", default=None,
        help="distributed mode: optional observable worker id (normally generated)",
    )

    hybrid = subparsers.add_parser(
        "hybrid", help="read your documents, then search the web around them",
    )
    add_common(hybrid, "config/hybrid.yaml")
    hybrid.add_argument("--input", type=Path, default=None, help="file or directory")
    add_document_date(hybrid)
    add_expansion_overrides(hybrid)
    hybrid.add_argument(
        "--fill-gaps", type=int, default=0, metavar="N",
        help="first search for companies without a supplier, then for up to N relations of the "
             "documents that are old or have one source",
    )
    names = hybrid.add_mutually_exclusive_group()
    names.add_argument(
        "--allow-name", action="append", default=None, metavar="NAME",
        help="also search this company, known only from the documents; repeatable",
    )
    names.add_argument(
        "--search-private-names", action="store_true",
        help="search every company in the documents; sends their names to the search providers",
    )

    update = subparsers.add_parser(
        "update", help="bring a stored graph to a new day and report what changed")
    add_common(update, "config/weekly.yaml")
    update.add_argument("--as-of", type=date.fromisoformat, default=None, metavar="YYYY-MM-DD",
                        help="the day of the graph (default: today); later news is ignored")
    update.add_argument("--input", type=Path, default=None, help="new documents: file or directory")
    add_document_date(update)
    update.add_argument("--search", type=int, default=0, metavar="N",
                        help="search the web again for the N known relations that need it most")
    update.add_argument("--discover", action="store_true",
                        help="also search the web for suppliers of companies not searched yet")
    add_expansion_overrides(update)
    update.add_argument("--allow-name", action="append", default=None, metavar="NAME",
                        help="also search this company, known only from the documents; repeatable")
    update.set_defaults(search_private_names=False)

    validate = subparsers.add_parser(
        "validate", help="compare extracted facts with an external reference dataset"
    )
    validate.add_argument("--config", type=Path, default=Path("config/ingest.yaml"))
    validate.add_argument(
        "--reference", type=Path, default=None,
        help="supplier-customer CSV/JSON (default: first file in data/external/sectivia)",
    )

    export = subparsers.add_parser(
        "export",
        help="write frontend-ready graph JSON from persisted facts (no LLM, no Neo4j)",
    )
    export.add_argument("--config", type=Path, default=Path("config/ingest.yaml"))
    export.add_argument(
        "--output", type=Path, default=None,
        help="output JSON path (default: storage.graph_export)",
    )
    view = subparsers.add_parser("view", help="build an offline HTML graph explorer")
    view.add_argument("--config", type=Path, default=Path("config/ingest.yaml"))
    view.add_argument("--input", required=True, type=Path, help="existing SChain graph JSON")
    view.add_argument("--output", type=Path, default=Path("outputs/graph-explorer.html"))

    analyze = subparsers.add_parser(
        "analyze", help="resilience metrics and disruption tests of an exported graph (no LLM)")
    source = analyze.add_mutually_exclusive_group(required=True)
    source.add_argument("--input", type=Path, help="existing SChain graph JSON")
    source.add_argument("--table", type=Path,
                        help="Excel or CSV table with one layer; <table>.columns.yaml names its columns")
    source.add_argument("--describe", type=Path, metavar="TABLE",
                        help="print only the sheet and column names of a table")
    analyze.add_argument("--fail", action="append", default=[], metavar="KIND=NAME",
                         help="with --table: a supplier, or a group of the column file such as a port, that "
                              "fails; repeat it for things that fail together")
    analyze.add_argument("--output", type=Path, default=Path("outputs/analysis"), help="report folder")
    analyze.add_argument("--as-of", type=date.fromisoformat, default=None, metavar="YYYY-MM-DD")
    analyze.add_argument("--recent-days", type=int, default=365,
                         help="age limit of the scenario with recently confirmed relations")

    grain = subparsers.add_parser(
        "grain", help="weekly graphs and insights of U.S. grain exports from USDA tables")
    grain.add_argument("--config", type=Path, default=Path("config/ingest.yaml"))
    grain.add_argument("--table", type=Path, default=Path("examples/grain/grain_weekly.csv"))
    grain.add_argument("--news", type=Path, default=Path("examples/grain/grain_news.json"))
    grain.add_argument("--output", type=Path, default=Path("outputs/grain"))
    grain.add_argument("--events", action="store_true", help="read the news with the model (llm: in the config)")
    grain.add_argument("--download", action="append", default=[], metavar="FIRST:LAST",
                       help="fetch these weeks from USDA instead, e.g. 2026-10-29:2026-12-17; repeat per year")

    evaluate = subparsers.add_parser("evaluate", help="score directed triples against a held-out gold set")
    evaluate.add_argument("--config", type=Path, default=Path("config/ingest.yaml"))
    evaluate.add_argument("--gold", required=True, type=Path)
    evaluate.add_argument("--split", choices=("tune", "test"), default=None,
                          help="part of a label file (docs/ANNOTATION_GUIDE.md); default: all of it")
    evaluate.add_argument("--output", type=Path, default=None)
    return parser


def _run_validate(args: argparse.Namespace, config: dict[str, Any]) -> int:
    import pandas as pd

    from .validation.sectivia import compare_with_facts, find_reference_file, load_reference

    reference_path = args.reference or find_reference_file()
    if reference_path is None:
        logger.error(
            "no reference dataset found. Place a supplier-customer CSV under "
            "data/external/sectivia/ or pass --reference. See docs/EXTERNAL_DATASETS.md."
        )
        return 1

    facts_path = storage_path(config, "extracted_facts")
    facts = pd.read_parquet(facts_path) if facts_path.exists() else pd.DataFrame()
    report = compare_with_facts(load_reference(Path(reference_path)), facts)
    print(json.dumps(report, indent=2))
    return 0


def _run_export(args: argparse.Namespace, config: dict[str, Any]) -> int:
    from .audit_trace import configure_run_audit
    from .graph_export import export_graph, export_path

    graph_path = export_path(config, args.output)
    audit = configure_run_audit(
        config, mode="export", graph_path=graph_path,
        input_path=None, neo4j_enabled=False,
    )
    error = None
    report = None
    try:
        path = export_graph(config, output=args.output, mode="export")
        report = {"graph_export": str(path)}
        if audit:
            report["audit_trace"] = str(audit.output_path)
        print(json.dumps(report, indent=2))
        return 0
    except Exception as caught:
        error = caught
        raise
    finally:
        if audit:
            audit.finalize(
                complete=error is None,
                status="completed" if error is None else "failed",
                summary=report,
                error=error,
            )


def _attach_graph_export(
    config: dict[str, Any], summary: dict[str, Any], mode: str
) -> dict[str, Any]:
    """Write the derived graph JSON after a successful ingest/expand run."""
    from .graph_export import export_graph

    summary = dict(summary)
    completion = dict(summary.get("completion") or {})
    completion["export_success"] = True
    summary["completion"] = completion
    path = export_graph(config, mode=mode, pipeline_summary=summary)
    summary["graph_export"] = str(path)
    return summary


def main(argv: Optional[list[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(levelname)-7s %(name)s: %(message)s",
    )

    if args.mode == "view":
        from .viewer import main as viewer_main
        return viewer_main(["--input", str(args.input), "--output", str(args.output)])
    if args.mode == "analyze":
        if args.describe:
            from .tabular import describe
            print(json.dumps(describe(args.describe), indent=2, ensure_ascii=False))
            return 0
        try:
            from .analysis.report import run as run_analysis, run_table
            if args.table:
                return run_table(args.table, args.output, args.fail)
        except ImportError as error:
            logger.error('%s. Install the analysis tools: pip install "schain[analysis]"', error)
            return 2
        return run_analysis(
            args.input, args.output, as_of=args.as_of, recent_days=args.recent_days)
    if args.mode == "grain":
        try:
            from .grain.run import run as run_grain
        except ImportError as error:
            logger.error('%s. Install the analysis tools: pip install "schain[analysis]"', error)
            return 2
        periods = [tuple(str(date.fromisoformat(day)) for day in period.split(":", 1))
                   for period in args.download]
        return run_grain(args.table, args.output, news=args.news, periods=periods,
                         llm=build_llm(load_config(args.config)) if args.events else None)
    config = load_config(args.config)
    if getattr(args, "profile", None):
        try:
            config = apply_profile(config, args.profile)
        except (ValueError, OSError) as error:
            logger.error("%s", error)
            return 2
    if args.mode == "evaluate":
        from .validation.gold import evaluate_file
        facts_path = storage_path(config, "extracted_facts")
        if "entities" in json.loads(args.gold.read_text(encoding="utf-8")):
            from .validation.labelled import evaluate_labels_file
            report = evaluate_labels_file(
                args.gold, facts_path, storage_path(config, "edge_support"), split=args.split)
        else:
            report = evaluate_file(args.gold, facts_path)
        payload = json.dumps(report, indent=2, allow_nan=False)
        if args.output:
            from .checkpoint import atomic_write_json
            atomic_write_json(args.output, report)
        print(payload)
        return 0
    if args.mode == "validate":
        return _run_validate(args, config)
    if args.mode == "export":
        # Operate only on persisted artifacts — no LLM, Neo4j, or retrieval.
        return _run_export(args, config)

    # CLI flags override the config file. Seeds are replaced ONLY via --seeds.
    if args.resume:
        config.setdefault("runtime", {})["restart_from_scratch"] = False
        config["runtime"]["resume"] = True
    elif args.restart:
        config.setdefault("runtime", {})["restart_from_scratch"] = True
    if args.no_neo4j:
        config.setdefault("save", {})["enabled"] = False
    elif args.save_override is not None:
        config.setdefault("save", {})["enabled"] = bool(args.save_override)
    postgres_expand = bool(
        args.mode == "expand"
        and (
            str((config.get("state") or {}).get("backend", "sqlite")).casefold() == "postgres"
            or bool((config.get("distributed") or {}).get("enabled", False))
        )
    )
    if args.experiment_id is not None:
        if postgres_expand:
            config.setdefault("state", {})["experiment_id"] = args.experiment_id
        else:
            config.setdefault("checkpoint_store", {})["experiment_id"] = args.experiment_id
            config["checkpoint_store"]["enabled"] = True
    if args.checkpoint_store is not None:
        config.setdefault("checkpoint_store", {})["directory"] = str(args.checkpoint_store)
        config["checkpoint_store"]["enabled"] = True
    if getattr(args, "document_date", None) and args.mode != "update":
        config.setdefault("ingest", {})["document_date"] = args.document_date.isoformat()
    if args.mode == "update" and args.restart:
        logger.error("update continues a stored graph; --restart would delete it")
        return 2
    if args.mode in ("hybrid", "update"):
        if args.allow_name:
            allowed = config.setdefault("hybrid", {}).get("allowed_names") or []
            config["hybrid"]["allowed_names"] = [*allowed, *args.allow_name]
        if args.search_private_names:
            config.setdefault("hybrid", {})["search_private_names"] = True
    if args.mode in ("expand", "hybrid", "update"):
        if args.max_tier is not None:
            config.setdefault("expansion", {})["max_tier"] = args.max_tier
        if args.max_documents is not None:
            # max_documents_per_run wins over max_documents when set, so set both.
            config.setdefault("expansion", {})["max_documents"] = args.max_documents
            config["expansion"]["max_documents_per_run"] = args.max_documents
        if getattr(args, "seeds", None) or getattr(args, "seed", None):
            names = args.seed or next(csv.reader([args.seeds], skipinitialspace=True))
            names = [name.strip() for name in names if name.strip()]
            if names:
                config["seeds"] = {"cli_override": names}
                logger.warning(
                    "explicit --seeds override active (%d seed(s)); "
                    "expansion.yaml seeds were replaced intentionally",
                    len(names),
                )
        log_effective_expansion_config(config)
        validate_expansion_config(config)
    if args.mode in ("hybrid", "update"):
        try:
            if str((config.get("state") or {}).get("backend", "sqlite")).casefold() == "postgres":
                raise ValueError(f"{args.mode} runs on the local checkpoint, not on PostgreSQL")
            if args.mode == "hybrid":
                validate_hybrid(config, args.input)
            elif args.input is not None and not args.input.exists():
                raise ValueError(f"input path does not exist: {args.input}")
        except (ValueError, OSError) as error:
            logger.error("%s", error)
            return 2

    if postgres_expand:
        if args.restart:
            logger.error("--restart is not permitted for a shared PostgreSQL experiment; use a new experiment id")
            return 2
        if args.checkpoint_store is not None or args.force_checkpoint_unlock:
            logger.error("distributed PostgreSQL mode does not use Drive checkpoints or session locks")
            return 2
        try:
            from .distributed.runner import run_distributed_expand
            summary = run_distributed_expand(
                config, tasks_this_session=args.tasks_this_session,
                worker_id=args.worker_id,
            )
        except Exception as error:  # noqa: BLE001 - CLI lifecycle boundary
            logger.error("distributed expand failed: %s: %s", type(error).__name__, error)
            return 1
        print(json.dumps(summary, indent=2, default=str))
        return 0

    save = save_settings(config)
    checkpoint_manager = DurableCheckpointManager.from_config(config, mode=args.mode)
    checkpoint_status = None
    if checkpoint_manager is not None:
        try:
            checkpoint_status = checkpoint_manager.prepare(
                new_run=bool(config.get("runtime", {}).get("restart_from_scratch")),
                force_unlock=bool(args.force_checkpoint_unlock),
            )
        except Exception as error:  # noqa: BLE001 - configuration/recovery boundary
            logger.error("checkpoint preparation failed: %s", error)
            return 2

    from .audit_trace import configure_run_audit
    from .graph_export import export_path
    try:
        if config.get("runtime", {}).get("restart_from_scratch"):
            removed = clear_generated_data(config)
            logger.warning("restart: removed %d generated file(s)", len(removed))
        audit = configure_run_audit(
            config,
            mode=args.mode,
            graph_path=export_path(config),
            input_path=getattr(args, "input", None),
            neo4j_enabled=save["enabled"],
        )
    except Exception as error:  # noqa: BLE001 - release an acquired durable lock
        if checkpoint_manager is not None:
            checkpoint_manager.release()
        logger.error("run setup failed: %s", error)
        return 2
    connection = None
    driver = None
    summary = None
    run_error = None
    try:
        ontology = load_ontology(config)
        connection = state.connect(storage_path(config, "state_db"))
        llm = build_llm(config)
        judge_llm = build_judge_llm(config)
        if save["enabled"]:
            driver = open_driver(config)
        if args.mode == "ingest":
            summary = run_ingest(
                config, connection, llm, ontology, driver, args.input,
                checkpoint_manager=checkpoint_manager, judge_llm=judge_llm,
            )
        elif args.mode == "hybrid":
            summary = run_hybrid(
                config, connection, llm, ontology, driver, args.input,
                checkpoint_manager=checkpoint_manager, judge_llm=judge_llm,
                fill_gaps=args.fill_gaps,
            )
        elif args.mode == "update":
            from .weekly.update import run_update
            summary = run_update(
                config, connection, llm, ontology, driver,
                day=args.as_of or datetime.now(timezone.utc).date(), input_path=args.input,
                searches=args.search, discover=args.discover,
                document_date=args.document_date.isoformat() if args.document_date else None,
                checkpoint_manager=checkpoint_manager, judge_llm=judge_llm,
            )
        else:
            summary = run_expand(
                config, connection, llm, ontology, driver,
                checkpoint_manager=checkpoint_manager, judge_llm=judge_llm,
            )
        if checkpoint_manager is not None:
            summary["checkpoint_store"] = {
                **checkpoint_manager.status(), **(checkpoint_status or {}),
            }
        if args.mode != "update":       # the graph of a week is already in its folder
            summary = _attach_graph_export(config, summary, args.mode)
    except LLMGenerationError as error:
        run_error = error
        logger.error(
            "LLM call failed (%s). Check that the server at %s is running and that "
            "llm.model matches what it serves.",
            error, config.get("llm", {}).get("base_url", "the configured base_url"),
        )
        return 1
    except Exception as error:  # noqa: BLE001 - report what failed, then stop
        run_error = error
        logger.error("%s failed: %s: %s", args.mode, type(error).__name__, error)
        return 1
    finally:
        if audit is not None:
            status = (
                "failed" if run_error is not None
                else "completed_with_document_failures"
                if summary and summary.get("documents_failed")
                else "completed"
            )
            try:
                audit.finalize(
                    complete=(
                        run_error is None
                        and not (summary and summary.get("documents_failed"))
                    ),
                    status=status,
                    summary=summary,
                    error=run_error,
                )
                if summary is not None:
                    summary["audit_trace"] = str(audit.output_path)
            except Exception:  # noqa: BLE001 - graph result must survive audit finalization
                logger.exception("could not finalize audit trace %s", audit.output_path)
        if checkpoint_manager is not None and connection is not None:
            try:
                generation = checkpoint_manager.snapshot(connection, reason="run_finalized")
                if summary is not None:
                    summary.setdefault("checkpoint_store", {}).update(
                        checkpoint_manager.status()
                    )
                    summary["checkpoint_store"]["last_snapshot"] = generation
            except Exception as error:  # noqa: BLE001 - durability failure is a run failure
                logger.error("final durable checkpoint failed: %s", error)
                run_error = run_error or error
        if driver is not None:
            driver.close()
        if connection is not None:
            connection.close()
        if checkpoint_manager is not None:
            checkpoint_manager.release()

    if run_error is not None:
        return 1

    logger.info(
        "done documents=%s facts=%s nodes=%s relationships=%s frontier=%s "
        "graph_export=%s elapsed=%ss",
        summary.get("documents_processed", summary.get("documents")),
        summary.get("facts"),
        summary.get("nodes_merged", summary.get("nodes")),
        summary.get("relationships_merged", summary.get("relationships")),
        summary.get("frontier"),
        summary.get("graph_export"),
        summary.get("elapsed_seconds"),
    )
    print(json.dumps(summary, indent=2, default=str))
    if summary.get("documents_failed") and not (
            summary.get("documents_processed") or summary.get("documents_skipped")):
        logger.error("no document could be read; %s failed, see the messages above",
                     summary["documents_failed"])
        return 1
    if summary.get("documents_failed"):
        logger.warning("the graph is incomplete: %s document(s) failed; the same command reads them again",
                       summary["documents_failed"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
