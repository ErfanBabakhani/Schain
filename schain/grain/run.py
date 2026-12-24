"""python -m schain grain"""
from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Optional

from . import events, insights, tables

logger = logging.getLogger(__name__)


def run(
    table: Path, folder: Path, *, news: Optional[Path] = None, llm: Any = None,
    periods: Optional[list[tuple[str, str]]] = None,
) -> int:
    """Graphs and report from the tables. The news is read only with a model."""
    if periods:
        table, news = tables.download(periods, folder / "source")
    flows = tables.load(table)
    found = None
    if llm is not None:
        if news is None:
            raise ValueError("reading events needs the news file")
        items = json.loads(news.read_text(encoding="utf-8"))
        places = {name for column in ("origin", "product", "destination") for name in flows[column]}
        found = events.read_news(llm, items, places, folder / "answers")
        if found["failed"]:
            logger.warning("%d of %d news items could not be read; run again to retry them",
                           len(found["failed"]), len(items))
    result = insights.write(flows, folder, found)
    print(json.dumps({"report": str(folder / "insights.md"), "graphs": len(result["weeks"]),
                      "events": result["events"]}, indent=2))
    return 0
