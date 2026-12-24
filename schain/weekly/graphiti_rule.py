"""The temporal rule of Graphiti, run as published.

Copied from graphiti_core/utils/maintenance/edge_operations.py of getzep/graphiti, commit
25279ec4ce3bb15c31adfd3bcd4f37093de8c099. Copyright 2024, Zep Software, Inc.
Licensed under the Apache License, Version 2.0; you may obtain a copy of the License at
http://www.apache.org/licenses/LICENSE-2.0. Distributed on an "AS IS" basis, without
warranties or conditions of any kind.

Changes: `Edge` stands for `EntityEdge` with only the fields used here, dates are plain days,
so `ensure_utc` and `utc_now` are gone, and the wall-clock time `expired_at` is a flag. The
comparisons and their order are unchanged.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from typing import Optional


@dataclass
class Edge:
    fact: str
    valid_at: Optional[date] = None
    invalid_at: Optional[date] = None
    expired: bool = False


def apply_temporal_invalidation(resolved_edge: Edge, invalidation_candidates: list[Edge]) -> list[Edge]:
    """Expire the resolved edge and any candidate it contradicts."""
    # The edge arrived with an end date, so it is already historical.
    if resolved_edge.invalid_at and not resolved_edge.expired:
        resolved_edge.expired = True

    # A candidate that starts later supersedes this edge, so expire this one instead.
    if not resolved_edge.expired:
        invalidation_candidates.sort(key=lambda c: (c.valid_at is None, c.valid_at or date.max))
        for candidate in invalidation_candidates:
            if (
                candidate.valid_at is not None
                and resolved_edge.valid_at is not None
                and candidate.valid_at > resolved_edge.valid_at
            ):
                resolved_edge.invalid_at = candidate.valid_at
                resolved_edge.expired = True
                break

    return resolve_edge_contradictions(resolved_edge, invalidation_candidates)


def resolve_edge_contradictions(resolved_edge: Edge, invalidation_candidates: list[Edge]) -> list[Edge]:
    # Determine which contradictory edges need to be expired
    invalidated_edges: list[Edge] = []
    for edge in invalidation_candidates:
        # (Edge invalid before new edge becomes valid) or (new edge invalid before edge becomes valid)
        if (
            edge.invalid_at is not None
            and resolved_edge.valid_at is not None
            and edge.invalid_at <= resolved_edge.valid_at
        ) or (
            edge.valid_at is not None
            and resolved_edge.invalid_at is not None
            and resolved_edge.invalid_at <= edge.valid_at
        ):
            continue
        # New edge invalidates edge
        elif (
            edge.valid_at is not None
            and resolved_edge.valid_at is not None
            and edge.valid_at < resolved_edge.valid_at
        ):
            edge.invalid_at = resolved_edge.valid_at
            edge.expired = True
            invalidated_edges.append(edge)

    return invalidated_edges
