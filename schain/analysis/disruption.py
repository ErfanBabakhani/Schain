"""What a supply graph loses when companies, relations or whole regions fail.

Removal follows Kim et al. (2015): a network is disrupted when no path from source to
sink is left. The seeds are never removed. No recovery or spreading rate is assumed.
"""
from __future__ import annotations

import random
from typing import Any, Collection, Iterable, Optional

import networkx as nx

from .metrics import distances_to_seed, largest_component, seeds_of, single_points

STRATEGIES = ("random", "degree", "betweenness")


def losses(graph: nx.DiGraph, removed: Collection[Any], before: Optional[set] = None) -> dict[str, float]:
    """The state after ``removed`` failed, against the suppliers that had a path before.

    ``reachable`` keeps the suppliers of the intact graph in the denominator, so a failed
    supplier counts as lost. ``cut_off`` looks only at suppliers that did not fail
    themselves: it is the damage that travels through the network.
    """
    removed = set(removed)
    seeds = seeds_of(graph)
    before = set(distances_to_seed(graph, seeds)) if before is None else before
    left = set(distances_to_seed(graph, seeds, removed))
    standing = before - removed
    rest = graph.subgraph(node for node in graph if node not in removed)
    return {
        "reachable": len(left) / len(before) if before else 0.0,
        "cut_off": len(standing - left) / len(standing) if standing else 0.0,
        "largest_component": largest_component(rest) / len(graph) if len(graph) else 0.0,
    }


def removal_orders(
    graph: nx.DiGraph, strategy: str, rng: random.Random, repeats: int = 1,
) -> list[list[Any]]:
    """Suppliers with a path to a seed, in the order they fail, drawn ``repeats`` times.

    Targeted orders use the ranking of the intact graph. Equal ranks fall in random order.
    """
    if strategy == "random":
        score = dict.fromkeys(graph, 0)
    elif strategy == "degree":
        score = dict(graph.degree)
    elif strategy == "betweenness":
        score = nx.betweenness_centrality(graph)
    else:
        raise ValueError(f"unknown strategy {strategy!r}, expected one of {STRATEGIES}")
    nodes = sorted(distances_to_seed(graph, seeds_of(graph)), key=str)
    return [sorted(rng.sample(nodes, len(nodes)), key=lambda node: -score[node])
            for _ in range(repeats)]


def _quantile(values: list[float], share: float) -> float:
    values = sorted(values)
    return values[round(share * (len(values) - 1))]


def removal_curves(
    graph: nx.DiGraph, shares: Iterable[float] = tuple(step / 20 for step in range(1, 11)),
    *, repeats: int = 200, seed: int = 0,
) -> list[dict[str, Any]]:
    """Losses as a growing share of the suppliers fails, at random and by rank.

    Every order is drawn ``repeats`` times; ``low`` and ``high`` hold 90% of the runs.
    """
    rng = random.Random(seed)
    before = set(distances_to_seed(graph, seeds_of(graph)))
    rows = []
    for strategy in STRATEGIES:
        orders = removal_orders(graph, strategy, rng, repeats)
        for share in shares:
            runs = [losses(graph, order[:round(share * len(order))], before) for order in orders]
            reach = [run["reachable"] for run in runs]
            rows.append({
                "strategy": strategy, "removed_share": share,
                **{key: sum(run[key] for run in runs) / len(runs) for key in runs[0]},
                "low": _quantile(reach, 0.05), "high": _quantile(reach, 0.95),
            })
    return rows


def network_resilience(
    graph: nx.DiGraph, sources: Collection[Any], sinks: Collection[Any], *,
    probability: float = 0.5, runs: int = 30_000, seed: int = 0,
) -> float:
    """Share of disruptions that leave a path from a source to a sink (Kim et al. 2015).

    Every company and every relation between them fails with the same probability. The
    paper states no number; 0.5 makes all combinations equally likely and reproduces its
    block-diagonal network.
    """
    rng = random.Random(seed)
    sources, sinks = set(sources), set(sinks)
    protected = sources | sinks
    survived = 0
    for _ in range(runs):
        # A company or relation fails once per run, so it is drawn when first met.
        reached, stack, failed = set(sources), list(sources), set()
        while stack:
            for customer in graph.succ[stack.pop()]:
                if customer in reached or customer in failed or rng.random() < probability:
                    continue
                if customer not in protected and rng.random() < probability:
                    failed.add(customer)
                    continue
                reached.add(customer)
                stack.append(customer)
            if reached & sinks:
                survived += 1
                break
    return survived / runs


def region_losses(graph: nx.DiGraph, regions: dict[str, set[Any]]) -> list[dict[str, Any]]:
    """Losses when all companies of one region fail together."""
    seeds = seeds_of(graph)
    before = set(distances_to_seed(graph, seeds))
    rows = []
    for region, members in regions.items():
        inside = {node for node in members if node in graph and node not in seeds}
        if inside:
            rows.append({"region": region, "companies": len(inside), **losses(graph, inside, before)})
    return sorted(rows, key=lambda row: (row["reachable"], row["region"]))


def _ranking(graph: nx.DiGraph, measure: str, top: int) -> list[Any]:
    seeds = seeds_of(graph)
    score = (nx.betweenness_centrality(graph) if measure == "betweenness"
             else single_points(graph, seeds)[0])
    ranked = [node for node in score if score[node] > 0 and node not in seeds]
    return sorted(ranked, key=lambda node: (-score[node], str(node)))[:top]


def ranking_stability(
    graph: nx.DiGraph, *, changes: Iterable[float] = (0.1, 0.2, 0.3), top: int = 10,
    repeats: int = 50, seed: int = 0,
) -> list[dict[str, Any]]:
    """How much of the list of critical companies survives errors in the graph.

    Relations read from text are incomplete and sometimes wrong. So a share of them is
    left out, or as many false ones are added, and the first ``top`` places are compared
    with those of the graph as it is.
    """
    rng = random.Random(seed)
    edges = sorted(graph.edges, key=str)
    seeds = seeds_of(graph)
    suppliers = sorted((node for node in graph if node not in seeds), key=str)
    everyone = sorted(graph, key=str)
    # Pairs that could still be linked; without any, no false relation can be added.
    free = len(suppliers) * (len(everyone) - 1) - sum(a not in seeds for a, _ in edges)
    rows = []
    for measure in ("betweenness", "cuts_off"):
        first = _ranking(graph, measure, top)
        if not first:
            continue
        for change in changes:
            count = round(change * len(edges))
            for error in ("missing", "false"):
                if not count or (error == "false" and free < count):
                    continue
                kept = []
                for _ in range(repeats):
                    other = graph.copy()
                    if error == "missing":
                        other.remove_edges_from(rng.sample(edges, count))
                    else:
                        while other.number_of_edges() < len(edges) + count:
                            a, b = rng.choice(suppliers), rng.choice(everyone)
                            if a != b:
                                other.add_edge(a, b)
                    again = _ranking(other, measure, len(first))
                    kept.append(len(set(first) & set(again)) / len(first))
                rows.append({
                    "measure": measure, "error": error, "share": change,
                    "places": len(first), "kept": sum(kept) / len(kept), "low": _quantile(kept, 0.05),
                })
    return rows
