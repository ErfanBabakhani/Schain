"""Structure of a multi-tier supply graph: who feeds the seed companies, and through whom.

An edge runs from supplier to customer. Definitions follow Kim et al. (2011, 2015); see
docs/SOURCES.md. Reachability is the share of suppliers that still have a path to a seed,
adapted from the availability of Zhao et al. (2011).

A path that breaks means that no other route is known. It does not mean that production
stops: stock, contracts and suppliers that no source names are not in the graph.
"""
from __future__ import annotations

from collections import deque
from datetime import date, timedelta
from typing import Any, Collection, Iterable, Optional

import networkx as nx

# Which relation states count as supply that runs today. "ended" and "planned" never do.
SCENARIOS: dict[str, frozenset[str]] = {
    "main": frozenset({"active", "ending"}),
    "recently_confirmed": frozenset({"active", "ending"}),
    "with_contested": frozenset({"active", "ending", "contested"}),
    "with_uncertain": frozenset({"active", "ending", "contested", "uncertain"}),
}
_ROOT = ("root",)


def supply_graph(
    bundle: dict[str, Any], scenario: str = "main", *,
    as_of: Optional[date] = None, recent_days: int = 365,
) -> nx.DiGraph:
    """The supply relations of an exported graph that count in ``scenario``.

    Ownership, products and locations are not supply paths. A graph from before relations
    had a state is read as active.
    """
    if scenario not in SCENARIOS:
        raise ValueError(f"unknown scenario {scenario!r}, expected one of {sorted(SCENARIOS)}")
    names = {node["id"]: node for node in bundle.get("nodes") or []}
    oldest = (as_of or date.today()) - timedelta(days=recent_days)
    graph = nx.DiGraph()
    for node in names.values():
        if node.get("is_seed"):
            graph.add_node(node["id"], name=node.get("name") or node["id"], seed=True)
    for edge in bundle.get("edges") or []:
        source, target = edge.get("source"), edge.get("target")
        if edge.get("relation") != "suppliesTo" or source == target:
            continue
        time = edge.get("temporal") or {}
        if (time.get("supply_state") or "active") not in SCENARIOS[scenario]:
            continue
        if time.get("change") == "paused":
            continue
        if scenario == "recently_confirmed":
            confirmed = time.get("last_confirmed")
            if not confirmed or date.fromisoformat(str(confirmed)[:10]) < oldest:
                continue
        for node in (source, target):
            if node not in graph:
                graph.add_node(node, name=names.get(node, {}).get("name") or node, seed=False)
        graph.add_edge(source, target, state=time.get("supply_state") or "active",
                       last_confirmed=time.get("last_confirmed"))
    return graph


def seeds_of(graph: nx.DiGraph) -> set[Any]:
    return {node for node, is_seed in graph.nodes(data="seed") if is_seed}


def distances_to_seed(
    graph: nx.DiGraph, seeds: Collection[Any], removed: Collection[Any] = (),
) -> dict[Any, int]:
    """Steps from every supplier that reaches a seed to the nearest seed, seeds left out."""
    removed = set(removed)
    distance = {seed: 0 for seed in seeds if seed in graph and seed not in removed}
    queue = deque(distance)
    while queue:
        customer = queue.popleft()
        for supplier in graph.pred[customer]:
            if supplier not in distance and supplier not in removed:
                distance[supplier] = distance[customer] + 1
                queue.append(supplier)
    return {node: steps for node, steps in distance.items() if steps}


def single_points(
    graph: nx.DiGraph, seeds: Collection[Any],
) -> tuple[dict[Any, int], dict[tuple[Any, Any], int]]:
    """How many other suppliers lose every path to a seed when one company, or one
    relation, fails.

    On the graph turned around, a company that lies on every path from the seeds to a
    supplier dominates that supplier. The dominator tree gives all of them at once.
    Only companies and relations that cut something off are returned.
    """
    turned = nx.DiGraph()
    turned.add_edges_from((_ROOT, seed) for seed in seeds if seed in graph)
    if not turned:
        return {}, {}
    for supplier, customer in graph.edges:
        turned.add_edge(customer, ("relation", supplier, customer))
        turned.add_edge(("relation", supplier, customer), supplier)
    parent = nx.immediate_dominators(turned, _ROOT)
    is_relation = {node: isinstance(node, tuple) and node[:1] == ("relation",) for node in parent}
    companies: dict[Any, int] = {}
    relations: dict[tuple[Any, Any], int] = {}
    seeds = set(seeds)
    for supplier in parent:
        if supplier == _ROOT or is_relation[supplier] or supplier in seeds:
            continue
        above = parent[supplier]
        while above is not None and above != _ROOT:
            if is_relation[above]:
                relations[above[1:]] = relations.get(above[1:], 0) + 1
            elif above not in seeds:
                companies[above] = companies.get(above, 0) + 1
            above = parent[above]
    return companies, relations


def degree_centralization(graph: nx.DiGraph, without: Iterable[Any] = ()) -> Optional[float]:
    """Freeman's centralization of the total degree: 0 for a ring, 1 for a star."""
    plain = nx.Graph(graph)
    plain.remove_nodes_from(list(without))
    size = plain.number_of_nodes()
    if size < 3:
        return None
    degrees = [degree for _, degree in plain.degree]
    return sum(max(degrees) - degree for degree in degrees) / ((size - 1) * (size - 2))


def largest_component(graph: nx.DiGraph) -> int:
    return max((len(part) for part in nx.weakly_connected_components(graph)), default=0)


def structure(graph: nx.DiGraph) -> dict[str, Any]:
    """Company table and network summary of one supply graph."""
    seeds = seeds_of(graph)
    size, arcs = graph.number_of_nodes(), graph.number_of_edges()
    distance = distances_to_seed(graph, seeds)
    between = nx.betweenness_centrality(graph)
    cut, cut_relations = single_points(graph, seeds)
    scale = max(1, size - 1)
    companies = [
        {
            "id": node, "name": graph.nodes[node]["name"], "seed": node in seeds,
            "tier": 0 if node in seeds else distance.get(node),
            "suppliers": graph.in_degree(node), "customers": graph.out_degree(node),
            "in_degree": graph.in_degree(node) / scale,
            "out_degree": graph.out_degree(node) / scale,
            "betweenness": between[node],
            "cuts_off": cut.get(node, 0),
        }
        for node in graph
    ]
    companies.sort(key=lambda row: (-row["cuts_off"], -row["betweenness"], str(row["id"])))
    tiers: dict[int, int] = {}
    for steps in distance.values():
        tiers[steps] = tiers.get(steps, 0) + 1
    others = [value for node, value in between.items() if node not in seeds]
    mean = sum(others) / len(others) if others else 0.0
    return {
        "companies": companies,
        "cut_relations": [
            {"supplier": graph.nodes[a]["name"], "customer": graph.nodes[b]["name"], "cuts_off": lost,
             "state": graph.edges[a, b].get("state"),
             "last_confirmed": graph.edges[a, b].get("last_confirmed")}
            for (a, b), lost in sorted(
                cut_relations.items(), key=lambda item: (-item[1], str(item[0])))
        ],
        "summary": {
            "companies": size, "relations": arcs, "seeds": len(seeds),
            "suppliers_with_a_path": len(distance),
            "suppliers_per_tier": dict(sorted(tiers.items())),
            "mean_path_length": sum(distance.values()) / len(distance) if distance else None,
            "max_path_length": max(distance.values(), default=None),
            "largest_component": largest_component(graph),
            "companies_that_cut_others_off": len(cut),
            "max_betweenness": max(others, default=None),
            "std_betweenness": (
                (sum((value - mean) ** 2 for value in others) / len(others)) ** 0.5
                if others else None),
            "centralization": degree_centralization(graph),
            "centralization_without_seeds": degree_centralization(graph, seeds),
        },
        # These grow with the number of texts that were read, not with resilience.
        "coverage": {
            "density": nx.density(graph), "mean_degree": arcs / size if size else None,
        },
    }
