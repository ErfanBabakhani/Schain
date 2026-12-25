"""Resilience metrics on small networks whose answers are known without running code."""
import random
from datetime import date

import pandas as pd
import pytest

nx = pytest.importorskip("networkx")

from schain.analysis import disruption, flows, metrics  # noqa: E402

# Kim, Chen and Linderman (2015), Fig. 3: 12 is the source and 1 the sink.
BLOCK_DIAGONAL = [
    (12, 4), (4, 3), (4, 2), (3, 2), (2, 1), (12, 11), (11, 10), (11, 9), (10, 9), (9, 1),
    (12, 8), (8, 7), (8, 6), (8, 5), (7, 6), (7, 5), (6, 5), (5, 1)]
CENTRALIZED = [(12, n) for n in range(2, 12)] + [
    (n, hub) for n in range(4, 12) for hub in (2, 3)] + [(2, 3), (2, 1), (3, 1)]


def network(edges, seeds=("S",)):
    graph = nx.DiGraph(edges)
    graph.add_nodes_from(seeds)
    for node in graph:
        graph.nodes[node].update(name=str(node), seed=node in seeds)
    return graph


CHAIN = network([("A", "B"), ("B", "C"), ("C", "S")])
STAR = network([(name, "S") for name in "ABCD"])
DIAMOND = network([("A", "B"), ("A", "C"), ("B", "S"), ("C", "S")])


def rows(graph):
    return {row["name"]: row for row in metrics.structure(graph)["companies"]}


def test_in_a_chain_every_company_cuts_off_all_before_it():
    result = metrics.structure(CHAIN)
    assert {name: row["cuts_off"] for name, row in rows(CHAIN).items()} == {
        "A": 0, "B": 1, "C": 2, "S": 0}
    assert {name: row["tier"] for name, row in rows(CHAIN).items()} == {
        "A": 3, "B": 2, "C": 1, "S": 0}
    # B lies on A-C and A-S, C on A-S and B-S, of (n-1)(n-2) = 6 ordered pairs.
    assert rows(CHAIN)["B"]["betweenness"] == pytest.approx(2 / 6)
    assert result["cut_relations"][0] == {
        "supplier": "C", "customer": "S", "cuts_off": 3, "state": None, "last_confirmed": None}
    assert result["summary"]["mean_path_length"] == 2
    assert disruption.losses(CHAIN, ["C"]) == {
        "reachable": 0.0, "cut_off": 1.0, "largest_component": 0.5}


def test_in_a_star_a_failure_stays_with_the_supplier_that_failed():
    assert all(row["cuts_off"] == 0 for row in rows(STAR).values())
    assert disruption.losses(STAR, ["A"])["reachable"] == 0.75
    assert disruption.losses(STAR, ["A"])["cut_off"] == 0
    assert metrics.degree_centralization(STAR) == 1
    # One layer: every path has length one and nobody lies between others.
    assert metrics.structure(STAR)["summary"]["max_betweenness"] == 0


def test_a_second_route_protects_the_supplier_behind_it():
    assert rows(DIAMOND)["B"]["cuts_off"] == rows(DIAMOND)["C"]["cuts_off"] == 0
    assert disruption.losses(DIAMOND, ["B"])["cut_off"] == 0
    assert disruption.losses(DIAMOND, ["B", "C"]) == {
        "reachable": 0.0, "cut_off": 1.0, "largest_component": 0.25}


def test_two_seeds_and_a_cycle():
    graph = network([("A", "B"), ("B", "A"), ("B", "S"), ("A", "T")], seeds=("S", "T"))
    assert {name: row["tier"] for name, row in rows(graph).items()} == {"S": 0, "T": 0, "A": 1, "B": 1}
    assert all(row["cuts_off"] == 0 for row in rows(graph).values())


def test_a_graph_without_seed_or_edges_gives_empty_answers():
    empty = network([], seeds=())
    assert metrics.structure(empty)["summary"]["companies"] == 0
    lonely = metrics.structure(network([]))["summary"]
    assert lonely["suppliers_with_a_path"] == 0 and lonely["mean_path_length"] is None
    assert disruption.losses(network([]), [])["reachable"] == 0
    assert metrics.structure(network([("A", "B")], seeds=()))["summary"]["suppliers_with_a_path"] == 0


@pytest.mark.parametrize("edges, walks, centralization, density, betweenness", [
    (BLOCK_DIAGONAL, 8, 0.1091, 0.14, 1.33), (CENTRALIZED, 27, 0.6727, 0.22, 0.75)])
def test_table_3_of_kim_2015(edges, walks, centralization, density, betweenness):
    graph = network(edges, seeds=(1,))
    assert len(list(nx.all_simple_paths(graph, 12, 1))) == walks
    assert metrics.degree_centralization(graph) == pytest.approx(centralization, abs=5e-5)
    assert metrics.structure(graph)["coverage"]["density"] == pytest.approx(density, abs=5e-3)
    raw = nx.betweenness_centrality(graph, normalized=False)
    assert sum(raw.values()) / len(raw) == pytest.approx(betweenness, abs=5e-3)


def test_network_resilience_matches_the_paper_and_exact_values():
    block = network(BLOCK_DIAGONAL, seeds=(1,))
    assert disruption.network_resilience(block, [12], [1]) == pytest.approx(0.11, abs=0.01)
    # A chain with two companies and three relations survives only if all five hold.
    chain = network([("A", "B"), ("B", "C"), ("C", "S")])
    for p in (0.1, 0.5):
        assert disruption.network_resilience(chain, ["A"], ["S"], probability=p) == pytest.approx(
            (1 - p) ** 5, abs=0.01)
    # Two separate routes: 1 - (1 - (1-p)^3)^2.
    assert disruption.network_resilience(DIAMOND, ["A"], ["S"]) == pytest.approx(
        1 - (1 - 0.125) ** 2, abs=0.01)


def test_cut_off_counts_agree_with_removing_each_company():
    rng = random.Random(3)
    for _ in range(40):
        edges = {(rng.randrange(1, 14), rng.randrange(0, 14)) for _ in range(20)}
        graph = network([(a, b) for a, b in edges if a != b], seeds=(0,))
        before = set(metrics.distances_to_seed(graph, [0]))
        companies, relations = metrics.single_points(graph, [0])
        for node in set(graph) - {0}:
            left = set(metrics.distances_to_seed(graph, [0], [node]))
            assert companies.get(node, 0) == len(before - left - {node})
        for edge in graph.edges:
            less = graph.copy()
            less.remove_edge(*edge)
            assert relations.get(edge, 0) == len(before - set(metrics.distances_to_seed(less, [0])))


def test_removal_curves_are_repeatable_and_keep_the_seed():
    curves = disruption.removal_curves(CHAIN, [0.34, 1.0], repeats=30, seed=1)
    assert curves == disruption.removal_curves(CHAIN, [0.34, 1.0], repeats=30, seed=1)
    assert all(row["reachable"] == 0 for row in curves if row["removed_share"] == 1.0)
    # One of three fails: 0, 1/3 or 2/3 of the suppliers keep a path.
    first = next(row for row in curves if row["strategy"] == "random")
    assert 0.15 < first["reachable"] < 0.5 and first["low"] == 0 and first["high"] == pytest.approx(2 / 3)
    with pytest.raises(ValueError):
        disruption.removal_orders(CHAIN, "wealth", random.Random(0))


def test_a_region_fails_as_a_whole():
    result = disruption.region_losses(DIAMOND, {"north": {"B", "C"}, "south": {"A", "S"}, "far": {"X"}})
    assert [(row["region"], row["companies"], row["cut_off"]) for row in result] == [
        ("north", 2, 1.0), ("south", 1, 0.0)]


def test_ranking_stability_is_a_share_and_skips_flat_graphs():
    result = disruption.ranking_stability(CHAIN, changes=(0.3,), repeats=20)
    assert {(row["measure"], row["error"]) for row in result} == {
        (m, e) for m in ("betweenness", "cuts_off") for e in ("missing", "false")}
    assert all(0 <= row["low"] <= row["kept"] <= 1 for row in result)
    assert disruption.ranking_stability(STAR) == []
    full = network([("A", "S"), ("A", "B"), ("B", "A"), ("B", "S")])
    assert {row["error"] for row in disruption.ranking_stability(full, changes=(0.3,), repeats=3)} <= {"missing"}


def bundle(*edges):
    ids = sorted({name for a, b, *_ in edges for name in (a, b)})
    return {
        "nodes": [{"id": name, "name": name.upper(), "is_seed": name == "s"} for name in ids],
        "edges": [{"source": a, "target": b, "relation": relation, "temporal": time}
                  for a, b, relation, time in edges]}


def test_each_scenario_uses_its_own_relations():
    data = bundle(
        ("a", "s", "suppliesTo", {"supply_state": "active", "last_confirmed": "2026-12-01"}),
        ("b", "s", "suppliesTo", {"supply_state": "ending", "last_confirmed": "2020-01-01"}),
        ("c", "s", "suppliesTo", {"supply_state": "contested"}),
        ("d", "s", "suppliesTo", {"supply_state": "uncertain"}),
        ("e", "s", "suppliesTo", {"supply_state": "ended"}),
        ("f", "s", "suppliesTo", {"supply_state": "planned"}),
        ("g", "s", "suppliesTo", {"supply_state": "active", "change": "paused"}),
        ("h", "s", "owns", None), ("i", "s", "suppliesTo", None), ("s", "s", "suppliesTo", None))
    used = {
        scenario: "".join(sorted(a for a, _ in metrics.supply_graph(
            data, scenario, as_of=date(2026, 12, 25)).edges))
        for scenario in metrics.SCENARIOS}
    assert used == {"main": "abi", "recently_confirmed": "a", "with_contested": "abci",
                    "with_uncertain": "abcdi"}
    with pytest.raises(ValueError):
        metrics.supply_graph(data, "all")


def test_contested_relations_change_only_their_own_numbers():
    from schain.analysis.report import analyze, render

    certain = [("a", "b", "suppliesTo", {"supply_state": "active"}), ("b", "s", "suppliesTo", None)]
    options = {"as_of": date(2026, 12, 25), "repeats": 20}
    before = analyze(bundle(*certain), **options)
    after = analyze(bundle(*certain, ("a", "s", "suppliesTo", {"supply_state": "contested"})), **options)
    assert before["with_contested"] is None and "contested relations count" not in render(before)
    assert after["removal"] == before["removal"] and after["scenarios"]["main"] == before["scenarios"]["main"]
    # With its second, disputed route company A no longer depends on B.
    half = [{(row["strategy"], row["removed_share"]): row["cut_off"] for row in rows}["betweenness", 0.5]
            for rows in (after["removal"], after["with_contested"]["removal"])]
    assert half == [1.0, 0.0]
    assert "with them" in render(after)


FLOWS = pd.DataFrame(
    [("A", "X", "corn", 70), ("B", "X", "corn", 20), ("C", "X", "corn", 10), ("C", "Y", "corn", 5),
     ("C", "Y", "corn", 0)],
    columns=["origin", "destination", "product", "weight"])


def test_concentration_of_a_known_split():
    result = flows.concentration(FLOWS[FLOWS.destination == "X"])
    assert result["hhi"] == pytest.approx(0.54) and result["effective_origins"] == pytest.approx(1 / 0.54)
    assert (result["largest_origin"], result["largest_share"]) == ("A", pytest.approx(0.7))
    assert flows.concentration(FLOWS.head(0))["hhi"] is None


def test_a_small_loss_can_leave_a_destination_with_nothing():
    lost = flows.loss(FLOWS, ["C"])
    assert lost["lost_share"] == pytest.approx(15 / 105)
    assert lost["uncovered"] == [("Y", "corn")] and lost["pair_coverage"] == 0.5
    table = flows.single_losses(FLOWS, keep=["B"])
    assert list(table["origin"]) == ["A", "C"] and list(table["pairs_without_any_origin"]) == [0, 1]
    curve = flows.removal_curve(FLOWS)
    assert list(curve["remaining_share"]) == pytest.approx([1, 35 / 105, 15 / 105, 0])
    total = flows.summary(FLOWS)
    assert total["pairs_with_one_origin"] == 1
    assert total["pair_hhi_weighted"] == pytest.approx((0.54 * 100 + 1 * 5) / 105)


def test_what_the_others_could_replace_depends_on_their_volume():
    table = FLOWS.assign(**{"group:port": ["P", "Q", "P", "Q", "Q"]})
    case = flows.scenario(table, {"origin": ["A"]})
    more = {row["more"]: row for row in case["replacement"]}
    # A sent 70 to X. B and C send 30 there, and 35 of the product in all.
    assert more[1.0]["by_present_origins"] == pytest.approx(30 / 70)
    assert more[1.0]["by_any_origin"] == pytest.approx(35 / 70)
    assert more[0.1]["by_present_origins"] == pytest.approx(3 / 70)
    assert case["pairs_hit"] == [{"destination": "X", "product": "corn", "lost": 70.0, "lost_share": 0.7}]
    # Two things fail together: everything that names one of them is lost.
    both = flows.scenario(table, {"origin": ["B"], "group:port": ["P"]})
    assert both["lost_share"] == pytest.approx(100 / 105) and both["uncovered"] == [("X", "corn")]
    assert flows.loss(FLOWS, ["B"])["replaceable"] == 1.0
    for wrong in ({"origin": ["Z"]}, {"group:route": ["R"]}):
        with pytest.raises(ValueError):
            flows.scenario(table, wrong)


@pytest.mark.parametrize("weight", [-1, "many", None])
def test_a_flow_without_a_usable_weight_is_an_error(weight):
    with pytest.raises(ValueError):
        flows.concentration(FLOWS.assign(weight=weight))
    with pytest.raises(ValueError):
        flows.concentration(FLOWS.drop(columns="product"))


@pytest.mark.parametrize("column", ["origin", "destination", "product"])
@pytest.mark.parametrize("empty", [None, " "])
def test_a_flow_without_a_name_is_an_error(column, empty):
    """Grouping would drop it, and the share of the others would look like all of the trade."""
    rows = [{"origin": "A", "destination": "B", "product": "corn", "weight": 1}]
    rows.append({**rows[0], column: empty, "weight": 9})
    with pytest.raises(ValueError, match=f"without {column}"):
        flows.summary(pd.DataFrame(rows))


def test_analyze_writes_a_report_from_a_graph_file(tmp_path, capsys):
    import json

    from schain.__main__ import main

    day = {"supply_state": "active", "last_confirmed": "2026-12-01"}
    data = bundle(("a", "b", "suppliesTo", day), ("b", "s", "suppliesTo", day),
                  ("c", "s", "suppliesTo", {"supply_state": "ended"}), ("b", "z", "locatedIn", None))
    source = tmp_path / "graph.json"
    source.write_text(json.dumps(data), encoding="utf-8")
    assert main(["analyze", "--input", str(source), "--output", str(tmp_path / "out"),
                 "--as-of", "2026-12-25"]) == 0
    result = json.loads((tmp_path / "out" / "resilience.json").read_text(encoding="utf-8"))
    assert result["scenarios"]["main"]["suppliers_with_a_path"] == 2
    assert result["regions"][0] == {
        "region": "Z", "companies": 1, "reachable": 0.0, "cut_off": 1.0,
        "largest_component": pytest.approx(1 / 3)}
    page = (tmp_path / "out" / "resilience.md").read_text(encoding="utf-8")
    assert "| B | 1 | 1 |" in page and "2 of 2 companies" in page
    source.write_text("[]", encoding="utf-8")
    with pytest.raises(ValueError):
        main(["analyze", "--input", str(source)])
