"""Concentration and disruption of weighted flows with one layer: origin -> destination.

In such a table every path has length one and betweenness is zero, so the questions are
different: how much rests on the largest origins, and who has no other one. The input
has the columns ``origin``, ``destination``, ``product`` and ``weight``.

The numbers describe observed flows. That another origin served a destination too does not
mean that it has the capacity to replace the lost one.
"""
from __future__ import annotations

from typing import Any, Collection, Optional

import pandas as pd

PAIR = ["destination", "product"]
SPARE = (0.1, 0.25, 0.5, 1.0)       # how much more the others deliver, in ``scenario``


def _checked(flows: pd.DataFrame) -> pd.DataFrame:
    missing = {"origin", *PAIR, "weight"} - set(flows.columns)
    if missing:
        raise ValueError(f"flow table without column(s): {', '.join(sorted(missing))}")
    weight = pd.to_numeric(flows["weight"], errors="coerce")
    if weight.isna().any() or (weight < 0).any():
        raise ValueError("every flow needs a weight that is a number and not negative")
    # Grouping would leave such a row out without a word, and the shares would be too high.
    for column in ("origin", *PAIR):
        empty = flows[column].isna() | flows[column].astype(str).str.strip().eq("")
        if (empty & (weight > 0)).any():
            raise ValueError(f"{int((empty & (weight > 0)).sum())} flow(s) without {column}; "
                             "name them, for example 'not stated'")
    return flows[weight > 0].assign(weight=weight)


def concentration(flows: pd.DataFrame) -> dict[str, Any]:
    """Herfindahl-Hirschman index over the origins, its inverse, and the largest share."""
    totals = _checked(flows).groupby("origin")["weight"].sum()
    total = totals.sum()
    if not total:
        return {"weight": 0.0, "origins": 0, "hhi": None, "effective_origins": None,
                "largest_origin": None, "largest_share": None}
    shares = totals / total
    hhi = float((shares ** 2).sum())
    return {"weight": float(total), "origins": int(len(shares)), "hhi": hhi,
            "effective_origins": 1 / hhi, "largest_origin": shares.idxmax(),
            "largest_share": float(shares.max())}


def pair_concentration(flows: pd.DataFrame) -> pd.DataFrame:
    """The concentration of every destination and product, largest flows first."""
    parts = _checked(flows).groupby([*PAIR, "origin"], as_index=False)["weight"].sum()
    parts["share"] = parts["weight"] / parts.groupby(PAIR)["weight"].transform("sum")
    parts["square"] = parts["share"] ** 2
    pairs = parts.groupby(PAIR, as_index=False).agg(
        weight=("weight", "sum"), origins=("origin", "size"), hhi=("square", "sum"))
    pairs["effective_origins"] = 1 / pairs["hhi"]
    largest = parts.sort_values("share", ascending=False, kind="stable").drop_duplicates(PAIR)
    pairs = pairs.merge(largest[[*PAIR, "origin", "share"]].rename(
        columns={"origin": "largest_origin", "share": "largest_share"}), on=PAIR)
    return pairs.sort_values(["weight", *PAIR], ascending=[False, True, True], ignore_index=True)


def summary(flows: pd.DataFrame) -> dict[str, Any]:
    """Concentration of all flows, and of what a typical tonne's destination depends on."""
    pairs = pair_concentration(flows)
    weight = pairs["weight"].sum()
    single = pairs[pairs["origins"] == 1]
    return {
        **concentration(flows), "pairs": len(pairs),
        "pair_hhi_weighted": float((pairs["hhi"] * pairs["weight"]).sum() / weight) if weight else None,
        "pairs_with_one_origin": len(single),
        "weight_share_with_one_origin": float(single["weight"].sum() / weight) if weight else None,
    }


def loss(flows: pd.DataFrame, failing: Collection[Any], column: str = "origin") -> dict[str, Any]:
    """What disappears when all flows with ``failing`` in ``column`` stop together."""
    flows = _checked(flows)
    return {"failing": sorted(set(failing), key=str),
            **_loss(flows, flows[column].isin(set(failing)))}


def scenario(flows: pd.DataFrame, failing: dict[str, Collection[Any]]) -> dict[str, Any]:
    """The loss when several things fail together, e.g. ``{"origin": [...], "group:port": [...]}``,
    and how much of it the others could replace if each delivered more than now."""
    flows = _checked(flows)
    failed = pd.Series(False, index=flows.index)
    for column, names in failing.items():
        if column not in flows.columns:
            raise ValueError(f"the table has no column for {column.removeprefix('group:')!r}")
        if unknown := set(names) - set(flows[column]):
            raise ValueError(f"not in the table: {', '.join(sorted(map(str, unknown)))}")
        failed |= flows[column].isin(set(names))
    return {
        "failing": {column: sorted(names, key=str) for column, names in failing.items()},
        **_loss(flows, failed),
        "replacement": [{"more": more, **_replaceable(flows, failed, more)} for more in SPARE],
        "pairs_hit": _pairs_hit(flows, failed)}


def _replaceable(flows: pd.DataFrame, failed: pd.Series, more: float) -> dict[str, Optional[float]]:
    """The share of the lost weight that is covered if every flow that is left can grow by
    ``more`` (0.25 = a quarter): from origins that already serve the same destination with the
    product, and from any origin of the product. An assumption, since no table states a
    spare capacity; contracts, price and time are ignored. Own measure."""
    lost, left = flows[failed], flows[~failed]
    if lost.empty:
        return {"by_present_origins": None, "by_any_origin": None}

    def covered(key: Any) -> float:
        gone, rest = (part.groupby(key)["weight"].sum() for part in (lost, left))
        spare = rest.reindex(gone.index).fillna(0.0) * more
        return float(gone.clip(upper=spare).sum() / gone.sum())

    return {"by_present_origins": covered(PAIR), "by_any_origin": covered("product")}


def _pairs_hit(flows: pd.DataFrame, failed: pd.Series, top: int = 20) -> list[dict[str, Any]]:
    """The destinations and products that lose most."""
    whole, gone = (part.groupby(PAIR)["weight"].sum() for part in (flows, flows[failed]))
    rows = [{**dict(zip(PAIR, pair)), "lost": float(weight), "lost_share": float(weight / whole[pair])}
            for pair, weight in gone.items()]
    return sorted(rows, key=lambda row: (-row["lost"], row["destination"], row["product"]))[:top]


def _loss(flows: pd.DataFrame, failed: pd.Series) -> dict[str, Any]:
    """Nothing is rerouted. ``product_elsewhere_share`` is the part of the lost weight whose
    product has any other origin left. It says nothing about amounts, so read it together
    with ``replaceable``: what is covered if every flow that is left grows by a quarter."""
    total = flows["weight"].sum()
    left = set(flows.loc[~failed, "product"])
    lost = flows[failed]
    before = set(flows[PAIR].itertuples(index=False, name=None))
    after = set(flows.loc[~failed, PAIR].itertuples(index=False, name=None))
    return {
        "lost_share": float(lost["weight"].sum() / total) if total else 0.0,
        "product_elsewhere_share": (
            float(lost.loc[lost["product"].isin(left), "weight"].sum() / lost["weight"].sum())
            if len(lost) else None),
        "replaceable": _replaceable(flows, failed, 0.25)["by_present_origins"],
        "pairs": len(before), "pairs_without_any_origin": len(before - after),
        "pair_coverage": len(after) / len(before) if before else None,
        "uncovered": sorted(before - after),
    }


def single_losses(
    flows: pd.DataFrame, keep: Collection[Any] = (), column: str = "origin",
) -> pd.DataFrame:
    """The loss for each origin, or each port or route in ``column``, alone.

    ``keep`` names origins that are not one place and so cannot fail as one.
    """
    flows = _checked(flows)
    rows = [{column: name, **{key: value for key, value in loss(flows, [name], column).items()
                              if key != "failing"}}
            for name in sorted(set(flows[column]) - {*keep, ""})]
    if not rows:
        return pd.DataFrame(columns=[column, "lost_share", "product_elsewhere_share", "replaceable", "pairs",
                                     "pairs_without_any_origin", "pair_coverage", "uncovered"])
    return pd.DataFrame(rows).sort_values(
        ["lost_share", column], ascending=[False, True], ignore_index=True)


def removal_curve(
    flows: pd.DataFrame, keep: Collection[Any] = (), limit: Optional[int] = None,
) -> pd.DataFrame:
    """Remaining flow and coverage as the largest origins fail one after the other."""
    order = list(single_losses(flows, keep)["origin"])[:limit]
    rows = [{"removed": 0, "origin": None, "remaining_share": 1.0, "pair_coverage": 1.0}]
    for count in range(1, len(order) + 1):
        after = loss(flows, order[:count])
        rows.append({"removed": count, "origin": order[count - 1],
                     "remaining_share": 1 - after["lost_share"],
                     "pair_coverage": after["pair_coverage"]})
    return pd.DataFrame(rows)
