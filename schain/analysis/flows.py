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


def _checked(flows: pd.DataFrame) -> pd.DataFrame:
    missing = {"origin", *PAIR, "weight"} - set(flows.columns)
    if missing:
        raise ValueError(f"flow table without column(s): {', '.join(sorted(missing))}")
    weight = pd.to_numeric(flows["weight"], errors="coerce")
    if weight.isna().any() or (weight < 0).any():
        raise ValueError("every flow needs a weight that is a number and not negative")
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
    rows = [
        {**dict(zip(PAIR, pair)), **concentration(group)}
        for pair, group in _checked(flows).groupby(PAIR)
    ]
    columns = [*PAIR, "weight", "origins", "hhi", "effective_origins", "largest_origin", "largest_share"]
    return pd.DataFrame(rows, columns=columns).sort_values(
        ["weight", *PAIR], ascending=[False, True, True], ignore_index=True)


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
    """What disappears when all flows with ``failing`` in ``column`` stop together.

    Nothing is rerouted. ``product_elsewhere_share`` is the part of the lost weight whose
    product also comes from an origin with a flow left: the most that could be replaced
    if those origins had the capacity, which the table does not say.
    """
    flows = _checked(flows)
    total, failed = flows["weight"].sum(), flows[column].isin(set(failing))
    left = set(flows.loc[~failed, "product"])
    lost = flows[failed]
    before = set(flows[PAIR].itertuples(index=False, name=None))
    after = set(flows.loc[~failed, PAIR].itertuples(index=False, name=None))
    return {
        "failing": sorted(set(failing), key=str),
        "lost_share": float(lost["weight"].sum() / total) if total else 0.0,
        "product_elsewhere_share": (
            float(lost.loc[lost["product"].isin(left), "weight"].sum() / lost["weight"].sum())
            if len(lost) else None),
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
        return pd.DataFrame(columns=[column, "lost_share", "product_elsewhere_share", "pairs",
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
