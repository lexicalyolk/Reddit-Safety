"""Robustness checks for the user-level design."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd

from banshock.did import _drop_singletons, demean, did


def _row(spec: str, y: str, res, panel: pd.DataFrame) -> dict:
    t = res.table().loc["did"]
    return {"spec": spec, "outcome": y, "coef": t.coef, "se": t.se, "p": t.p, "ci_low": t.ci_low,
            "ci_high": t.ci_high, "n_obs": res.nobs, "n_clusters": res.n_clusters,
            "n_treated": int(panel.loc[panel.treated == 1, "unit"].nunique())}


def placebo_dates(panel: pd.DataFrame, y: str, fake_starts: Sequence[int] = (-12, -10, -8, -6, -4),
                  cluster: str = "pair_id") -> pd.DataFrame:
    """Pretend the ban happened earlier, using pre-ban data only. Effects should be ~0."""
    pre = panel[panel.rel_week < 0]
    first = pre.rel_week.min()
    # need at least two pre-ban weeks on each side of the fake date
    usable = [f for f in fake_starts if f - first >= 2 and f <= -2]
    return pd.DataFrame([
        _row(f"placebo_week_{f}", y, did(pre, y, post_start=f, cluster=cluster), pre) for f in usable
    ])


def randomization_inference(panel: pd.DataFrame, y: str, n_perm: int = 500, pair_col: str = "pair_id",
                            seed: int = 0) -> dict:
    """Design-based p-value: flip treated/control labels within matched pairs.

    Under the sharp null of no effect for anyone, every within-pair relabelling is
    equally likely, so the share of permuted |b| at least as large as the observed |b|
    is an exact p-value that does not rely on the cluster-robust approximation.
    """
    d = panel[["unit", "rel_week", "treated", pair_col, y]].dropna()
    d = _drop_singletons(d, "unit")
    codes = [pd.factorize(d.unit)[0], pd.factorize(d.rel_week)[0]]
    yt = demean(d[y].to_numpy(float), codes)[:, 0]
    post = (d.rel_week.to_numpy() >= 0).astype(float)
    pair = pd.factorize(d[pair_col])[0]
    base = d.treated.to_numpy(float)

    def beta(treat: np.ndarray) -> float:
        x = demean(treat * post, codes)[:, 0]
        return float(x @ yt / (x @ x))

    obs = beta(base)
    rng = np.random.default_rng(seed)
    draws = np.empty(n_perm)
    for i in range(n_perm):
        flip = rng.random(pair.max() + 1) < 0.5
        draws[i] = beta(np.where(flip[pair], 1 - base, base))
    p = (1 + np.sum(np.abs(draws) >= abs(obs))) / (n_perm + 1)
    return {"outcome": y, "coef": obs, "p_ri": float(p), "n_perm": n_perm, "perm_sd": float(draws.std())}


def active_both_periods(panel: pd.DataFrame) -> pd.DataFrame:
    act = panel[panel.n_comments > 0].groupby("unit").rel_week.agg(["min", "max"])
    keep = act.index[(act["min"] < 0) & (act["max"] >= 0)]
    return panel[panel.unit.isin(keep)]


def suite(matched: pd.DataFrame, unmatched: pd.DataFrame | None, outcomes: Sequence[str]) -> pd.DataFrame:
    """Alternative specifications. Each row is one (spec, outcome) DiD estimate.

    - ``main``: matched pairs, clustered by pair
    - ``cluster_user``: same, clustered by user
    - ``unmatched``: every eligible control, no matching (shows what matching buys)
    - ``donut``: drop weeks -2..1 (announcement / anticipation / immediate chaos)
    - ``treated_trend``: adds a treated-specific linear trend
    - ``short_window``: 8 weeks either side
    - ``active_both``: users active both before and after (survivors; intensive margin)
    - ``drop_<sub>`` / ``only_<sub>``: drop / keep pairs whose treated user's main banned community was <sub>
    """
    rows = []
    for y in outcomes:
        rows.append(_row("main", y, did(matched, y, cluster="pair_id"), matched))
        rows.append(_row("cluster_user", y, did(matched, y, cluster="unit"), matched))
        if unmatched is not None:
            rows.append(_row("unmatched", y, did(unmatched, y, cluster="unit"), unmatched))
        donut = matched[~matched.rel_week.between(-2, 1)]
        rows.append(_row("donut", y, did(donut, y, cluster="pair_id"), donut))
        tr = matched.assign(treated_trend=matched.treated * matched.rel_week)
        rows.append(_row("treated_trend", y, did(tr, y, cluster="pair_id", extra=["treated_trend"]), tr))
        short = matched[matched.rel_week.between(-8, 7)]
        rows.append(_row("short_window", y, did(short, y, cluster="pair_id"), short))
        surv = active_both_periods(matched)
        rows.append(_row("active_both", y, did(surv, y, cluster="unit"), surv))
        homes = matched.pair_home.dropna().unique()
        if len(homes) > 1:
            for h in sorted(homes):
                sub = matched[matched.pair_home != h]
                rows.append(_row(f"drop_{h}", y, did(sub, y, cluster="pair_id"), sub))
                only = matched[matched.pair_home == h]
                if only.pair_id.nunique() >= 20:
                    rows.append(_row(f"only_{h}", y, did(only, y, cluster="pair_id"), only))
    return pd.DataFrame(rows)
