import numpy as np
import pandas as pd
import pytest
import statsmodels.formula.api as smf

from banshock.did import did, event_study, fe_ols


def make_panel(n_units=200, n_weeks=12, effect=2.0, seed=0, drop_frac=0.0):
    rng = np.random.default_rng(seed)
    units = np.repeat(np.arange(n_units), n_weeks)
    weeks = np.tile(np.arange(n_weeks) - n_weeks // 2, n_units)
    treated = (units < n_units // 2).astype(int)
    a = rng.normal(0, 2, n_units)[units] + 3 * treated  # level differences are fine
    l = rng.normal(0, 1, n_weeks)[weeks + n_weeks // 2]
    y = a + l + effect * treated * (weeks >= 0) + rng.normal(0, 1, len(units))
    df = pd.DataFrame({"unit": units, "rel_week": weeks, "treated": treated, "y": y,
                       "w": rng.uniform(0.5, 2, n_units)[units]})
    if drop_frac:
        df = df.sample(frac=1 - drop_frac, random_state=seed)
    return df


@pytest.mark.parametrize("drop_frac", [0.0, 0.3])
@pytest.mark.parametrize("weighted", [False, True])
def test_matches_dummy_variable_ols(drop_frac, weighted):
    df = make_panel(n_units=60, drop_frac=drop_frac)
    df = df[df.groupby("unit").unit.transform("size") > 1]
    df["did"] = df.treated * (df.rel_week >= 0)
    res = fe_ols(df, "y", ["did"], weights="w" if weighted else None)
    fit = smf.wls("y ~ did + C(unit) + C(rel_week)", df, weights=df.w if weighted else 1.0).fit(
        cov_type="cluster", cov_kwds={"groups": df.unit})
    assert res.params["did"] == pytest.approx(fit.params["did"], rel=1e-8)
    # statsmodels counts the dummies in K; rescale its small-sample factor to ours.
    n, k_full = len(df), len(fit.params)
    assert res.se["did"] == pytest.approx(fit.bse["did"] * np.sqrt((n - k_full) / (n - 1)), rel=1e-6)


def test_recovers_effect_and_flat_pretrends():
    df = make_panel(n_units=2000, effect=1.5, seed=3)
    res = did(df, "y")
    lo, hi = res.conf_int().loc["did"]
    assert lo < 1.5 < hi
    tab, pretrend, _ = event_study(df, "y")
    assert tab.loc[tab.rel_week == -1, "coef"].item() == 0.0
    assert pretrend["p"] > 0.01
    post = tab[tab.rel_week >= 0]
    assert post.coef.mean() == pytest.approx(1.5, abs=0.15)


def test_pretrend_test_detects_violation():
    df = make_panel(n_units=2000, effect=0.0, seed=4)
    df["y"] += 0.3 * df.treated * df.rel_week  # diverging trend
    _, pretrend, _ = event_study(df, "y")
    assert pretrend["p"] < 1e-6
