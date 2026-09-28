"""End-to-end check on simulated data with a known effect."""

import dataclasses

import pytest

from banshock.lexicon import Lexicon
from banshock.pipeline import run
from banshock.simulate import SimParams, simulate


def _run(cfg, tmp_path, **params):
    sim = simulate(cfg, SimParams(n_treated=500, n_pool=3000, **params))
    c = sim.comments
    banned = c[c.subreddit.isin(cfg.all_banned)]
    return run(banned, c, cfg, tmp_path, lexicon=Lexicon(frozenset(sim.hate_terms)), n_perm=20, truth=sim.users)


@pytest.fixture(scope="module")
def default_run(small_cfg, tmp_path_factory):
    return _run(small_cfg, tmp_path_factory.mktemp("default"))


def test_truth_inside_confidence_intervals(default_run):
    assert default_run["truth"].covered.all(), default_run["truth"]


def test_matching_improves_balance(default_run):
    b = default_run["balance"]
    assert (b.smd_after.abs() <= b.smd_before.abs() + 0.05).all()
    assert b.loc["pre_hate_per_1k", "smd_after"] < 0.2


def test_no_pretrends_or_placebo_effects(default_run):
    assert (default_run["pretrend"].p > 0.001).all()
    assert (default_run["placebo"].p > 0.001).all()


def test_bystander_log_rate_is_near_null_while_level_is_biased(default_run):
    # The simulator has no contagion. With only 100 subreddits and exposure concentrated
    # in 20 of them, cluster-robust SEs run ~10% small (Monte Carlo coverage ~90%), so
    # test for the absence of a *large* effect rather than CI coverage on one draw. The
    # level spec is biased by the proportional common shock and should look like contagion.
    sub = default_run["subreddit"].set_index(["outcome", "weighted"])
    log_row = sub.loc[("log_hate_rate_other", False)]
    lvl_row = sub.loc[("hate_per_1k_other", False)]
    assert abs(log_row.coef_per_pp_exposure / log_row.se) < 3
    assert lvl_row.coef_per_pp_exposure / lvl_row.se > 2


def test_exit_shows_up_on_extensive_margin(default_run):
    main = default_run["main"].set_index("outcome")
    assert main.loc["active", "ci_high"] < 0


def test_displacement_sign_flips_under_strong_migration(small_cfg, tmp_path):
    res = _run(small_cfg, tmp_path, deterrence=0.0, migration=0.9, relocated_hate_mult=3.0, quit_base=0.0,
               quit_slope=0.0, seed=11)
    truth = res["truth"]
    assert truth.covered.all(), truth
    assert truth.loc[truth.quantity.str.startswith("Displacement"), "truth"].item() > 0
    assert res["accounting"].displacement_ci_low.iloc[0] > 0
