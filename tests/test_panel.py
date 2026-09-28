import pandas as pd

from banshock.lexicon import Lexicon
from banshock.panel import aggregate_from_comments, subreddit_week_panel, user_week_panel

WEEK = 7 * 86400


def _comments(cfg, rows):
    ban = int(cfg.ban_date.timestamp())
    return pd.DataFrame(
        [{"id": str(i), "author": a, "subreddit": s, "created_utc": ban + w * WEEK + 60, "body": b}
         for i, (a, s, w, b) in enumerate(rows)]
    )


def test_user_week_panel_splits_inside_outside_and_balances(small_cfg):
    rows = [
        ("t", "gendercritical", -2, "hx hx x"),   # inside banned sub
        ("t", "news", -2, "hx y z w"),            # outside
        ("t", "news", 3, "a b"),
        ("c", "news", -1, "hx"),
    ]
    scored = Lexicon(frozenset({"hx"})).score_frame(_comments(small_cfg, rows))
    users = pd.DataFrame({"author": ["t", "c"], "treated": [1, 0], "pair_id": [0, 0]})
    p = user_week_panel(scored, users, small_cfg)
    assert len(p) == 2 * (small_cfg.pre_weeks + small_cfg.post_weeks)
    r = p.set_index(["author", "rel_week"])
    assert r.loc[("t", -2), "n_comments"] == 1
    assert r.loc[("t", -2), "n_hate_tokens"] == 1
    assert r.loc[("t", -2), "n_hate_tokens_banned"] == 2
    assert r.loc[("t", -2), "hate_per_1k"] == 250
    assert r.loc[("t", 0), "active"] == 0 and pd.isna(r.loc[("t", 0), "hate_per_1k"])
    assert r.loc[("t", 0), "hate_tokens"] == 0  # level outcome is defined when inactive


def test_subreddit_exposure(small_cfg):
    rows = [("t", "news", -1, "x")] * 30 + [("o", "news", -1, "x")] * 70 + [("o", "pics", -1, "x")] * 100
    scored = Lexicon(frozenset({"hx"})).score_frame(_comments(small_cfg, rows))
    agg = aggregate_from_comments(scored, {"t"}, small_cfg)
    p = subreddit_week_panel(agg, small_cfg, min_pre_comments=50)
    exp = p.groupby("subreddit").exposure.first()
    assert exp["news"] == 30 and exp["pics"] == 0
