"""Build user-week and subreddit-week panels from scored comments."""

from __future__ import annotations

import numpy as np
import pandas as pd

from banshock.config import StudyConfig, rel_week

COUNT_COLS = ["n_comments", "n_tokens", "n_hate_tokens", "n_hate_comments"]


def _weeks(cfg: StudyConfig) -> np.ndarray:
    return np.arange(-cfg.pre_weeks, cfg.post_weeks)


def add_user_outcomes(p: pd.DataFrame) -> pd.DataFrame:
    """Outcomes, all measured *outside* banned subreddits.

    - ``active``: any comment that week (extensive margin; captures exit)
    - ``log_comments``: log(1 + comments)
    - ``hate_tokens``: level of lexicon hits (unconditional volume; used for migration accounting)
    - ``log_hate``: log(1 + lexicon hits), unconditional
    - ``hate_per_1k``: lexicon hits per 1,000 tokens, defined only in active weeks
    - ``hate_share``: share of comments with any lexicon hit, defined only in active weeks

    The two rate outcomes condition on staying active, so if the ban changes who stays
    they compare different people; read them together with ``active``.
    """
    p = p.copy()
    p["active"] = (p.n_comments > 0).astype(float)
    p["log_comments"] = np.log1p(p.n_comments)
    p["hate_tokens"] = p.n_hate_tokens.astype(float)
    p["log_hate"] = np.log1p(p.n_hate_tokens)
    with np.errstate(invalid="ignore", divide="ignore"):
        p["hate_per_1k"] = np.where(p.n_tokens > 0, 1000 * p.n_hate_tokens / p.n_tokens, np.nan)
        p["hate_share"] = np.where(p.n_comments > 0, p.n_hate_comments / p.n_comments, np.nan)
    return p


def user_week_panel(scored: pd.DataFrame, users: pd.DataFrame, cfg: StudyConfig) -> pd.DataFrame:
    """Balanced author x week panel with outside and inside-banned-sub totals.

    ``users`` needs an ``author`` column; any other columns (``treated``,
    ``pair_id``, ``home_banned_sub`` ...) are carried onto every row.
    """
    s = scored[scored.author.isin(users.author)]
    s = s.assign(
        rel_week=rel_week(s.created_utc, cfg.ban_date),
        inside=s.subreddit.isin(cfg.all_banned),
        n_comments=1,
        n_hate_comments=s.is_hate,
    )
    s = s[s.rel_week.between(-cfg.pre_weeks, cfg.post_weeks - 1)]
    agg = s.groupby(["author", "rel_week", "inside"])[COUNT_COLS].sum().unstack("inside", fill_value=0)
    agg.columns = [c if not inside else f"{c}_banned" for c, inside in agg.columns]
    for c in COUNT_COLS:
        for name in (c, f"{c}_banned"):
            if name not in agg:
                agg[name] = 0

    idx = pd.MultiIndex.from_product([users.author.unique(), _weeks(cfg)], names=["author", "rel_week"])
    p = agg.reindex(idx, fill_value=0).reset_index()
    p = p.merge(users, on="author", how="left")
    p["unit"] = pd.factorize(p.author)[0]
    return add_user_outcomes(p)


def aggregate_from_comments(scored: pd.DataFrame, cohort_authors: set[str], cfg: StudyConfig) -> pd.DataFrame:
    """Subreddit x week x author-group totals from an in-memory scored comment frame.

    Same schema as :func:`banshock.ingest.pushshift_dumps.aggregate_subreddit_weeks`.
    Only exact when ``scored`` holds *every* comment in the relevant subreddits (as with
    the dump pass or the simulator); with a sampled pool it is an approximation.
    """
    s = scored[~scored.subreddit.isin(cfg.all_banned)]
    s = s.assign(
        rel_week=rel_week(s.created_utc, cfg.ban_date),
        group=np.where(s.author.isin(cohort_authors), "cohort", "other"),
        n_comments=1,
        n_hate_comments=s.is_hate,
    )
    s = s[s.rel_week.between(-cfg.pre_weeks, cfg.post_weeks - 1)]
    return s.groupby(["subreddit", "rel_week", "group"], as_index=False)[COUNT_COLS].sum()


def subreddit_week_panel(agg: pd.DataFrame, cfg: StudyConfig, min_pre_comments: int = 200) -> pd.DataFrame:
    """Subreddit x week panel with pre-ban cohort exposure.

    ``exposure`` = share of a subreddit's pre-ban comments written by the treated
    cohort, in percentage points. Hate rates are reported for the cohort, for everyone
    else (``other``: the bystander/contagion channel), and for all authors.
    """
    wide = agg.pivot_table(index=["subreddit", "rel_week"], columns="group", values=COUNT_COLS, aggfunc="sum", fill_value=0)
    wide.columns = [f"{c}_{g}" for c, g in wide.columns]
    for c in COUNT_COLS:
        for g in ("cohort", "other"):
            if f"{c}_{g}" not in wide:
                wide[f"{c}_{g}"] = 0
        wide[f"{c}_all"] = wide[f"{c}_cohort"] + wide[f"{c}_other"]
    wide = wide.reset_index()

    pre = wide[wide.rel_week < 0].groupby("subreddit")[["n_comments_cohort", "n_comments_all"]].sum()
    pre = pre[pre.n_comments_all >= min_pre_comments]
    exposure = 100 * pre.n_comments_cohort / pre.n_comments_all

    idx = pd.MultiIndex.from_product([pre.index, _weeks(cfg)], names=["subreddit", "rel_week"])
    p = wide.set_index(["subreddit", "rel_week"]).reindex(idx, fill_value=0).reset_index()
    p["exposure"] = p.subreddit.map(exposure)
    p["pre_volume"] = p.subreddit.map(pre.n_comments_all)
    tercile = pd.qcut(exposure.rank(method="first"), 3, labels=["low", "mid", "high"])
    p["exposure_tercile"] = p.subreddit.map(tercile)
    p["high_exposure"] = (p.exposure_tercile == "high").astype(float)
    for g in ("cohort", "other", "all"):
        with np.errstate(invalid="ignore", divide="ignore"):
            p[f"hate_per_1k_{g}"] = np.where(p[f"n_tokens_{g}"] > 0, 1000 * p[f"n_hate_tokens_{g}"] / p[f"n_tokens_{g}"], np.nan)
            # Log rate with a half-count continuity correction: a proportional platform-wide
            # shock is additive in logs, so parallel trends in logs survive it.
            p[f"log_hate_rate_{g}"] = np.where(
                p[f"n_tokens_{g}"] > 0, np.log(1000 * (p[f"n_hate_tokens_{g}"] + 0.5) / p[f"n_tokens_{g}"]), np.nan)
        p[f"log_comments_{g}"] = np.log1p(p[f"n_comments_{g}"])
    p["unit"] = pd.factorize(p.subreddit)[0]
    return p
