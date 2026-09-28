"""End-to-end analysis: cohorts -> lexicon -> matching -> panels -> DiD -> report."""

from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd

from banshock import plots
from banshock.cohorts import balance_table, identify_treated, match, user_features
from banshock.config import StudyConfig
from banshock.decomposition import migration_accounting
from banshock.did import did, event_study
from banshock.lexicon import Lexicon, derive_lexicon
from banshock.panel import aggregate_from_comments, subreddit_week_panel, user_week_panel
from banshock.report import md_table
from banshock.robustness import placebo_dates, randomization_inference, suite

log = logging.getLogger(__name__)

OUTCOMES = {
    "hate_tokens": "Lexicon hits per user-week (level, outside banned subs)",
    "log_hate": "log(1 + lexicon hits)",
    "hate_per_1k": "Lexicon hits per 1,000 tokens (active weeks only)",
    "hate_share": "Share of comments with any lexicon hit (active weeks only)",
    "active": "Active that week (any comment outside banned subs)",
    "log_comments": "log(1 + comments outside banned subs)",
}
ROBUST_OUTCOMES = ["hate_tokens", "log_hate", "hate_per_1k", "active"]
# Log rates are the primary subreddit outcomes. The level row is kept as a diagnostic:
# with any proportional platform-wide shock, levels rise more where hate was already
# higher, which correlates with exposure and fakes contagion (the simulator shows this).
# Controlling for baseline rate x post does not reliably fix it, because the pre-period
# rate of a small subreddit is a noisy proxy for its baseline (attenuation bias).
SUB_SPECS = [
    ("log_hate_rate_other", "Bystander log hate rate"),
    ("log_hate_rate_all", "All-author log hate rate"),
    ("log_hate_rate_cohort", "Cohort log hate rate"),
    ("log_comments_other", "Bystander log(1 + comments)"),
    ("hate_per_1k_other", "Bystander hate per 1k tokens (LEVEL; diagnostic only)"),
]


def _pre(df: pd.DataFrame, cfg: StudyConfig) -> pd.Series:
    return df.created_utc < int(cfg.ban_date.timestamp())


def lexicon_candidates(banned: pd.DataFrame, comments: pd.DataFrame, treated: pd.DataFrame,
                       ever_banned: set[str], cfg: StudyConfig, max_docs: int = 200_000) -> pd.DataFrame:
    """Rank terms over-represented in banned subs, using only the lexicon-holdout authors."""
    lex_authors = set(treated.loc[treated.role == "lexicon", "author"])
    target = banned[_pre(banned, cfg) & banned.author.isin(lex_authors) & banned.subreddit.isin(cfg.banned)]
    bg = comments[_pre(comments, cfg) & ~comments.subreddit.isin(cfg.all_banned) & ~comments.author.isin(ever_banned)]
    rng = np.random.default_rng(cfg.seed)
    if len(target) > max_docs:
        target = target.iloc[rng.choice(len(target), max_docs, replace=False)]
    if len(bg) > max_docs:
        bg = bg.iloc[rng.choice(len(bg), max_docs, replace=False)]
    log.info("lexicon: %d target docs, %d background docs", len(target), len(bg))
    return derive_lexicon(target.body, bg.body, cfg.lexicon_top_k, cfg.lexicon_min_count, cfg.lexicon_prior_scale)


def run(
    banned_comments: pd.DataFrame,
    cohort_comments: pd.DataFrame,
    cfg: StudyConfig,
    out_dir: str | Path,
    lexicon: Lexicon | None = None,
    sub_agg: pd.DataFrame | None = None,
    n_perm: int = 200,
    truth: pd.DataFrame | None = None,
) -> dict:
    out = Path(out_dir)
    (out / "figures").mkdir(parents=True, exist_ok=True)
    notes: list[str] = []

    # 1. cohorts
    treated_df = identify_treated(banned_comments, cfg)
    ever_banned = set(banned_comments.author)
    analysis_treated = set(treated_df.loc[treated_df.role == "analysis", "author"])

    # 2. lexicon
    cands = lexicon_candidates(banned_comments, cohort_comments, treated_df, ever_banned, cfg)
    cands.to_csv(out / "lexicon_candidates.csv", index=False)
    if lexicon is None:
        lexicon = Lexicon(frozenset(cands.token))
        notes.append("**Uncurated lexicon.** The outcome uses every ranked candidate term. Review "
                     "`lexicon_candidates.csv`, set `keep` to false for non-hate terms, and re-run with `--lexicon`.")

    # 3. score and match
    scored = lexicon.score_frame(cohort_comments)
    pool = set(scored.author) - ever_banned
    feats = user_features(scored, cfg, pd.Index(sorted(analysis_treated | pool)))
    t_idx = feats.index[feats.index.isin(analysis_treated)]
    pairs = match(feats, t_idx, cfg)
    balance = balance_table(feats, t_idx, pairs)
    home = treated_df.set_index("author").home_banned_sub

    users_m = pd.concat([
        pd.DataFrame({"author": pairs.treated_author, "treated": 1, "pair_id": pairs.pair_id,
                      "pair_home": pairs.treated_author.map(home).to_numpy()}),
        pd.DataFrame({"author": pairs.control_author, "treated": 0, "pair_id": pairs.pair_id,
                      "pair_home": pairs.treated_author.map(home).to_numpy()}),
    ], ignore_index=True)
    users_u = pd.DataFrame({"author": feats.index, "treated": feats.index.isin(analysis_treated).astype(int)})
    users_u["pair_home"] = users_u.author.map(home)
    users_u["pair_id"] = np.arange(len(users_u))
    est = cfg.estimation_start
    matched = user_week_panel(scored, users_m, cfg).query("rel_week >= @est").reset_index(drop=True)
    unmatched = user_week_panel(scored, users_u, cfg).query("rel_week >= @est").reset_index(drop=True)

    # 4. main estimates and event studies
    main_rows, pretrends, es_tabs = [], [], {}
    for y, label in OUTCOMES.items():
        res = did(matched, y, cluster="pair_id")
        t = res.table().loc["did"]
        main_rows.append({"outcome": y, "description": label, "coef": t.coef, "se": t.se, "p": t.p,
                          "ci_low": t.ci_low, "ci_high": t.ci_high,
                          "control_pre_mean": matched.loc[(matched.treated == 0) & (matched.rel_week < 0), y].mean(),
                          "n_obs": res.nobs, "n_pairs": res.n_clusters})
        tab, pt, _ = event_study(matched, y, ref=cfg.reference_week, cluster="pair_id")
        es_tabs[y] = tab
        pretrends.append({"outcome": y, **pt})
        plots.event_study_plot(tab, f"Event study: {label}", "Treated − control", out / "figures" / f"es_{y}.png", pt.get("p"))
    main = pd.DataFrame(main_rows)
    pretrend = pd.DataFrame(pretrends)
    plots.raw_trends_plot(matched, "hate_tokens", "Weekly lexicon hits outside banned subreddits",
                          "Mean per user", out / "figures" / "raw_hate_tokens.png")
    plots.raw_trends_plot(matched, "active", "Share of users active outside banned subreddits",
                          "Share active", out / "figures" / "raw_active.png")

    # 5. robustness
    robust = suite(matched, unmatched, ROBUST_OUTCOMES)
    placebo = pd.concat([placebo_dates(matched, y) for y in ROBUST_OUTCOMES], ignore_index=True)
    ri = pd.DataFrame([randomization_inference(matched, y, n_perm=n_perm, seed=cfg.seed) for y in ("hate_tokens", "log_hate")])

    # 6. migration accounting
    accounting = migration_accounting(matched, did(matched, "hate_tokens", cluster="pair_id"))

    # 7. subreddit-level spillovers
    if sub_agg is None:
        sub_agg = aggregate_from_comments(scored, ever_banned, cfg)
        notes.append("Subreddit panel built from the extracted comments, not a full dump pass: exposure and "
                     "bystander rates are exact only if every comment in those subreddits was extracted "
                     "(true for the simulator; approximate for a sampled control pool).")
    sub_panel = subreddit_week_panel(sub_agg, cfg)
    sub_rows = []
    for y, label in SUB_SPECS:
        for weighted in (False, True):
            res = did(sub_panel, y, treat="exposure", weights="pre_volume" if weighted else None)
            t = res.table().loc["did"]
            sub_rows.append({"outcome": y, "description": label, "weighted": weighted, "coef_per_pp_exposure": t.coef,
                             "se": t.se, "p": t.p, "ci_low": t.ci_low, "ci_high": t.ci_high,
                             "n_subreddits": res.n_clusters})
    sub_main = pd.DataFrame(sub_rows)
    hl = sub_panel[sub_panel.exposure_tercile != "mid"]
    sub_es, sub_pt, _ = event_study(hl, "log_hate_rate_other", treat="high_exposure", ref=cfg.reference_week, cluster="unit")
    plots.event_study_plot(sub_es, "Bystander log hate rate, high- vs low-exposure subreddits", "High − low tercile",
                           out / "figures" / "es_subreddit_bystanders.png", sub_pt.get("p"))

    # 8. truth (simulation only)
    truth_tab = None
    if truth is not None:
        tt = truth.set_index("author").loc[pairs.treated_author]
        est = main.set_index("outcome")
        truth_tab = pd.DataFrame([
            {"quantity": "ATT, lexicon hits per user-week", "truth": tt.true_att_hate_tokens.mean(),
             "estimate": est.loc["hate_tokens", "coef"], "ci_low": est.loc["hate_tokens", "ci_low"],
             "ci_high": est.loc["hate_tokens", "ci_high"],
             "unmatched_estimate": robust.query("spec == 'unmatched' and outcome == 'hate_tokens'").coef.item()},
            {"quantity": "Displacement ratio (unscaled)",
             "truth": tt.true_att_hate_tokens.sum() / tt.true_inside_pre_hate_tokens.sum(),
             "estimate": accounting.displacement_ratio.iloc[0], "ci_low": accounting.displacement_ci_low.iloc[0],
             "ci_high": accounting.displacement_ci_high.iloc[0], "unmatched_estimate": np.nan},
        ])
        truth_tab["covered"] = (truth_tab.ci_low <= truth_tab.truth) & (truth_tab.truth <= truth_tab.ci_high)
        truth_tab.to_csv(out / "truth_comparison.csv", index=False)

    # 9. write everything
    summary = {
        "n_banned_sub_authors": int(len(treated_df)),
        "n_treated_analysis": int(len(analysis_treated)),
        "n_treated_eligible": int(len(t_idx)),
        "n_pool_eligible": int(len(feats) - len(t_idx)),
        "n_pairs": int(len(pairs)),
        "n_lexicon_terms": len(lexicon.terms),
        "n_subreddits": int(sub_panel.subreddit.nunique()),
    }
    for name, df in {"main": main, "pretrend": pretrend, "robustness": robust, "placebo": placebo, "ri": ri,
                     "accounting": accounting, "subreddit": sub_main, "balance": balance.reset_index(names="feature"),
                     "pairs": pairs}.items():
        df.to_csv(out / f"{name}.csv", index=False)
    pd.concat([t.assign(outcome=y) for y, t in es_tabs.items()]).to_csv(out / "event_study.csv", index=False)
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    write_report(out, cfg, summary, notes, balance, main, pretrend, robust, placebo, ri, accounting, sub_main,
                 sub_pt, truth_tab)
    return {"summary": summary, "main": main, "pretrend": pretrend, "robustness": robust, "placebo": placebo,
            "ri": ri, "accounting": accounting, "subreddit": sub_main, "balance": balance, "truth": truth_tab,
            "matched_panel": matched, "sub_panel": sub_panel, "event_study": es_tabs}


def write_report(out, cfg, summary, notes, balance, main, pretrend, robust, placebo, ri, accounting, sub_main,
                 sub_pt, truth_tab) -> None:
    cols = ["outcome", "coef", "se", "p", "ci_low", "ci_high"]
    parts = [
        "# Reddit June 2020 ban wave: DiD results\n",
        f"Ban date {cfg.ban_date.date()}, window {cfg.pre_weeks} weeks before to {cfg.post_weeks} weeks after; "
        f"matching on weeks {-cfg.pre_weeks}..{cfg.estimation_start - 1}, estimation from week {cfg.estimation_start}. "
        f"Banned set: {', '.join(sorted(cfg.banned))}.\n",
        *[f"> {n}\n" for n in notes],
        "## Sample\n", md_table(pd.DataFrame([summary])), "\n",
        "## Covariate balance (standardised mean differences)\n",
        "|SMD| < 0.1 after matching is the usual target.\n",
        md_table(balance[["treated_mean", "control_mean_matched", "smd_before", "smd_after"]], index=True), "\n",
        "## Main user-level estimates\n",
        "Matched pairs, user and week fixed effects, SEs clustered by pair. Coefficient = change for "
        "banned-community users relative to matched controls, after vs before the ban, outside banned subreddits.\n",
        md_table(main[["outcome", "description", "coef", "se", "p", "ci_low", "ci_high", "control_pre_mean"]]), "\n",
        "![](figures/raw_hate_tokens.png)\n", "![](figures/es_hate_tokens.png)\n", "![](figures/es_hate_per_1k.png)\n",
        "![](figures/raw_active.png)\n", "![](figures/es_active.png)\n",
        "## Parallel trends\n",
        "Joint Wald test that every pre-ban event-study coefficient is zero. A small p-value is evidence "
        "against parallel pre-trends; a large one is not proof of them (low power), so also inspect the plots, "
        "the placebo dates and the `treated_trend` specification.\n",
        md_table(pretrend), "\n",
        "### Placebo ban dates (pre-period only; should be ~0)\n",
        md_table(placebo[["spec", *cols]]), "\n",
        "## Robustness\n", md_table(robust[["spec", *cols, "n_treated"]]), "\n",
        "### Randomisation inference (labels flipped within pairs)\n", md_table(ri), "\n",
        "## Migration accounting\n",
        "Share of the cohort's pre-ban in-community hate that reappeared elsewhere on Reddit "
        "(see `banshock.decomposition`).\n",
        md_table(accounting), "\n",
        "## Subreddit-level spillovers\n",
        "Continuous DiD on pre-ban cohort exposure (percentage points of a subreddit's pre-ban comments "
        "written by banned-community users). A positive bystander coefficient would indicate contagion "
        "into receiving communities. Levels are vulnerable to any proportional platform-wide shock, which "
        "moves already-hateful subreddits more in absolute terms; the log rows are robust to that, so "
        "treat the level row as a diagnostic, not a result.\n",
        md_table(sub_main[["description", "weighted", "coef_per_pp_exposure", "se", "p", "ci_low", "ci_high", "n_subreddits"]]),
        f"\nHigh- vs low-exposure tercile event study, bystander log hate rate: pre-trend p = {sub_pt.get('p', float('nan')):.3f}\n",
        "![](figures/es_subreddit_bystanders.png)\n",
    ]
    if truth_tab is not None:
        parts += ["## Simulation check: estimate vs known truth\n", md_table(truth_tab), "\n"]
    (out / "report.md").write_text("\n".join(parts))
