"""Treated cohort, control pool, and nearest-neighbour matching.

Treated users are those who commented in a banned subreddit during the pre-period.
Following Chandrasekharan et al. (2017), each is matched to a user who never
commented in any banned subreddit but looked similar beforehand: similar activity,
similar hate-lexicon use *outside* banned subreddits, and a similar mix of
subreddits. Matching on the pre-period level of the outcome matters because a
multiplicative common shock (anything that raises hate speech platform-wide by x%)
moves heavy users more in levels; matched groups then share trends. Matching on the
pre-period *trajectory* is deliberately avoided so the pre-trend test stays
informative, and by default features come from an early matching window that does
not overlap the estimation window (``match_weeks``), which removes the
regression-to-the-mean bias of matching on noisy outcomes (Daw & Hatfield 2018).

Matching is 1:1, without replacement, greedy on Mahalanobis distance with a caliper.
Pairs are kept, so inference can cluster on pairs (Abadie & Spiess 2022) and
randomisation inference can flip labels within pairs.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.sparse.linalg import svds
from scipy.spatial import cKDTree

from banshock.config import StudyConfig
from banshock.ingest import author_uniform

CORE_FEATURES = ["log_pre_comments", "pre_active_weeks", "asinh_hate_per_1k", "pre_hate_share"]


def _pre(df: pd.DataFrame, cfg: StudyConfig) -> pd.DataFrame:
    return df[df.created_utc < int(cfg.ban_date.timestamp())]


def identify_treated(banned_comments: pd.DataFrame, cfg: StudyConfig) -> pd.DataFrame:
    """Authors with enough pre-period comments in the (active) banned set.

    ``role`` is ``lexicon`` for the hash-selected holdout used only to derive the
    lexicon (so the outcome measure is not fitted to the analysed users' own words),
    and ``analysis`` otherwise.
    """
    pre = _pre(banned_comments, cfg)
    pre = pre[pre.subreddit.isin(cfg.banned)]
    g = pre.groupby("author").subreddit
    out = pd.DataFrame({"n_banned_pre": g.size(), "home_banned_sub": g.agg(lambda s: s.value_counts().index[0])})
    out = out[out.n_banned_pre >= cfg.min_pre_comments_banned].reset_index()
    u = out.author.map(lambda a: author_uniform(a, cfg.seed + 1))
    out["role"] = np.where(u < cfg.lexicon_holdout_frac, "lexicon", "analysis")
    return out


def user_features(scored: pd.DataFrame, cfg: StudyConfig, authors: pd.Index, n_components: int | None = None) -> pd.DataFrame:
    """Matching-window behaviour outside banned subreddits, plus an SVD subreddit profile."""
    pre = scored[scored.created_utc < int(cfg.matching_end.timestamp())]
    pre = pre[~pre.subreddit.isin(cfg.all_banned) & pre.author.isin(authors)]
    week = (pre.created_utc - int(cfg.ban_date.timestamp())) // (7 * 86400)
    g = pre.assign(week=week).groupby("author")
    f = pd.DataFrame({
        "pre_comments": g.size(),
        "pre_active_weeks": g.week.nunique(),
        "pre_tokens": g.n_tokens.sum(),
        "pre_hate_tokens": g.n_hate_tokens.sum(),
        "pre_hate_comments": g.is_hate.sum(),
    })
    f = f[f.pre_comments >= cfg.min_pre_comments_outside]
    f["log_pre_comments"] = np.log1p(f.pre_comments)
    f["pre_hate_per_1k"] = 1000 * f.pre_hate_tokens / f.pre_tokens.clip(lower=1)
    f["asinh_hate_per_1k"] = np.arcsinh(f.pre_hate_per_1k)
    f["pre_hate_share"] = f.pre_hate_comments / f.pre_comments

    k = cfg.svd_components if n_components is None else n_components
    pre = pre[pre.author.isin(f.index)]
    counts = pre.groupby(["author", "subreddit"]).size()
    rows = pd.Categorical(counts.index.get_level_values(0), categories=f.index)
    cols = pd.factorize(counts.index.get_level_values(1))[0]
    M = sparse.csr_matrix((counts.to_numpy(float), (rows.codes, cols)), shape=(len(f), cols.max() + 1))
    M = sparse.diags(1.0 / np.asarray(M.sum(axis=1)).ravel()) @ M  # activity shares
    k = min(k, min(M.shape) - 1)
    if k > 0:
        U, S, _ = svds(M, k=k)
        for j in range(k):
            f[f"svd_{j}"] = U[:, j] * S[j]
    return f


def match(features: pd.DataFrame, treated: pd.Index, cfg: StudyConfig, feature_cols: list[str] | None = None) -> pd.DataFrame:
    """Greedy 1:1 Mahalanobis matching without replacement, with a caliper."""
    cols = feature_cols or [c for c in features.columns if c in CORE_FEATURES or c.startswith("svd_")]
    X = features[cols].to_numpy(float)
    is_t = features.index.isin(treated)
    cov = np.cov(X, rowvar=False) + 1e-9 * np.eye(len(cols))
    L = np.linalg.cholesky(np.linalg.inv(cov))
    Z = X @ L  # Euclidean distance in Z == Mahalanobis distance in X
    Zt, Zc = Z[is_t], Z[~is_t]
    t_ids, c_ids = features.index[is_t], features.index[~is_t]
    if len(Zc) == 0 or len(Zt) == 0:
        raise ValueError("need both treated and candidate control users to match")

    k = min(cfg.match_neighbors, len(Zc))
    dist, idx = cKDTree(Zc).query(Zt, k=k)
    dist, idx = dist.reshape(len(Zt), k), idx.reshape(len(Zt), k)
    caliper = np.quantile(dist[:, 0], cfg.caliper_quantile)

    order = np.argsort(dist, axis=None, kind="stable")
    t_used = np.zeros(len(Zt), bool)
    c_used = np.zeros(len(Zc), bool)
    pairs = []
    for flat in order:
        i, j = divmod(flat, k)
        d = dist[i, j]
        if d > caliper:
            break
        c = idx[i, j]
        if t_used[i] or c_used[c]:
            continue
        t_used[i] = c_used[c] = True
        pairs.append((t_ids[i], c_ids[c], d))
    out = pd.DataFrame(pairs, columns=["treated_author", "control_author", "distance"])
    out["pair_id"] = np.arange(len(out))
    return out


def smd(a: pd.Series, b: pd.Series) -> float:
    s = np.sqrt((a.var() + b.var()) / 2)
    return float((a.mean() - b.mean()) / s) if s > 0 else 0.0


def balance_table(features: pd.DataFrame, treated: pd.Index, pairs: pd.DataFrame) -> pd.DataFrame:
    """Standardised mean differences before and after matching."""
    cols = ["pre_comments", "pre_active_weeks", "pre_hate_per_1k", "pre_hate_share"] + [
        c for c in features.columns if c.startswith("svd_")
    ]
    t_all = features[features.index.isin(treated)]
    c_all = features[~features.index.isin(treated)]
    t_m = features.loc[pairs.treated_author]
    c_m = features.loc[pairs.control_author]
    return pd.DataFrame({
        "treated_mean": t_m[cols].mean(),
        "control_mean_matched": c_m[cols].mean(),
        "control_mean_pool": c_all[cols].mean(),
        "smd_before": [smd(t_all[c], c_all[c]) for c in cols],
        "smd_after": [smd(t_m[c], c_m[c]) for c in cols],
    })
