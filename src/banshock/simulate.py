"""Synthetic Reddit comments with a known ban effect, for validating the pipeline.

Nothing here is real data. The simulator produces comments in the same schema as the
dump and API readers, so the whole pipeline (lexicon -> matching -> panel -> DiD)
runs on it unchanged, and the estimates can be compared to the true effect, which is
computed in closed form from the data-generating process.

The DGP is built to contain the traps a real analysis faces:

* **Contemporaneous shock.** Hate speech rises platform-wide by ``common_shock`` from
  the ban week on (June 2020 was not a quiet month). A before/after comparison of the
  treated alone would attribute it to the ban.
* **Heterogeneous baselines.** Treated users are more hateful than the average
  control, and the common shock is multiplicative, so trends in levels differ unless
  controls are matched on pre-ban hate use.
* **Exit.** Some treated users leave Reddit after the ban (more so the heavier users
  of banned subs), so outcomes that condition on being active are selected.
* **Migration and deterrence.** Stayers relocate a share ``migration`` of their
  banned-sub activity to neighbouring subreddits, carrying elevated hate
  (``relocated_hate_mult``), while their existing outside activity becomes less
  hateful by ``deterrence``.
* **No contagion.** Bystanders' behaviour is unaffected, so the subreddit-level
  estimate for non-cohort authors should be null.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from banshock.config import StudyConfig

MEAN_TOKENS = 25  # 1 + Poisson(24)


@dataclass(frozen=True)
class SimParams:
    n_treated: int = 800
    n_pool: int = 5000
    n_subs: int = 100
    n_neighbor_subs: int = 20
    neighbor_pool_frac: float = 0.35
    mean_activity: float = 3.0
    common_shock: float = 0.25
    activity_bump: float = 0.10
    deterrence: float = 0.30
    migration: float = 0.35
    relocated_hate_mult: float = 1.5
    inside_hate_mult: float = 3.0
    quit_base: float = 0.10
    quit_slope: float = 0.30
    n_hate_terms: int = 15
    n_topic_terms: int = 10
    seed: int = 7


@dataclass
class SimData:
    comments: pd.DataFrame
    users: pd.DataFrame
    hate_terms: list[str]
    params: SimParams
    notes: dict = field(default_factory=dict)


def _hate_prob(h, g, mult=1.0):
    return np.minimum(h * g * mult, 0.5)


def simulate(cfg: StudyConfig, params: SimParams = SimParams(), ban: bool = True) -> SimData:
    rng = np.random.default_rng(params.seed)
    P = params
    weeks = np.arange(-cfg.pre_weeks, cfg.post_weeks)
    a_t = 1 + 0.01 * weeks + P.activity_bump * (weeks >= 0)
    g_t = 1 + P.common_shock * (weeks >= 0)

    n = P.n_treated + P.n_pool
    treated = np.arange(n) < P.n_treated
    neighbor_type = treated | (rng.random(n) < P.neighbor_pool_frac)
    h = np.where(
        treated,
        rng.lognormal(np.log(0.010), 0.6, n),
        np.where(neighbor_type, rng.lognormal(np.log(0.007), 0.7, n), rng.lognormal(np.log(0.003), 0.8, n)),
    )
    lam = rng.lognormal(np.log(P.mean_activity), 0.7, n)
    s = np.where(treated, rng.beta(2, 3, n), 0.0)
    quit_ = treated & ban & (rng.random(n) < P.quit_base + P.quit_slope * s)

    banned_names = [b.lower() for b in cfg.banned_primary[:3]]
    home = rng.integers(0, len(banned_names), n)
    subs = np.array([f"sub{j:02d}" for j in range(P.n_subs)])
    nb = P.n_neighbor_subs
    alpha_nb = np.r_[np.full(nb, 2.0), np.full(P.n_subs - nb, 0.3)]
    alpha_gen = np.r_[np.full(nb, 0.3), np.full(P.n_subs - nb, 1.0)]
    prefs = np.vstack([rng.dirichlet(alpha_nb if t else alpha_gen) for t in neighbor_type])
    nb_prefs = prefs[:, :nb] / prefs[:, :nb].sum(axis=1, keepdims=True)
    authors = np.array([f"user_{i:05d}" for i in range(n)])

    hate_terms = [f"hx{k}" for k in range(P.n_hate_terms)]
    topic_terms = [f"tp{k}" for k in range(P.n_topic_terms)]
    neutral = np.array([f"w{k}" for k in range(2000)])
    zipf = 1 / np.arange(1, len(neutral) + 1)
    zipf /= zipf.sum()

    # --- comment "streams": (user, week, n comments, subreddit chooser, hate prob, kind)
    rows_user, rows_week, rows_kind = [], [], []
    for wi, w in enumerate(weeks):
        post = ban and w >= 0
        out_rate = lam * np.where(treated, 1 - s, 1.0) * a_t[wi]
        in_rate = lam * s * a_t[wi]
        stay = ~quit_ if post else np.ones(n, bool)
        k_out = rng.poisson(out_rate * stay)
        k_in = rng.poisson(in_rate) if not post else np.zeros(n, int)
        k_rel = rng.poisson(in_rate * P.migration * stay) if post else np.zeros(n, int)
        for k, kind in ((k_out, 0), (k_in, 1), (k_rel, 2)):
            idx = np.repeat(np.arange(n), k)
            rows_user.append(idx)
            rows_week.append(np.full(len(idx), wi))
            rows_kind.append(np.full(len(idx), kind))
    u = np.concatenate(rows_user)
    wi = np.concatenate(rows_week)
    kind = np.concatenate(rows_kind)
    m = len(u)

    post_mask = ban & (weeks[wi] >= 0) & treated[u]
    mult = np.select(
        [kind == 1, kind == 2, post_mask],
        [P.inside_hate_mult, P.relocated_hate_mult, 1 - P.deterrence],
        default=1.0,
    )
    p = _hate_prob(h[u], g_t[wi], mult)
    n_tok = 1 + rng.poisson(MEAN_TOKENS - 1, m)
    n_hate = rng.binomial(n_tok, p)

    # subreddit: regular prefs for outside, home banned sub for inside, neighbours for relocated
    cum = prefs.cumsum(axis=1)
    cum_nb = nb_prefs.cumsum(axis=1)
    r = rng.random(m)
    sub_out = subs[np.minimum((r[:, None] > cum[u]).sum(axis=1), P.n_subs - 1)]
    sub_rel = subs[np.minimum((r[:, None] > cum_nb[u]).sum(axis=1), nb - 1)]
    sub_in = np.array(banned_names)[home[u]]
    subreddit = np.where(kind == 1, sub_in, np.where(kind == 2, sub_rel, sub_out))

    ban_ts = int(cfg.ban_date.timestamp())
    created = ban_ts + weeks[wi] * 7 * 86400 + rng.integers(0, 7 * 86400, m)

    neutral_draw = rng.choice(neutral, size=int(n_tok.sum()), p=zipf)
    hate_draw = rng.choice(hate_terms, size=int(n_hate.sum()))
    topic_draw = rng.choice(topic_terms, size=int(n_tok.sum()))
    topic_flag = rng.random(int(n_tok.sum())) < 0.10
    bodies = []
    pos_n = pos_h = 0
    for i in range(m):
        k, kh = int(n_tok[i]), int(n_hate[i])
        toks = neutral_draw[pos_n:pos_n + k - kh].tolist()
        if kind[i] == 1:
            flags = topic_flag[pos_n:pos_n + k - kh]
            toks = [tp if f else t for t, f, tp in zip(toks, flags, topic_draw[pos_n:pos_n + k - kh])]
        toks += hate_draw[pos_h:pos_h + kh].tolist()
        pos_n += k - kh
        pos_h += kh
        bodies.append(" ".join(toks))

    comments = pd.DataFrame({
        "id": [f"c{i}" for i in range(m)],
        "author": authors[u],
        "subreddit": subreddit,
        "created_utc": created.astype(np.int64),
        "body": bodies,
    }).sort_values("created_utc", ignore_index=True)

    # --- closed-form truth for treated users (weekly means over post / pre weeks)
    post_w, pre_w = weeks >= 0, weeks < 0
    base_out = (lam * (1 - s))[:, None] * a_t[None, post_w]
    rel = (lam * s * P.migration)[:, None] * a_t[None, post_w]
    stay = (~quit_).astype(float)[:, None]
    e0_hate = base_out * MEAN_TOKENS * _hate_prob(h[:, None], g_t[None, post_w])
    e1_hate = stay * (
        base_out * MEAN_TOKENS * _hate_prob(h[:, None], g_t[None, post_w], 1 - P.deterrence)
        + rel * MEAN_TOKENS * _hate_prob(h[:, None], g_t[None, post_w], P.relocated_hate_mult)
    )
    inside_pre = ((lam * s)[:, None] * a_t[None, pre_w] * MEAN_TOKENS
                  * _hate_prob(h[:, None], g_t[None, pre_w], P.inside_hate_mult)).mean(axis=1)
    users = pd.DataFrame({
        "author": authors,
        "sim_treated": treated,
        "hatefulness": h,
        "banned_share": s,
        "quit": quit_,
        "true_att_hate_tokens": np.where(treated, (e1_hate - e0_hate).mean(axis=1), 0.0) if ban else 0.0,
        "true_att_comments": np.where(treated, (stay * (base_out + rel) - base_out).mean(axis=1), 0.0) if ban else 0.0,
        "true_inside_pre_hate_tokens": inside_pre,
    })
    return SimData(comments=comments, users=users, hate_terms=hate_terms, params=P)
