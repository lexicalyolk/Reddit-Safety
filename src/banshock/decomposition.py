"""Migration accounting: how much of the banned communities' hate reappeared elsewhere?

Let H_in be the cohort's weekly lexicon hits *inside* the banned subreddits before the
ban (per treated user), and b the DiD effect on weekly lexicon hits *outside* them.
Then

    displacement ratio = b / H_in

is the share of the lost in-community hate that resurfaced on the rest of Reddit:
0 means none moved, 1 means all of it moved, <0 means users became less hateful
elsewhere too. The net change in the cohort's platform-wide hate is b - H_in.

H_in after the ban is counterfactual (the communities no longer exist). The
``unscaled`` version holds it at its pre-ban level; the ``scaled`` version grows it by
the control group's post/pre change in outside hate, i.e. assumes the banned
communities would have followed the platform trend.
"""

from __future__ import annotations

import pandas as pd

from banshock.did import FEResult


def migration_accounting(panel: pd.DataFrame, res: FEResult) -> pd.DataFrame:
    t = panel[panel.treated == 1]
    c = panel[panel.treated == 0]
    inside_pre = t[t.rel_week < 0].n_hate_tokens_banned.mean()
    outside_pre = t[t.rel_week < 0].n_hate_tokens.mean()
    growth = c[c.rel_week >= 0].n_hate_tokens.mean() / c[c.rel_week < 0].n_hate_tokens.mean()
    b = res.params["did"]
    lo, hi = res.conf_int().loc["did"]
    rows = []
    for label, g in (("unscaled", 1.0), ("scaled", growth)):
        h_in = inside_pre * g
        rows.append({
            "counterfactual_inside": label,
            "inside_hate_per_user_week": h_in,
            "outside_hate_pre_per_user_week": outside_pre,
            "did_outside_hate_per_user_week": b,
            "displacement_ratio": b / h_in,
            "displacement_ci_low": lo / h_in,
            "displacement_ci_high": hi / h_in,
            "net_change_per_user_week": b - h_in,
            "net_change_pct_of_counterfactual_total": 100 * (b - h_in) / (outside_pre * g + h_in),
        })
    return pd.DataFrame(rows)
