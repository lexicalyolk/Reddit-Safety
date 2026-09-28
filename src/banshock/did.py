"""Two-way fixed-effects difference-in-differences and event studies.

All treatment starts on one date (29 June 2020), so the canonical TWFE estimator is
unbiased under parallel trends; the negative-weighting problems of TWFE with staggered
adoption (Goodman-Bacon 2021; Callaway & Sant'Anna 2021) do not arise here.

Fixed effects are absorbed by alternating projections (exact in one sweep for a
balanced panel; iterated to convergence for unbalanced panels such as rate outcomes
that are undefined in inactive weeks). Standard errors are cluster-robust (CR1) with
the small-sample factor G/(G-1) * (N-1)/(N-K), where K counts only the non-absorbed
regressors because the absorbed effects are nested within clusters (as in reghdfe).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats


def demean(
    M: np.ndarray,
    codes: Sequence[np.ndarray],
    w: np.ndarray | None = None,
    tol: float = 1e-10,
    maxiter: int = 10_000,
) -> np.ndarray:
    """Residualise the columns of ``M`` on the fixed effects given by integer ``codes``."""
    M = np.array(M, dtype=float, copy=True)
    if M.ndim == 1:
        M = M[:, None]
    w = np.ones(len(M)) if w is None else np.asarray(w, dtype=float)
    sizes = [np.bincount(c, weights=w) for c in codes]
    for _ in range(maxiter):
        change = 0.0
        for c, size in zip(codes, sizes):
            means = np.column_stack(
                [np.bincount(c, weights=w * M[:, j], minlength=len(size)) for j in range(M.shape[1])]
            ) / size[:, None]
            step = means[c]
            M -= step
            change = max(change, float(np.abs(step).max(initial=0.0)))
        if change < tol or len(codes) == 1:
            break
    else:
        raise RuntimeError("fixed-effect absorption did not converge")
    return M


@dataclass
class FEResult:
    params: pd.Series
    vcov: pd.DataFrame
    nobs: int
    n_clusters: int
    dependent: str
    resid: np.ndarray | None = None

    @property
    def se(self) -> pd.Series:
        return pd.Series(np.sqrt(np.diag(self.vcov)), index=self.params.index)

    @property
    def df_resid(self) -> int:
        return self.n_clusters - 1

    @property
    def tstat(self) -> pd.Series:
        return self.params / self.se

    @property
    def pvalues(self) -> pd.Series:
        return pd.Series(2 * stats.t.sf(np.abs(self.tstat), self.df_resid), index=self.params.index)

    def conf_int(self, alpha: float = 0.05) -> pd.DataFrame:
        q = stats.t.ppf(1 - alpha / 2, self.df_resid)
        return pd.DataFrame({"lower": self.params - q * self.se, "upper": self.params + q * self.se})

    def table(self) -> pd.DataFrame:
        ci = self.conf_int()
        return pd.DataFrame(
            {"coef": self.params, "se": self.se, "t": self.tstat, "p": self.pvalues, "ci_low": ci.lower, "ci_high": ci.upper}
        )

    def wald(self, names: Sequence[str]) -> dict:
        """Joint test that the named coefficients are all zero (F with G-1 denominator df)."""
        names = list(names)
        b = self.params[names].to_numpy()
        V = self.vcov.loc[names, names].to_numpy()
        q = len(names)
        chi2 = float(b @ np.linalg.pinv(V) @ b)
        F = chi2 / q
        # With few clusters relative to q the cluster-robust V is poorly estimated and
        # the test over-rejects; report G so readers can judge.
        return {"q": q, "chi2": chi2, "F": F, "p": float(stats.f.sf(F, q, self.df_resid)),
                "n_clusters": self.n_clusters}


def _drop_singletons(df: pd.DataFrame, unit: str) -> pd.DataFrame:
    counts = df.groupby(unit, observed=True)[unit].transform("size")
    return df[counts > 1]


def fe_ols(
    df: pd.DataFrame,
    y: str,
    x: Sequence[str],
    fe: Sequence[str] = ("unit", "rel_week"),
    cluster: str = "unit",
    weights: str | None = None,
    keep_resid: bool = False,
) -> FEResult:
    """OLS of ``y`` on ``x`` absorbing the fixed effects ``fe``, clustered by ``cluster``."""
    x = list(x)
    cols = list(dict.fromkeys([y, *x, *fe, cluster] + ([weights] if weights else [])))
    d = df[cols].dropna()
    d = _drop_singletons(d, fe[0])
    if d.empty:
        raise ValueError(f"no usable observations for {y}")
    codes = [pd.factorize(d[f])[0] for f in fe]
    w = d[weights].to_numpy(float) if weights else np.ones(len(d))
    Z = demean(d[[y, *x]].to_numpy(float), codes, w)
    yt, Xt = Z[:, 0], Z[:, 1:]

    # Drop regressors that the fixed effects absorb completely (e.g. a dummy that is
    # constant within units); they carry no identifying variation.
    keep = np.abs(Xt).max(axis=0) > 1e-10
    if not keep.all():
        x = [c for c, k in zip(x, keep) if k]
        Xt = Xt[:, keep]
        if not x:
            raise ValueError(f"every regressor is absorbed by the fixed effects for {y}")

    sw = np.sqrt(w)
    Xw, yw = Xt * sw[:, None], yt * sw
    bread = np.linalg.pinv(Xw.T @ Xw)
    beta = bread @ (Xw.T @ yw)
    u = yt - Xt @ beta

    g = pd.factorize(d[cluster])[0]
    G = g.max() + 1
    scores = np.column_stack([np.bincount(g, weights=w * u * Xt[:, j], minlength=G) for j in range(Xt.shape[1])])
    n, k = len(d), Xt.shape[1]
    c = G / (G - 1) * (n - 1) / (n - k)
    V = c * bread @ (scores.T @ scores) @ bread
    return FEResult(
        params=pd.Series(beta, index=x),
        vcov=pd.DataFrame(V, index=x, columns=x),
        nobs=n,
        n_clusters=int(G),
        dependent=y,
        resid=u if keep_resid else None,
    )


def did(
    panel: pd.DataFrame,
    y: str,
    treat: str = "treated",
    rel: str = "rel_week",
    post_start: int = 0,
    unit: str = "unit",
    cluster: str = "unit",
    weights: str | None = None,
    extra: Sequence[str] = (),
) -> FEResult:
    """Canonical DiD: y_it = a_i + l_t + b * D_i * Post_t (+ extra) + e_it.

    ``treat`` may be binary (user-level design) or continuous (exposure design).
    """
    d = panel.assign(did=panel[treat].astype(float) * (panel[rel] >= post_start))
    return fe_ols(d, y, ["did", *extra], fe=(unit, rel), cluster=cluster, weights=weights)


def event_study(
    panel: pd.DataFrame,
    y: str,
    treat: str = "treated",
    rel: str = "rel_week",
    ref: int = -1,
    unit: str = "unit",
    cluster: str = "unit",
    weights: str | None = None,
) -> tuple[pd.DataFrame, dict, FEResult]:
    """Dynamic DiD with one coefficient per relative week (``ref`` omitted).

    Returns the coefficient table, the joint pre-trend test (all leads = 0), and the
    fitted model.
    """
    weeks = sorted(w for w in panel[rel].unique() if w != ref)
    D = panel[treat].astype(float).to_numpy()
    r = panel[rel].to_numpy()
    names = [f"es_{w}" for w in weeks]
    dummies = pd.DataFrame({n: D * (r == w) for n, w in zip(names, weeks)}, index=panel.index)
    res = fe_ols(pd.concat([panel, dummies], axis=1), y, names, fe=(unit, rel), cluster=cluster, weights=weights)
    tab = res.table().reset_index(names="term")
    tab["rel_week"] = tab.term.str.removeprefix("es_").astype(int)
    ref_row = pd.DataFrame([{"term": f"es_{ref}", "coef": 0.0, "se": 0.0, "t": np.nan, "p": np.nan,
                             "ci_low": 0.0, "ci_high": 0.0, "rel_week": ref}])
    tab = pd.concat([tab, ref_row], ignore_index=True).sort_values("rel_week", ignore_index=True)
    leads = [n for n, w in zip(names, weeks) if w < 0 and n in res.params.index]
    pretrend = res.wald(leads) if leads else {}
    return tab, pretrend, res
