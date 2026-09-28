"""Data-driven hate lexicon, following the logic of Chandrasekharan et al. (2017).

They derived a lexicon of terms over-represented in the banned communities (using
SAGE) and then filtered it by hand. Here the ranking step uses the weighted log-odds
ratio with an informative Dirichlet prior (Monroe, Colaresi & Quinn 2008), which does
the same job with a closed form. The ranked list is written to CSV with a ``keep``
column; **curating that file by hand is a required step** because distinctive
vocabulary also includes topic words (names, places, community jargon) that are not
hate speech and would turn the outcome into a topic measure.

A classifier-based scorer can be swapped in anywhere a :class:`Lexicon` is used, as
long as it exposes ``score(body) -> (n_tokens, n_hate_tokens, is_hate_comment)``.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from banshock.text import tokenize


def count_tokens(texts: Iterable[str]) -> Counter:
    counts: Counter = Counter()
    for t in texts:
        counts.update(tokenize(t))
    return counts


def log_odds_dirichlet(target: Counter, background: Counter, prior_scale: float = 0.01) -> pd.DataFrame:
    """Weighted log-odds (target vs background) with an informative Dirichlet prior.

    The prior for each word is ``prior_scale`` times its pooled count, so rare words
    are shrunk toward zero and the z-score is comparable across frequencies.
    """
    vocab = sorted(set(target) | set(background))
    y_t = np.array([target.get(w, 0) for w in vocab], dtype=float)
    y_b = np.array([background.get(w, 0) for w in vocab], dtype=float)
    alpha = prior_scale * (y_t + y_b)
    a0 = alpha.sum()
    n_t, n_b = y_t.sum(), y_b.sum()
    delta = np.log((y_t + alpha) / (n_t + a0 - y_t - alpha)) - np.log((y_b + alpha) / (n_b + a0 - y_b - alpha))
    var = 1.0 / (y_t + alpha) + 1.0 / (y_b + alpha)
    return pd.DataFrame(
        {"token": vocab, "z": delta / np.sqrt(var), "log_odds": delta, "target_count": y_t, "background_count": y_b}
    ).sort_values("z", ascending=False, ignore_index=True)


def derive_lexicon(
    target_texts: Iterable[str],
    background_texts: Iterable[str],
    top_k: int = 200,
    min_count: int = 20,
    prior_scale: float = 0.01,
) -> pd.DataFrame:
    """Rank candidate terms; returns the top ``top_k`` with a ``keep`` column for curation."""
    ranked = log_odds_dirichlet(count_tokens(target_texts), count_tokens(background_texts), prior_scale)
    ranked = ranked[(ranked.target_count >= min_count) & ranked.token.str.isalpha()]
    out = ranked.head(top_k).reset_index(drop=True)
    out["keep"] = True
    return out


@dataclass(frozen=True)
class Lexicon:
    terms: frozenset[str]

    @classmethod
    def from_csv(cls, path: str | Path) -> "Lexicon":
        df = pd.read_csv(path)
        if "keep" in df:
            df = df[df["keep"].astype(str).str.lower().isin({"true", "1", "yes"})]
        return cls(frozenset(df["token"].astype(str)))

    def score(self, body: str) -> tuple[int, int, int]:
        toks = tokenize(body)
        n_hate = sum(t in self.terms for t in toks)
        return len(toks), n_hate, int(n_hate > 0)

    def score_frame(self, comments: pd.DataFrame) -> pd.DataFrame:
        """Add ``n_tokens``, ``n_hate_tokens``, ``is_hate`` columns to a comments frame."""
        scores = np.array([self.score(b) for b in comments["body"]], dtype=np.int64).reshape(-1, 3)
        return comments.assign(n_tokens=scores[:, 0], n_hate_tokens=scores[:, 1], is_hate=scores[:, 2])
