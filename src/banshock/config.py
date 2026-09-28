"""Study configuration loaded from ``config/study.toml``."""

from __future__ import annotations

import tomllib
from dataclasses import dataclass, field, replace
from pathlib import Path

import pandas as pd

DEFAULT_CONFIG = Path(__file__).resolve().parents[2] / "config" / "study.toml"


@dataclass(frozen=True)
class StudyConfig:
    ban_date: pd.Timestamp
    pre_weeks: int
    post_weeks: int
    reference_week: int
    banned_primary: tuple[str, ...]
    banned_special: tuple[str, ...]
    min_pre_comments_banned: int = 3
    min_pre_comments_outside: int = 5
    lexicon_holdout_frac: float = 0.2
    pool_sample_rate: float = 0.02
    seed: int = 20200629
    lexicon_top_k: int = 200
    lexicon_min_count: int = 20
    lexicon_prior_scale: float = 0.01
    svd_components: int = 5
    match_weeks: int = 8
    match_neighbors: int = 50
    caliper_quantile: float = 0.95
    exclude_banned: tuple[str, ...] = field(default=())

    @property
    def banned(self) -> frozenset[str]:
        """Lower-cased set of banned subreddits in the active specification."""
        subs = set(self.banned_primary) | set(self.banned_special)
        return frozenset(s.lower() for s in subs if s not in self.exclude_banned)

    @property
    def all_banned(self) -> frozenset[str]:
        """Every listed banned subreddit, regardless of the active specification.

        Comments in these are never counted as "outside" activity, even when a
        robustness spec drops one of them from the treatment definition.
        """
        return frozenset(s.lower() for s in (*self.banned_primary, *self.banned_special))

    @property
    def window_start(self) -> pd.Timestamp:
        return self.ban_date - pd.Timedelta(weeks=self.pre_weeks)

    @property
    def window_end(self) -> pd.Timestamp:
        """Exclusive end of the study window."""
        return self.ban_date + pd.Timedelta(weeks=self.post_weeks)

    @property
    def estimation_start(self) -> int:
        """First relative week used for estimation (weeks before it are for matching only)."""
        return -self.pre_weeks + self.match_weeks

    @property
    def matching_end(self) -> pd.Timestamp:
        """Exclusive end of the matching window."""
        if self.match_weeks <= 0:
            return self.ban_date
        return self.window_start + pd.Timedelta(weeks=self.match_weeks)

    def without(self, *subs: str) -> "StudyConfig":
        return replace(self, exclude_banned=tuple(subs))


def load_config(path: str | Path = DEFAULT_CONFIG) -> StudyConfig:
    raw = tomllib.loads(Path(path).read_text())
    d, b, c, lx, m = raw["design"], raw["banned"], raw["cohort"], raw["lexicon"], raw["matching"]
    return StudyConfig(
        ban_date=pd.Timestamp(d["ban_date"], tz="UTC"),
        pre_weeks=d["pre_weeks"],
        post_weeks=d["post_weeks"],
        reference_week=d["reference_week"],
        banned_primary=tuple(b["primary"]),
        banned_special=tuple(b.get("special", [])),
        min_pre_comments_banned=c["min_pre_comments_banned"],
        min_pre_comments_outside=c["min_pre_comments_outside"],
        lexicon_holdout_frac=c["lexicon_holdout_frac"],
        pool_sample_rate=c["pool_sample_rate"],
        seed=c["seed"],
        lexicon_top_k=lx["top_k"],
        lexicon_min_count=lx["min_count"],
        lexicon_prior_scale=lx["prior_scale"],
        svd_components=m["svd_components"],
        match_weeks=m.get("match_weeks", 0),
        match_neighbors=m["neighbors"],
        caliper_quantile=m["caliper_quantile"],
    )


def rel_week(created_utc: pd.Series, ban_date: pd.Timestamp) -> pd.Series:
    """Integer week relative to the ban (week 0 starts on the ban date)."""
    ts = pd.to_datetime(created_utc, unit="s", utc=True)
    return ((ts - ban_date) // pd.Timedelta(weeks=1)).astype("int64")
