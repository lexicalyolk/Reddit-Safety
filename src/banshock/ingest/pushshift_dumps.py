"""Streaming readers for Pushshift-format ``.zst`` NDJSON dumps.

Pushshift's public API has been restricted to moderators since 2023, but the monthly
comment dumps (``RC_YYYY-MM.zst``) and per-subreddit dumps are distributed via
Academic Torrents. The per-subreddit files are the cheap way to get the banned
communities' history; the monthly files are needed for platform-wide activity of the
cohort and for the subreddit-level spillover panel.

Every function here makes one sequential pass and keeps memory bounded: only the
author sets, and whatever is written out in batches, are held in memory.
"""

from __future__ import annotations

import io
import json
import logging
from collections import defaultdict
from collections.abc import Callable, Iterable, Iterator
from pathlib import Path

import pandas as pd

from banshock.config import StudyConfig
from banshock.ingest import COMMENT_COLUMNS, author_uniform, is_excluded_author

log = logging.getLogger(__name__)


def iter_ndjson_zst(path: str | Path) -> Iterator[dict]:
    """Yield JSON objects from a zstd-compressed NDJSON dump, skipping bad lines."""
    import zstandard  # optional dependency: pip install banshock[dumps]

    # Recent dumps are compressed with --long=31; the default window is too small.
    dctx = zstandard.ZstdDecompressor(max_window_size=2**31)
    with open(path, "rb") as fh, dctx.stream_reader(fh) as reader:
        text = io.TextIOWrapper(reader, encoding="utf-8", errors="replace")
        for n, line in enumerate(text):
            try:
                yield json.loads(line)
            except json.JSONDecodeError:
                log.warning("%s: skipping malformed line %d", path, n)


def iter_comments(
    paths: Iterable[str | Path],
    cfg: StudyConfig,
    keep: Callable[[str, str], bool] | None = None,
) -> Iterator[dict]:
    """Yield normalised comments inside the study window.

    ``keep(author, subreddit_lower)`` is evaluated before the body is touched so that
    the common case (discard) stays cheap.
    """
    lo, hi = int(cfg.window_start.timestamp()), int(cfg.window_end.timestamp())
    for path in paths:
        log.info("reading %s", path)
        for obj in iter_ndjson_zst(path):
            author = obj.get("author")
            if is_excluded_author(author):
                continue
            ts = int(float(obj.get("created_utc", 0)))
            if not lo <= ts < hi:
                continue
            sub = (obj.get("subreddit") or "").lower()
            if keep is not None and not keep(author, sub):
                continue
            yield {
                "id": obj.get("id"),
                "author": author,
                "subreddit": sub,
                "created_utc": ts,
                "body": obj.get("body") or "",
            }


def _write_batches(rows: Iterator[dict], out: Path, batch_size: int = 500_000) -> int:
    import pyarrow as pa
    import pyarrow.parquet as pq

    out.parent.mkdir(parents=True, exist_ok=True)
    writer, total, batch = None, 0, []

    def flush() -> None:
        nonlocal writer
        table = pa.Table.from_pandas(pd.DataFrame(batch, columns=COMMENT_COLUMNS), preserve_index=False)
        if writer is None:
            writer = pq.ParquetWriter(out, table.schema)
        writer.write_table(table)

    for row in rows:
        batch.append(row)
        if len(batch) >= batch_size:
            flush()
            total += len(batch)
            batch = []
    if batch or writer is None:
        flush()
        total += len(batch)
    writer.close()
    return total


def extract_banned_sub_comments(paths: Iterable[str | Path], cfg: StudyConfig, out: Path) -> int:
    """Stage 1: all window comments posted in any listed banned subreddit."""
    banned = cfg.all_banned
    return _write_batches(iter_comments(paths, cfg, keep=lambda a, s: s in banned), out)


def extract_cohort_comments(
    monthly_paths: Iterable[str | Path],
    cfg: StudyConfig,
    treated_authors: set[str],
    ever_banned_authors: set[str],
    out: Path,
) -> int:
    """Stage 2: full platform history of the treated cohort plus a hashed control pool.

    The control pool is a deterministic ``pool_sample_rate`` sample of authors who never
    commented in a banned subreddit; matching later selects controls from it.
    """
    rate, seed = cfg.pool_sample_rate, cfg.seed

    def keep(author: str, _sub: str) -> bool:
        if author in treated_authors:
            return True
        return author not in ever_banned_authors and author_uniform(author, seed) < rate

    return _write_batches(iter_comments(monthly_paths, cfg, keep=keep), out)


def aggregate_subreddit_weeks(
    monthly_paths: Iterable[str | Path],
    cfg: StudyConfig,
    score: Callable[[str], tuple[int, int, int]],
    cohort_authors: set[str],
    subreddits: set[str] | None = None,
) -> pd.DataFrame:
    """Stage 3: subreddit x week x author-group totals over *all* authors.

    ``score(body) -> (n_tokens, n_hate_tokens, is_hate_comment)``. Author group is
    ``cohort`` for treated-cohort authors and ``other`` for everyone else.
    """
    banned = cfg.all_banned
    ban_ts = int(cfg.ban_date.timestamp())
    week_s = 7 * 24 * 3600
    acc: dict[tuple[str, int, str], list[int]] = defaultdict(lambda: [0, 0, 0, 0])

    def keep(_a: str, s: str) -> bool:
        return s not in banned and (subreddits is None or s in subreddits)

    for c in iter_comments(monthly_paths, cfg, keep=keep):
        week = (c["created_utc"] - ban_ts) // week_s
        group = "cohort" if c["author"] in cohort_authors else "other"
        n_tok, n_hate, is_hate = score(c["body"])
        a = acc[(c["subreddit"], week, group)]
        a[0] += 1
        a[1] += n_tok
        a[2] += n_hate
        a[3] += is_hate
    rows = [(s, w, g, *v) for (s, w, g), v in acc.items()]
    return pd.DataFrame(
        rows,
        columns=["subreddit", "rel_week", "group", "n_comments", "n_tokens", "n_hate_tokens", "n_hate_comments"],
    )
