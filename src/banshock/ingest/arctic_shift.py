"""Minimal client for the Arctic Shift archive API.

Arctic Shift (https://github.com/ArthurHeitmann/arctic_shift) serves historical Reddit
data, including banned subreddits, and is practical for small cohorts where
downloading monthly dumps is overkill. Reddit's own API cannot return content from
banned subreddits and caps listings at ~1,000 items, so it is not usable here.

Output rows match :data:`banshock.ingest.COMMENT_COLUMNS`, so API-sourced data can go
through the same pipeline as dump-sourced data. Check the project's API docs for
current parameters and rate limits before large pulls.
"""

from __future__ import annotations

import time
from collections.abc import Iterator

import pandas as pd

from banshock.config import StudyConfig
from banshock.ingest import is_excluded_author

BASE_URL = "https://arctic-shift.photon-reddit.com/api"


class ArcticShiftClient:
    def __init__(self, base_url: str = BASE_URL, pause_s: float = 1.0, max_retries: int = 5):
        import requests  # optional dependency: pip install banshock[api]

        self.session = requests.Session()
        self.base_url = base_url.rstrip("/")
        self.pause_s = pause_s
        self.max_retries = max_retries

    def _get(self, path: str, params: dict) -> list[dict]:
        for attempt in range(self.max_retries):
            resp = self.session.get(f"{self.base_url}/{path}", params=params, timeout=60)
            if resp.status_code == 429 or resp.status_code >= 500:
                time.sleep(self.pause_s * 2**attempt)
                continue
            resp.raise_for_status()
            return resp.json().get("data", [])
        raise RuntimeError(f"giving up on {path} {params}")

    def iter_comments(
        self,
        after: pd.Timestamp,
        before: pd.Timestamp,
        subreddit: str | None = None,
        author: str | None = None,
    ) -> Iterator[dict]:
        """Page forward through comments in ``[after, before)`` by creation time."""
        cursor = int(after.timestamp())
        end = int(before.timestamp())
        while cursor < end:
            params = {"after": cursor, "before": end, "limit": 100, "sort": "asc"}
            if subreddit:
                params["subreddit"] = subreddit
            if author:
                params["author"] = author
            page = self._get("comments/search", params)
            if not page:
                return
            for obj in page:
                if is_excluded_author(obj.get("author")):
                    continue
                yield {
                    "id": obj.get("id"),
                    "author": obj.get("author"),
                    "subreddit": (obj.get("subreddit") or "").lower(),
                    "created_utc": int(obj["created_utc"]),
                    "body": obj.get("body") or "",
                }
            last = int(page[-1]["created_utc"])
            # Advance past the last timestamp; comments sharing that second on a page
            # boundary may be missed, which is negligible at this scale.
            cursor = last + 1 if last >= cursor else cursor + 1
            time.sleep(self.pause_s)

    def banned_sub_comments(self, cfg: StudyConfig) -> pd.DataFrame:
        rows = [
            c
            for sub in sorted(cfg.all_banned)
            for c in self.iter_comments(cfg.window_start, cfg.ban_date, subreddit=sub)
        ]
        return pd.DataFrame(rows)

    def author_histories(self, cfg: StudyConfig, authors: list[str]) -> pd.DataFrame:
        rows = [
            c
            for a in authors
            for c in self.iter_comments(cfg.window_start, cfg.window_end, author=a)
        ]
        return pd.DataFrame(rows)
