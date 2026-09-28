"""Data acquisition: Pushshift-format dumps (primary) and the Arctic Shift API."""

import hashlib

COMMENT_COLUMNS = ["id", "author", "subreddit", "created_utc", "body"]

_EXCLUDED_AUTHORS = {"[deleted]", "[removed]", "automoderator", "", None}


def is_excluded_author(author: str | None) -> bool:
    """Deleted accounts and obvious bots never enter either group."""
    if author is None:
        return True
    a = author.lower()
    return a in _EXCLUDED_AUTHORS or a.endswith("bot") or a.endswith("_bot")


def author_uniform(author: str, seed: int) -> float:
    """Deterministic pseudo-uniform draw in [0, 1) for hash-based sampling of authors."""
    h = hashlib.blake2b(f"{seed}:{author}".encode(), digest_size=8).digest()
    return int.from_bytes(h, "big") / 2**64
