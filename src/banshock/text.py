"""Tokenisation shared by lexicon derivation and scoring."""

from __future__ import annotations

import re

_URL = re.compile(r"https?://\S+|www\.\S+")
_TOKEN = re.compile(r"[a-z0-9]+(?:'[a-z]+)?")


def strip_quotes(body: str) -> str:
    """Drop Markdown quote lines: quoting someone else's slur is not producing it."""
    return "\n".join(line for line in body.split("\n") if not line.lstrip().startswith(">"))


def tokenize(body: str) -> list[str]:
    return _TOKEN.findall(_URL.sub(" ", strip_quotes(body).lower()))
