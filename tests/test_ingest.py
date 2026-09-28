import json

import pandas as pd
import pytest

from banshock.ingest import author_uniform, is_excluded_author

zstandard = pytest.importorskip("zstandard")


def _write_dump(path, objs):
    data = "\n".join(json.dumps(o) for o in objs).encode() + b"\n"
    path.write_bytes(zstandard.ZstdCompressor().compress(data))


def test_extract_stages(tmp_path, small_cfg):
    from banshock.ingest.pushshift_dumps import extract_banned_sub_comments, extract_cohort_comments

    ban = int(small_cfg.ban_date.timestamp())
    objs = [
        {"id": "1", "author": "hater", "subreddit": "GenderCritical", "created_utc": ban - 86400, "body": "x"},
        {"id": "2", "author": "hater", "subreddit": "news", "created_utc": ban + 86400, "body": "y"},
        {"id": "3", "author": "AutoModerator", "subreddit": "news", "created_utc": ban, "body": "z"},
        {"id": "4", "author": "old", "subreddit": "news", "created_utc": ban - 400 * 86400, "body": "z"},
        {"id": "5", "author": "bystander", "subreddit": "news", "created_utc": str(ban), "body": "w"},
    ]
    dump = tmp_path / "RC_test.zst"
    _write_dump(dump, objs)
    n = extract_banned_sub_comments([dump], small_cfg, tmp_path / "banned.parquet")
    banned = pd.read_parquet(tmp_path / "banned.parquet")
    assert n == 1 and banned.subreddit.tolist() == ["gendercritical"]

    cfg_all = small_cfg.__class__(**{**small_cfg.__dict__, "pool_sample_rate": 1.0})
    n = extract_cohort_comments([dump], cfg_all, {"hater"}, {"hater"}, tmp_path / "cohort.parquet")
    cohort = pd.read_parquet(tmp_path / "cohort.parquet")
    assert sorted(cohort.id) == ["1", "2", "5"]  # bot and out-of-window rows dropped


def test_author_sampling_is_deterministic():
    assert author_uniform("someone", 1) == author_uniform("someone", 1)
    assert author_uniform("someone", 1) != author_uniform("someone", 2)
    draws = [author_uniform(f"u{i}", 0) for i in range(5000)]
    assert 0.45 < sum(d < 0.5 for d in draws) / len(draws) < 0.55


def test_bot_filter():
    assert is_excluded_author("[deleted]") and is_excluded_author("RemindMeBot")
    assert not is_excluded_author("regular_user")
