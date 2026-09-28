import dataclasses

import pytest

from banshock.config import load_config


@pytest.fixture(scope="session")
def cfg():
    return load_config()


@pytest.fixture(scope="session")
def small_cfg(cfg):
    return dataclasses.replace(cfg, pre_weeks=14, post_weeks=8, match_weeks=6)
