import json
import os
from pathlib import Path

import pytest

os.environ.setdefault("REMIX_DATA_PROVIDER", "synthetic")  # no test may reach the network: each one mocks its transport

from remix_backtest.data.synthetic import SyntheticProvider
from remix_backtest.schema import Strategy

STRATEGIES = Path(__file__).resolve().parents[1] / "examples" / "strategies"


def load(name: str) -> Strategy:
    return Strategy.model_validate(json.loads((STRATEGIES / f"{name}.json").read_text()))


@pytest.fixture
def provider() -> SyntheticProvider:
    return SyntheticProvider()


@pytest.fixture
def tech_dip() -> Strategy:
    return load("tech_dip_buyer")


@pytest.fixture
def etf_rotation() -> Strategy:
    return load("steady_dividend_etf_rotation")


@pytest.fixture
def etf_remix() -> Strategy:
    return load("dip_buyer_etfs_only")
