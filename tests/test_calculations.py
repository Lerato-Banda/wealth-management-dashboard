"""Hand-calculated tests for demonstration portfolio valuation.

Three holdings are worth £500, £300 and £200. Together they are worth £1,000,
so their weights are 50%, 30% and 20%.
"""

from pathlib import Path

import pandas as pd
import pytest

from src.calculations import (
    asset_allocation,
    calculate_cost_values,
    calculate_market_values,
    calculate_unrealised_gain,
    calculate_weights,
    total_market_value,
)
from src.data_loader import load_portfolio


@pytest.fixture
def three_holdings():
    """AAA £500, BBB £300, CCC £200. Costs are £400, £150 and £240."""
    return pd.DataFrame(
        {
            "ticker": ["AAA", "BBB", "CCC"],
            "name": ["Alpha", "Bravo", "Charlie"],
            "asset_class": ["Equity", "Equity", "Fixed Income"],
            "sector": ["Technology", "Consumer", "Government"],
            "quantity": [10, 15, 4],
            "latest_price": [50, 20, 50],
            "cost_basis_per_unit": [40, 10, 60],
        }
    )


def test_market_values_match_quantity_times_price(three_holdings):
    values = calculate_market_values(three_holdings)

    assert list(values) == [500, 300, 200]


def test_cost_values_match_quantity_times_cost_basis(three_holdings):
    values = calculate_cost_values(three_holdings)

    assert list(values) == [400, 150, 240]


def test_total_market_value_is_one_thousand(three_holdings):
    assert total_market_value(three_holdings) == 1000


def test_weights_are_fifty_thirty_and_twenty_percent(three_holdings):
    weights = calculate_weights(three_holdings)

    assert list(weights) == pytest.approx([50, 30, 20])


def test_unrealised_gain_is_market_value_minus_cost(three_holdings):
    gain = calculate_unrealised_gain(three_holdings)

    assert list(gain["unrealised_gain"]) == [100, 150, -40]
    assert list(gain["unrealised_gain_pct"]) == pytest.approx([25, 100, -40 / 240 * 100])


def test_asset_allocation_groups_equity_and_fixed_income(three_holdings):
    allocation = asset_allocation(three_holdings)

    assert list(allocation["asset_class"]) == ["Equity", "Fixed Income"]
    assert list(allocation["market_value"]) == [800, 200]
    assert list(allocation["weight_pct"]) == pytest.approx([80, 20])


def test_calculations_do_not_modify_the_input(three_holdings):
    original = three_holdings.copy()

    calculate_market_values(three_holdings)
    calculate_cost_values(three_holdings)
    calculate_unrealised_gain(three_holdings)
    calculate_weights(three_holdings)
    total_market_value(three_holdings)
    asset_allocation(three_holdings)

    pd.testing.assert_frame_equal(three_holdings, original)


def test_empty_portfolio_has_zero_value_and_no_allocation(three_holdings):
    empty = three_holdings.iloc[0:0].copy()

    assert total_market_value(empty) == 0
    assert list(calculate_weights(empty)) == []
    assert list(calculate_market_values(empty)) == []
    allocation = asset_allocation(empty)
    assert list(allocation.columns) == ["asset_class", "market_value", "weight_pct"]
    assert allocation.empty


def test_zero_portfolio_value_uses_zero_weights():
    portfolio = pd.DataFrame(
        {
            "ticker": ["AAA", "BBB"],
            "asset_class": ["Equity", "Cash"],
            "quantity": [0, 5],
            "latest_price": [10, 0],
            "cost_basis_per_unit": [10, 1],
        }
    )

    assert total_market_value(portfolio) == 0
    assert list(calculate_weights(portfolio)) == [0, 0]
    allocation = asset_allocation(portfolio)
    assert list(allocation["weight_pct"]) == [0, 0]
    assert float(allocation["market_value"].sum()) == 0


def test_zero_cost_leaves_gain_percentage_missing():
    portfolio = pd.DataFrame(
        {
            "quantity": [5],
            "latest_price": [10],
            "cost_basis_per_unit": [0],
        }
    )

    gain = calculate_unrealised_gain(portfolio)

    assert gain.loc[0, "unrealised_gain"] == 50
    assert pd.isna(gain.loc[0, "unrealised_gain_pct"])


def test_missing_price_column_is_rejected(three_holdings):
    broken = three_holdings.drop(columns=["latest_price"])

    with pytest.raises(ValueError, match="latest_price"):
        total_market_value(broken)


def test_demo_portfolio_is_worth_forty_thousand_pounds():
    portfolio = load_portfolio(Path(__file__).resolve().parents[1] / "data" / "portfolio.csv")

    assert total_market_value(portfolio) == 40_000
    weights = calculate_weights(portfolio)
    sterling = weights.loc[portfolio["ticker"] == "STLG"].iloc[0]
    assert sterling == pytest.approx(5)

@pytest.mark.parametrize(
    "invalid_price",
    [float("nan"), float("inf"), float("-inf"), "not-a-number"],
)
def test_market_values_reject_invalid_prices(three_holdings, invalid_price):
    broken = three_holdings.copy()

    broken["latest_price"] = pd.Series(
        [invalid_price, 20, 50],
        index=broken.index,
        dtype="object",
    )

    with pytest.raises(ValueError, match="latest_price"):
        calculate_market_values(broken)

def test_cost_values_reject_missing_cost_basis(three_holdings):
    broken = three_holdings.drop(columns=["cost_basis_per_unit"])

    with pytest.raises(ValueError, match="cost_basis_per_unit"):
        calculate_cost_values(broken)

def test_asset_allocation_rejects_missing_asset_class(three_holdings):
    broken = three_holdings.drop(columns=["asset_class"])

    with pytest.raises(ValueError, match="asset_class"):
        asset_allocation(broken)

def test_demo_portfolio_has_correct_total_unrealised_gain():
    portfolio = load_portfolio(
        Path(__file__).resolve().parents[1] / "data" / "portfolio.csv"
    )

    gains = calculate_unrealised_gain(portfolio)

    assert gains["unrealised_gain"].sum() == 3_400

def test_demo_portfolio_weights_add_up_to_one_hundred_percent():
    portfolio = load_portfolio(
        Path(__file__).resolve().parents[1] / "data" / "portfolio.csv"
    )

    weights = calculate_weights(portfolio)

    assert weights.sum() == pytest.approx(100)