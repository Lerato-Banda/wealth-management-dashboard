"""Tests for loading and validating the demonstration portfolio."""

from pathlib import Path

import pandas as pd
import pytest

from src.data_loader import (
    PortfolioValidationError,
    load_portfolio,
    validate_portfolio,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEMO_PORTFOLIO = PROJECT_ROOT / "data" / "portfolio.csv"

HEADER = (
    "ticker,name,asset_class,sector,quantity,latest_price,cost_basis_per_unit"
)


def _write_csv(directory: Path, body: str, name: str = "portfolio.csv") -> Path:
    path = directory / name
    path.write_text(HEADER + "\n" + body, encoding="utf-8")
    return path


def test_demo_portfolio_loads_eight_fictional_holdings():
    portfolio = load_portfolio(DEMO_PORTFOLIO)

    assert list(portfolio.columns) == HEADER.split(",")
    assert len(portfolio) == 8
    assert portfolio["ticker"].is_unique
    assert portfolio["quantity"].sum() > 0
    assert (portfolio["latest_price"] >= 0).all()


def test_numeric_columns_are_parsed_and_strings_are_stripped(tmp_path):
    path = _write_csv(
        tmp_path,
        "AAA, Alpha ,Equity, Technology ,10,50,40\n",
    )

    portfolio = load_portfolio(path)

    assert portfolio.loc[0, "name"] == "Alpha"
    assert portfolio.loc[0, "sector"] == "Technology"
    assert portfolio.loc[0, "quantity"] == 10
    assert portfolio.loc[0, "latest_price"] == 50


def test_missing_file_raises_file_not_found(tmp_path):
    missing = tmp_path / "absent.csv"

    with pytest.raises(FileNotFoundError, match="Portfolio file not found"):
        load_portfolio(missing)


def test_empty_file_is_rejected(tmp_path):
    path = tmp_path / "empty.csv"
    path.write_text("", encoding="utf-8")

    with pytest.raises(PortfolioValidationError, match="empty"):
        load_portfolio(path)


def test_missing_column_is_rejected(tmp_path):
    path = tmp_path / "portfolio.csv"
    path.write_text(
        "ticker,name,asset_class,quantity,latest_price,cost_basis_per_unit\n"
        "AAA,Alpha,Equity,10,50,40\n",
        encoding="utf-8",
    )

    with pytest.raises(PortfolioValidationError, match="sector"):
        load_portfolio(path)


def test_blank_required_field_is_rejected(tmp_path):
    path = _write_csv(tmp_path, "AAA,,Equity,Technology,10,50,40\n")

    with pytest.raises(PortfolioValidationError, match="name"):
        load_portfolio(path)


def test_non_numeric_price_is_rejected(tmp_path):
    path = _write_csv(tmp_path, "AAA,Alpha,Equity,Technology,10,N/A,40\n")

    with pytest.raises(PortfolioValidationError, match="latest_price"):
        load_portfolio(path)


def test_negative_quantity_is_rejected(tmp_path):
    path = _write_csv(tmp_path, "AAA,Alpha,Equity,Technology,-1,50,40\n")

    with pytest.raises(PortfolioValidationError, match="quantity cannot be negative"):
        load_portfolio(path)


def test_negative_price_is_rejected(tmp_path):
    path = _write_csv(tmp_path, "AAA,Alpha,Equity,Technology,10,-5,40\n")

    with pytest.raises(PortfolioValidationError, match="latest_price cannot be negative"):
        load_portfolio(path)


def test_negative_cost_basis_is_rejected(tmp_path):
    path = _write_csv(tmp_path, "AAA,Alpha,Equity,Technology,10,50,-1\n")

    with pytest.raises(
        PortfolioValidationError, match="cost_basis_per_unit cannot be negative"
    ):
        load_portfolio(path)


def test_duplicate_tickers_are_rejected(tmp_path):
    path = _write_csv(
        tmp_path,
        "AAA,Alpha,Equity,Technology,10,50,40\n"
        "AAA,Alpha again,Equity,Technology,5,20,10\n",
    )

    with pytest.raises(PortfolioValidationError, match="Duplicate tickers"):
        load_portfolio(path)


def test_zero_quantity_is_allowed(tmp_path):
    path = _write_csv(tmp_path, "AAA,Alpha,Equity,Technology,0,50,40\n")

    portfolio = load_portfolio(path)

    assert portfolio.loc[0, "quantity"] == 0


def test_loader_does_not_require_the_caller_frame_to_change():
    original = pd.DataFrame(
        {
            "ticker": ["AAA"],
            "name": [" Alpha "],
            "asset_class": ["Equity"],
            "sector": ["Technology"],
            "quantity": ["10"],
            "latest_price": ["50"],
            "cost_basis_per_unit": ["40"],
            "notes": ["ignored extra column"],
        }
    )
    before = original.copy()

    cleaned = validate_portfolio(original)

    pd.testing.assert_frame_equal(original, before)
    assert "notes" not in cleaned.columns
    assert cleaned.loc[0, "name"] == "Alpha"

def test_ticker_named_na_is_perserved(tmp_path):
    path = _write_csv(
        tmp_path,
        "NA,National Company,Equity,Technology,10,50,40\n",
    )

    portfolio = load_portfolio(path)

    assert portfolio.loc[0, "ticker"] =="NA"



def test_tickers_are_compared_without_case_sensitivity(tmp_path):
    path = _write_csv(
        tmp_path,
        "AAA,Alpha,Equity,Technology,10,50,40\n"
            "aaa,Alpha Again,Equity,Technology,5,20,10\n",
    )

    with pytest.raises(PortfolioValidationError, match="Duplicate tickers"):
        load_portfolio(path)


def test_infinite_price_is_rejected(tmp_path):
    path = _write_csv(
        tmp_path,
        "AAA,Alpha,Equity,Technology,10,inf,40\n",
    )

    with pytest.raises(PortfolioValidationError, match="finite number"):
        load_portfolio(path)


def test_header_only_csv_is_rejected(tmp_path):
    path = tmp_path / "portfolio.csv"
    path.write_text(HEADER + "\n", encoding="utf-8")

    with pytest.raises(PortfolioValidationError):
        load_portfolio(path)


def test_whitespace_only_required_field_is_rejected(tmp_path):
    path = _write_csv(
        tmp_path,
        "AAA,Alpha,   ,Technology,10,50,40\n",
    )

    with pytest.raises(PortfolioValidationError):
        load_portfolio(path)
