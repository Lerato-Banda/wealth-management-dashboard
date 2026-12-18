"""Portfolio valuation for the demonstration dashboard.

These functions price the fictional holdings already loaded from CSV.
They do not call market-data services, and they do not import Streamlit.

Formulas, in GBP for the sample portfolio:

- market value = quantity × latest price
- cost value = quantity × cost basis per unit
- unrealised gain = market value − cost value
- unrealised gain % = unrealised gain / cost value × 100
- weight % = market value / total market value × 100
- asset-class allocation = sum of market value within each asset class

A weight of 50 means 50 percent of the portfolio. When the total market
value is zero, every weight is 0 rather than the result of dividing by zero.
When a holding's cost value is zero, its gain percentage is missing.

Missing numbers and non-finite numbers raise ``ValueError``. They are not
skipped, because skipping them would understate the portfolio total.
"""

import pandas as pd

HOLDING_COLUMNS = ["quantity", "latest_price", "cost_basis_per_unit"]


def calculate_market_values(portfolio: pd.DataFrame) -> pd.Series:
    """Return each holding's market value: quantity × latest price.

    Raises:
        ValueError: a required column is missing, or a value is missing
            or not finite.
    """
    columns = ["quantity", "latest_price"]
    _require_columns(portfolio, columns)
    _require_finite_numbers(portfolio, columns)
    values = portfolio["quantity"] * portfolio["latest_price"]
    return values.rename("market_value")


def calculate_cost_values(portfolio: pd.DataFrame) -> pd.Series:
    """Return each holding's cost value: quantity × cost basis per unit.

    Raises:
        ValueError: a required column is missing, or a value is missing
            or not finite.
    """
    columns = ["quantity", "cost_basis_per_unit"]
    _require_columns(portfolio, columns)
    _require_finite_numbers(portfolio, columns)
    values = portfolio["quantity"] * portfolio["cost_basis_per_unit"]
    return values.rename("cost_value")


def calculate_unrealised_gain(portfolio: pd.DataFrame) -> pd.DataFrame:
    """Return unrealised gain in currency and as a percentage of cost.

    ``unrealised_gain_pct`` is missing where cost value is zero, because a
    percentage of a zero cost is undefined.
    """
    _require_columns(portfolio, HOLDING_COLUMNS)
    market_value = calculate_market_values(portfolio)
    cost_value = calculate_cost_values(portfolio)
    gain = (market_value - cost_value).rename("unrealised_gain")
    gain_pct = (gain / cost_value.where(cost_value != 0) * 100).rename(
        "unrealised_gain_pct"
    )
    return pd.DataFrame({"unrealised_gain": gain, "unrealised_gain_pct": gain_pct})


def calculate_weights(portfolio: pd.DataFrame) -> pd.Series:
    """Return each holding's weight as a percentage of total market value.

    Holdings in a portfolio worth zero each receive a weight of 0.
    """
    market_value = calculate_market_values(portfolio)
    total = float(market_value.sum())
    if total == 0:
        weights = pd.Series(0.0, index=portfolio.index, dtype="float64")
    else:
        weights = market_value / total * 100
    return weights.rename("weight_pct")


def total_market_value(portfolio: pd.DataFrame) -> float:
    """Return the sum of holding market values. An empty portfolio is worth 0."""
    return float(calculate_market_values(portfolio).sum())


def asset_allocation(portfolio: pd.DataFrame) -> pd.DataFrame:
    """Sum market value and weight by asset class.

    The result is a new table sorted by market value, largest first.
    It contains ``asset_class``, ``market_value`` and ``weight_pct``.
    """
    _require_columns(portfolio, ["asset_class", "quantity", "latest_price"])
    columns = ["asset_class", "market_value", "weight_pct"]
    if portfolio.empty:
        return pd.DataFrame(columns=columns)

    values = calculate_market_values(portfolio)
    grouped = (
        pd.DataFrame(
            {
                "asset_class": portfolio["asset_class"].to_numpy(),
                "market_value": values.to_numpy(),
            }
        )
        .groupby("asset_class", as_index=False, sort=False, dropna=False)["market_value"]
        .sum()
    )
    total = float(grouped["market_value"].sum())
    if total == 0:
        grouped["weight_pct"] = 0.0
    else:
        grouped["weight_pct"] = grouped["market_value"] / total * 100
    return grouped.sort_values(
        ["market_value", "asset_class"], ascending=[False, True]
    ).reset_index(drop=True)


def _require_columns(portfolio: pd.DataFrame, columns: list[str]) -> None:
    missing = [column for column in columns if column not in portfolio.columns]
    if missing:
        raise ValueError(
            "Cannot calculate portfolio values without columns: "
            + ", ".join(missing)
            + "."
        )


def _require_finite_numbers(portfolio: pd.DataFrame, columns: list[str]) -> None:
    """Raise if a numeric input is text, missing, or infinite.

    ``Series.sum`` skips NaN by default. Checking first keeps a blank or
    infinite price from disappearing out of the portfolio total.
    """
    for column in columns:
        values = portfolio[column]
        if not pd.api.types.is_numeric_dtype(values):
            raise ValueError(
                f"Column {column} must contain numbers. "
                "Portfolio calculations do not accept text in numeric fields."
            )
        invalid = values.isna()
        if pd.api.types.is_float_dtype(values):
            invalid = invalid | values.isin((float("inf"), float("-inf")))
        if invalid.any():
            raise ValueError(
                f"Column {column} contains missing or non-finite values. "
                "Every holding needs a finite number before a total or weight "
                "is calculated."
            )
