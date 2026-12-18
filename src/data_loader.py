"""Load and validate the fictional demonstration portfolio.

The holdings file is a current snapshot: one row per ticker, valued in GBP.
This module only reads and checks that file. Pricing formulas live in
``calculations``.
"""

from pathlib import Path

import pandas as pd

REQUIRED_COLUMNS = [
    "ticker",
    "name",
    "asset_class",
    "sector",
    "quantity",
    "latest_price",
    "cost_basis_per_unit",
]

STRING_COLUMNS = ["ticker", "name", "asset_class", "sector"]
NUMERIC_COLUMNS = ["quantity", "latest_price", "cost_basis_per_unit"]
# Both price fields must be zero or positive. Quantity must be zero or positive.
NON_NEGATIVE_COLUMNS = ["quantity", "latest_price", "cost_basis_per_unit"]


class PortfolioValidationError(ValueError):
    """The portfolio file was found, but its contents are not usable."""


def load_portfolio(csv_path: str | Path) -> pd.DataFrame:
    """Read a portfolio CSV and return a validated copy.

    Raises:
        FileNotFoundError: ``csv_path`` is not an existing file.
        PortfolioValidationError: the file is empty, missing columns, or
            contains blank, non-numeric, non-finite, negative, or duplicate data.
    """
    path = Path(csv_path)
    if not path.is_file():
        raise FileNotFoundError(f"Portfolio file not found: {path}.")

    try:
        # Leave tokens such as "NA" as text. Pandas would otherwise treat
        # them as missing values, which would reject a legitimate ticker.
        # Blank fields are still rejected by validate_portfolio.
        raw = pd.read_csv(path, na_filter=False)
    except pd.errors.EmptyDataError as exc:
        raise PortfolioValidationError(
            f"Portfolio file is empty: {path}. "
            "It needs a header row and one row per holding."
        ) from exc

    if raw.empty:
        raise PortfolioValidationError(
            f"Portfolio file contains headers but no holdings: {path}."
        )

    return validate_portfolio(raw)

def validate_portfolio(portfolio: pd.DataFrame) -> pd.DataFrame:
    """Check a holdings table and return a cleaned copy.

    String fields are stripped. Numeric fields are parsed as numbers.
    The caller's DataFrame is left unchanged.
    """
    missing_columns = [
        column for column in REQUIRED_COLUMNS if column not in portfolio.columns
    ]
    if missing_columns:
        raise PortfolioValidationError(
            "Portfolio is missing required columns: "
            + ", ".join(missing_columns)
            + ". Required columns are: "
            + ", ".join(REQUIRED_COLUMNS)
            + "."
        )

    cleaned = portfolio.loc[:, REQUIRED_COLUMNS].copy()
    for column in STRING_COLUMNS:
        cleaned[column] = cleaned[column].astype("string").str.strip()
        cleaned.loc[cleaned[column] == "", column] = pd.NA

    for column in NUMERIC_COLUMNS:
        cleaned[column] = pd.to_numeric(cleaned[column], errors="coerce")

    _reject_missing_values(cleaned)
    _reject_non_finite_values(cleaned)
    _reject_negative_values(cleaned)
    _reject_duplicate_tickers(cleaned)
    return cleaned.reset_index(drop=True)


def _reject_missing_values(portfolio: pd.DataFrame) -> None:
    missing = portfolio[REQUIRED_COLUMNS].isna()
    bad_rows = missing.any(axis=1)
    if not bad_rows.any():
        return

    problems: list[str] = []
    for position in bad_rows.to_numpy().nonzero()[0]:
        columns = [
            column
            for column in REQUIRED_COLUMNS
            if bool(missing.iloc[position][column])
        ]
        ticker = portfolio.iloc[position]["ticker"]
        label = str(ticker) if pd.notna(ticker) else "blank ticker"
        problems.append(f"row {int(position) + 1} ({label}): {', '.join(columns)}")

    raise PortfolioValidationError(
        "Portfolio has missing or non-numeric values in required fields: "
        + "; ".join(problems)
        + "."
    )


def _reject_non_finite_values(portfolio: pd.DataFrame) -> None:
    """Reject positive and negative infinity.

    NaN is already rejected as a missing number. Infinity would pass a
    ``value < 0`` check when it is positive, then distort every total.
    """
    for column in NUMERIC_COLUMNS:
        values = portfolio[column]
        if not pd.api.types.is_float_dtype(values):
            continue
        infinite = values.isin((float("inf"), float("-inf")))
        if not infinite.any():
            continue
        tickers = portfolio.loc[infinite, "ticker"].astype(str).tolist()
        raise PortfolioValidationError(
            f"{column} must be a finite number. "
            "Positive and negative infinity are not allowed. "
            f"Affected tickers: {', '.join(tickers)}."
        )


def _reject_negative_values(portfolio: pd.DataFrame) -> None:
    for column in NON_NEGATIVE_COLUMNS:
        negative = portfolio[column] < 0
        if not negative.any():
            continue
        tickers = portfolio.loc[negative, "ticker"].astype(str).tolist()
        raise PortfolioValidationError(
            f"{column} cannot be negative. Affected tickers: {', '.join(tickers)}."
        )


def _reject_duplicate_tickers(portfolio: pd.DataFrame) -> None:
    """Reject tickers that match after stripping spaces and ignoring case."""
    keys = portfolio["ticker"].str.casefold()
    duplicated = keys.duplicated(keep=False)
    if not duplicated.any():
        return
    seen = portfolio.loc[duplicated, "ticker"].astype(str)
    tickers = sorted(dict.fromkeys(seen), key=str.casefold)
    raise PortfolioValidationError(
        "Duplicate tickers are not allowed: " + ", ".join(tickers) + ". "
        "Ticker comparison ignores case and surrounding spaces. "
        "The portfolio file is a current holdings snapshot with one row per ticker."
    )
