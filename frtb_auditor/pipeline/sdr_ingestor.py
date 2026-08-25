"""SDR Ingestor — Swap Data Repository transaction log ingestion.

Loads synthetic daily SDR transaction logs and pivots them into a
``(date × risk_factor)`` boolean observation matrix used downstream by the
RFET engine to count Real Price Observations (RPOs).

Expected CSV columns
--------------------
| Column      | Type     | Description                        |
|-------------|----------|------------------------------------|
| Date        | datetime | Trade date (YYYY-MM-DD)            |
| Risk_Factor | str      | Risk factor label                  |
| Price       | float    | Observed traded price / rate       |
| Volume      | float    | Notional volume traded             |
"""

from __future__ import annotations

from pathlib import Path
from typing import Union

import pandas as pd

REQUIRED_COLUMNS = {"Date", "Risk_Factor", "Price", "Volume"}


def ingest_sdr(filepath: Union[str, Path]) -> pd.DataFrame:
    """Ingest an SDR transaction log CSV into a clean, date-indexed DataFrame.

    Parameters
    ----------
    filepath : str or Path
        Path to the SDR transaction log CSV.

    Returns
    -------
    pd.DataFrame
        Cleaned DataFrame with ``Date`` (datetime64), ``Risk_Factor`` (str),
        ``Price`` (float64), ``Volume`` (float64).  Sorted by
        ``(Date, Risk_Factor)``.

    Raises
    ------
    FileNotFoundError
        If *filepath* does not exist.
    ValueError
        If any required column is missing.
    """
    filepath = Path(filepath)
    if not filepath.exists():
        raise FileNotFoundError(f"SDR file not found: {filepath}")

    df = pd.read_csv(filepath, parse_dates=["Date"])

    missing = REQUIRED_COLUMNS - set(df.columns)
    if missing:
        raise ValueError(
            f"SDR file is missing required column(s): {sorted(missing)}. "
            f"Expected columns: {sorted(REQUIRED_COLUMNS)}"
        )

    df["Risk_Factor"] = df["Risk_Factor"].astype(str).str.strip()
    df["Price"] = pd.to_numeric(df["Price"], errors="coerce")
    df["Volume"] = pd.to_numeric(df["Volume"], errors="coerce")
    df = df.sort_values(["Date", "Risk_Factor"]).reset_index(drop=True)

    return df


def build_observation_matrix(sdr_df: pd.DataFrame) -> pd.DataFrame:
    """Pivot SDR transactions into a boolean daily observation matrix.

    Each cell is ``1`` if at least one transaction was recorded for that
    (date, risk_factor) pair, ``0`` otherwise.  The index is a
    ``DatetimeIndex`` spanning every calendar day from the earliest to
    latest trade date (weekends and holidays are filled with 0).

    Parameters
    ----------
    sdr_df : pd.DataFrame
        Output of :func:`ingest_sdr`.

    Returns
    -------
    pd.DataFrame
        Boolean (0/1 int) matrix of shape ``(n_calendar_days, n_risk_factors)``
        with a ``DatetimeIndex``.
    """
    # Count transactions per (date, risk_factor)
    obs = (
        sdr_df.groupby(["Date", "Risk_Factor"])
        .size()
        .unstack(fill_value=0)
    )
    # Convert counts → boolean presence (1/0)
    obs = (obs > 0).astype(int)

    # Reindex to a full calendar-day range so rolling('365D') works correctly
    full_range = pd.date_range(start=obs.index.min(), end=obs.index.max(), freq="D")
    obs = obs.reindex(full_range, fill_value=0)
    obs.index.name = "Date"

    return obs


# ---------------------------------------------------------------------------
# Self-test
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    import tempfile

    sample = (
        "Date,Risk_Factor,Price,Volume\n"
        "2024-01-02,USD_SOFR_5Y,4.25,1000000\n"
        "2024-01-02,USD_SOFR_5Y,4.26,500000\n"
        "2024-01-03,USD_SOFR_10Y,4.50,2000000\n"
    )
    with tempfile.NamedTemporaryFile(mode="w", suffix=".csv", delete=False) as f:
        f.write(sample)
        tmp = f.name

    df = ingest_sdr(tmp)
    assert len(df) == 3
    assert set(df.columns) >= REQUIRED_COLUMNS

    obs = build_observation_matrix(df)
    assert obs.loc[pd.Timestamp("2024-01-02"), "USD_SOFR_5Y"] == 1
    assert obs.loc[pd.Timestamp("2024-01-02"), "USD_SOFR_10Y"] == 0
    print("✓ SDR ingestor self-test passed")
    print(obs)
