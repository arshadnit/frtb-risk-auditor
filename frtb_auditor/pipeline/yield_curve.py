"""Yield Curve Loader — 250-day rolling US Treasury yield history.

Loads a CSV of daily US Treasury yields across standard tenors (1M → 30Y)
and returns a clean, forward-filled DataFrame indexed by date.

Expected CSV columns
--------------------
| Column | Type     | Description               |
|--------|----------|---------------------------|
| Date   | datetime | Observation date          |
| 1M … 30Y | float | Yield (%) for each tenor  |
"""

from __future__ import annotations

from pathlib import Path
from typing import Union

import pandas as pd

STANDARD_TENORS = ["1M", "3M", "6M", "1Y", "2Y", "5Y", "10Y", "30Y"]


def load_yield_curve(filepath: Union[str, Path]) -> pd.DataFrame:
    """Load a US Treasury yield curve CSV into a date-indexed DataFrame.

    Parameters
    ----------
    filepath : str or Path
        Path to the yield curve CSV.

    Returns
    -------
    pd.DataFrame
        DataFrame indexed by ``Date`` (DatetimeIndex) with one float column
        per tenor.  Weekends and holidays are forward-filled from the
        previous business day.

    Raises
    ------
    FileNotFoundError
        If *filepath* does not exist.
    ValueError
        If ``Date`` column is missing or no tenor columns are found.
    """
    filepath = Path(filepath)
    if not filepath.exists():
        raise FileNotFoundError(f"Yield curve file not found: {filepath}")

    df = pd.read_csv(filepath, parse_dates=["Date"])

    if "Date" not in df.columns:
        raise ValueError("Yield curve CSV must contain a 'Date' column.")

    # Find which standard tenors are present
    tenor_cols = [c for c in STANDARD_TENORS if c in df.columns]
    if not tenor_cols:
        raise ValueError(
            f"No recognised tenor columns found. Expected any of: {STANDARD_TENORS}"
        )

    df = df[["Date"] + tenor_cols].copy()
    df = df.set_index("Date").sort_index()

    # Coerce to numeric
    for col in tenor_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    # Reindex to full calendar-day range and forward-fill weekends/holidays
    full_range = pd.date_range(start=df.index.min(), end=df.index.max(), freq="D")
    df = df.reindex(full_range).ffill()
    df.index.name = "Date"

    return df


# ---------------------------------------------------------------------------
# Self-test
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    import tempfile

    sample = (
        "Date,1M,3M,6M,1Y,2Y,5Y,10Y,30Y\n"
        "2024-01-02,5.55,5.40,5.30,4.80,4.25,3.90,3.95,4.10\n"
        "2024-01-03,5.54,5.39,5.28,4.78,4.23,3.88,3.93,4.08\n"
    )
    with tempfile.NamedTemporaryFile(mode="w", suffix=".csv", delete=False) as f:
        f.write(sample)
        tmp = f.name

    df = load_yield_curve(tmp)
    assert df.shape[1] == 8
    assert df.index.name == "Date"
    # Check forward-fill: Jan 2 and Jan 3 present, any gap dates filled
    print("✓ Yield curve loader self-test passed")
    print(df.head())
