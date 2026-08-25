"""CRIF Parser — ISDA Common Risk Interchange Format ingestion.

Parses CSV files conforming to the ISDA CRIF standard, which is the industry
format for exchanging initial margin sensitivities under the Standardised
Approach.  For our FRTB IMA context, we repurpose the CRIF schema to represent
the portfolio's risk factor inventory.

Expected CSV columns
--------------------
| Column      | Type  | Description                                 |
|-------------|-------|---------------------------------------------|
| TradeID     | str   | Unique trade identifier                     |
| Risk_Factor | str   | Risk factor label, e.g. ``USD_SOFR_5Y``     |
| Tenor       | str   | Tenor bucket, e.g. ``5Y``, ``10Y``          |
| Notional    | float | Position notional in USD                    |
"""

from __future__ import annotations

from pathlib import Path
from typing import Union

import pandas as pd

# Columns required in every valid CRIF file
REQUIRED_COLUMNS = {"TradeID", "Risk_Factor", "Tenor", "Notional"}

# Dtype map for coercion on read
_DTYPE_MAP = {
    "TradeID": str,
    "Risk_Factor": str,
    "Tenor": str,
    "Notional": float,
}


def parse_crif(filepath: Union[str, Path]) -> pd.DataFrame:
    """Parse an ISDA CRIF-formatted CSV into a validated DataFrame.

    Parameters
    ----------
    filepath : str or Path
        Path to the CRIF CSV file.

    Returns
    -------
    pd.DataFrame
        Cleaned DataFrame with columns ``TradeID``, ``Risk_Factor``,
        ``Tenor``, ``Notional``.  String columns are stripped of whitespace;
        ``Notional`` is coerced to ``float64``.

    Raises
    ------
    FileNotFoundError
        If *filepath* does not exist.
    ValueError
        If any required column is missing or if ``Notional`` contains
        non-numeric values that cannot be coerced.

    Examples
    --------
    >>> df = parse_crif("data/crif_portfolio.csv")
    >>> df.dtypes
    TradeID        object
    Risk_Factor    object
    Tenor          object
    Notional      float64
    dtype: object
    """
    filepath = Path(filepath)
    if not filepath.exists():
        raise FileNotFoundError(f"CRIF file not found: {filepath}")

    df = pd.read_csv(filepath, dtype={"TradeID": str, "Risk_Factor": str, "Tenor": str})

    # ── Column validation ─────────────────────────────────────────────────
    missing = REQUIRED_COLUMNS - set(df.columns)
    if missing:
        raise ValueError(
            f"CRIF file is missing required column(s): {sorted(missing)}. "
            f"Expected columns: {sorted(REQUIRED_COLUMNS)}"
        )

    # ── Type coercion & cleaning ──────────────────────────────────────────
    for col in ("TradeID", "Risk_Factor", "Tenor"):
        df[col] = df[col].astype(str).str.strip()

    df["Notional"] = pd.to_numeric(df["Notional"], errors="coerce").astype("float64")
    n_bad = df["Notional"].isna().sum()
    if n_bad > 0:
        raise ValueError(
            f"{n_bad} row(s) have non-numeric Notional values that could not "
            "be coerced.  Clean the source file and retry."
        )

    return df[list(REQUIRED_COLUMNS)]


# ---------------------------------------------------------------------------
# Self-test
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    import io

    sample_csv = io.StringIO(
        "TradeID,Risk_Factor,Tenor,Notional\n"
        "T001,USD_SOFR_5Y,5Y,10000000\n"
        "T002,USD_TREASURY_10Y,10Y,25000000\n"
    )
    # parse_crif expects a file path; write to temp for quick test
    import tempfile

    with tempfile.NamedTemporaryFile(mode="w", suffix=".csv", delete=False) as f:
        f.write(sample_csv.getvalue())
        tmp_path = f.name

    df = parse_crif(tmp_path)
    assert len(df) == 2
    assert set(df.columns) == REQUIRED_COLUMNS
    assert df["Notional"].dtype == "float64"
    print("✓ CRIF parser self-test passed")
    print(df.to_string(index=False))
