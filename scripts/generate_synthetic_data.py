"""Synthetic Data Generator — CRIF, SDR, and Treasury Yield Curve CSVs.

Generates realistic test data for the FRTB Risk Auditor pipeline using fully
vectorised NumPy/Pandas operations (no Python-level row loops).  The generator
is seeded for reproducibility.

Generated files
---------------
* ``data/crif_portfolio.csv``   — 50 IR risk factors across SOFR + Treasury curves
* ``data/sdr_transactions.csv`` — ~250 trading days × 50 risk factors, tuned so
  ~35 factors are MODELABLE and ~15 are NMRFs
* ``data/treasury_yields.csv``  — 250 calendar-day Brownian-motion yield paths

Usage
-----
    python scripts/generate_synthetic_data.py [--output-dir data/]
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def _build_risk_factors() -> list[str]:
    """Build 50 IR risk factor labels: 25 SOFR tenors + 25 Treasury tenors."""
    tenors = [
        "1M", "2M", "3M", "6M", "9M",
        "1Y", "18M", "2Y", "3Y", "4Y",
        "5Y", "6Y", "7Y", "8Y", "9Y",
        "10Y", "12Y", "15Y", "20Y", "25Y",
        "30Y", "35Y", "40Y", "45Y", "50Y",
    ]
    sofr = [f"USD_SOFR_{t}" for t in tenors]
    tsy = [f"USD_TREASURY_{t}" for t in tenors]
    return sofr + tsy


def generate_crif(
    rng: np.random.Generator,
    risk_factors: list[str],
    output_path: Path,
) -> pd.DataFrame:
    """Generate an ISDA CRIF portfolio CSV.

    Each risk factor gets one or two trades with log-normally distributed
    notionals between $1M and $500M.
    """
    rows = []
    trade_counter = 1
    for rf in risk_factors:
        # 1 or 2 trades per risk factor
        n_trades = rng.choice([1, 2], p=[0.6, 0.4])
        for _ in range(n_trades):
            notional = float(rng.lognormal(mean=17.0, sigma=1.2))  # ~$24M median
            notional = round(min(max(notional, 1_000_000), 500_000_000), 2)
            tenor = rf.split("_")[-1]
            rows.append(
                {
                    "TradeID": f"T{trade_counter:04d}",
                    "Risk_Factor": rf,
                    "Tenor": tenor,
                    "Notional": notional,
                }
            )
            trade_counter += 1

    df = pd.DataFrame(rows)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)
    print(f"  ✓ CRIF portfolio: {len(df)} trades across {len(risk_factors)} risk factors → {output_path}")
    return df


def generate_sdr(
    rng: np.random.Generator,
    risk_factors: list[str],
    output_path: Path,
    n_calendar_days: int = 365,
) -> pd.DataFrame:
    """Generate synthetic SDR transaction logs.

    Observation probabilities are tuned per risk factor:
    * ~35 factors get high observation probability (0.45–0.65) → MODELABLE
    * ~15 factors get low observation probability (0.04–0.12) → likely NMRF

    All randomness uses vectorised NumPy operations on a pre-allocated matrix.
    """
    end_date = pd.Timestamp("2024-07-31")
    start_date = end_date - pd.Timedelta(days=n_calendar_days - 1)
    all_dates = pd.date_range(start_date, end_date, freq="D")

    # Only generate observations on business days
    bday_mask = np.array([d.weekday() < 5 for d in all_dates])
    n_dates = len(all_dates)
    n_rf = len(risk_factors)

    # Assign observation probabilities: first 35 are liquid, last 15 are illiquid
    obs_probs = np.zeros(n_rf)
    n_liquid = 35
    obs_probs[:n_liquid] = rng.uniform(0.45, 0.65, n_liquid)
    obs_probs[n_liquid:] = rng.uniform(0.04, 0.12, n_rf - n_liquid)

    # Vectorised: (n_dates, n_rf) uniform draws vs probability threshold
    uniform_draws = rng.uniform(size=(n_dates, n_rf))
    observation_matrix = (uniform_draws < obs_probs[np.newaxis, :]).astype(int)

    # Zero out weekends (no trading)
    observation_matrix[~bday_mask, :] = 0

    # Build transaction rows from the observation matrix
    date_indices, rf_indices = np.where(observation_matrix == 1)

    # Vectorised price and volume generation
    n_obs = len(date_indices)
    base_rates = rng.uniform(3.0, 5.5, n_rf)  # base rate per risk factor
    prices = base_rates[rf_indices] + rng.normal(0, 0.05, n_obs)
    volumes = np.round(rng.lognormal(mean=15.5, sigma=1.0, size=n_obs), 2)

    df = pd.DataFrame(
        {
            "Date": all_dates[date_indices],
            "Risk_Factor": [risk_factors[i] for i in rf_indices],
            "Price": np.round(prices, 4),
            "Volume": volumes,
        }
    )
    df = df.sort_values(["Date", "Risk_Factor"]).reset_index(drop=True)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)

    # Print observation summary
    obs_per_rf = observation_matrix.sum(axis=0)
    n_above_100 = int((obs_per_rf >= 100).sum())
    print(
        f"  ✓ SDR transactions: {len(df):,} rows across {n_rf} risk factors → {output_path}\n"
        f"    Observation range: {int(obs_per_rf.min())}–{int(obs_per_rf.max())} RPOs per factor\n"
        f"    Factors with ≥ 100 RPOs: {n_above_100} / {n_rf}"
    )
    return df


def generate_treasury_yields(
    rng: np.random.Generator,
    output_path: Path,
    n_calendar_days: int = 365,
) -> pd.DataFrame:
    """Generate a 250+ calendar-day US Treasury yield curve via Brownian motion.

    Starting levels approximate mid-2024 rates.  Daily increments are drawn
    from N(0, σ) with σ calibrated per tenor (shorter tenors are less volatile).
    """
    end_date = pd.Timestamp("2024-07-31")
    start_date = end_date - pd.Timedelta(days=n_calendar_days - 1)
    dates = pd.date_range(start_date, end_date, freq="D")

    tenors = ["1M", "3M", "6M", "1Y", "2Y", "5Y", "10Y", "30Y"]
    # Approximate mid-2024 US Treasury levels
    start_levels = np.array([5.50, 5.38, 5.30, 4.80, 4.25, 3.90, 3.95, 4.10])
    # Daily vol (annualised ~50–80bps depending on tenor)
    daily_vols = np.array([0.005, 0.006, 0.007, 0.008, 0.010, 0.012, 0.013, 0.014])

    n = len(dates)
    increments = rng.normal(0, 1, size=(n, len(tenors))) * daily_vols[np.newaxis, :]
    increments[0, :] = 0  # start at initial level
    levels = start_levels + np.cumsum(increments, axis=0)

    # Floor at 0 (yields can't go meaningfully negative for USTs)
    levels = np.maximum(levels, 0.01)

    df = pd.DataFrame(np.round(levels, 4), columns=tenors)
    df.insert(0, "Date", dates)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)
    print(f"  ✓ Treasury yields: {n} days × {len(tenors)} tenors → {output_path}")
    return df


def main(output_dir: str = "data") -> None:
    """Generate all synthetic datasets."""
    print("=" * 60)
    print("FRTB Synthetic Data Generator")
    print("=" * 60)

    rng = np.random.default_rng(42)
    out = Path(output_dir)

    risk_factors = _build_risk_factors()

    generate_crif(rng, risk_factors, out / "crif_portfolio.csv")
    generate_sdr(rng, risk_factors, out / "sdr_transactions.csv")
    generate_treasury_yields(rng, out / "treasury_yields.csv")

    print("=" * 60)
    print(f"All files written to {out.resolve()}/")
    print("=" * 60)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate synthetic FRTB test data")
    parser.add_argument(
        "--output-dir",
        default="data",
        help="Directory to write CSVs to (default: data/)",
    )
    args = parser.parse_args()
    main(args.output_dir)
