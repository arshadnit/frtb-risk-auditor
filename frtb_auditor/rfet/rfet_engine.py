"""RFET Engine — BCBS d457 Risk Factor Eligibility Test.

Financial Background
--------------------
Under the FRTB Internal Models Approach (IMA), every risk factor in a bank's
pricing model must demonstrate sufficient liquidity via **Real Price Observations
(RPOs)** sourced from Swap Data Repositories (SDRs) and other trade reporting
venues.

A risk factor that fails the RFET is classified as a **Non-Modellable Risk
Factor (NMRF)**.  NMRFs cannot contribute to the diversified Expected Shortfall
(ES) calculation and instead receive a punitive **stress scenario capital add-on**
— typically 3–5× the capital that would be required if the factor were modelable.
This makes RFET pass/fail the single highest-impact binary classification in FRTB
capital optimisation.

Regulatory Rules (BCBS d457 / CRR2 Art. 325be)
-----------------------------------------------
A risk factor is deemed **MODELABLE** if *either* rule is satisfied within the
most recent 12-month observation window:

| Rule   | Condition                                                            |
|--------|----------------------------------------------------------------------|
| Rule A | Total RPOs ≥ 100 over the 12-month (365 calendar-day) window        |
| Rule B | Total RPOs ≥ 24  AND  no 90-calendar-day sub-period has < 4 RPOs    |

If neither rule is satisfied, the risk factor is classified as **NMRF**.

Implementation Notes
--------------------
* Rolling windows use **calendar days** (``rolling('365D')``, ``rolling('90D')``)
  applied to a ``DatetimeIndex`` — not integer-based trading-day windows — to
  align with the regulatory text's "12 months" / "90 days" language.
* All operations are vectorised via Pandas: no Python-level row loops.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import pandas as pd


# ---------------------------------------------------------------------------
# Result container
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class RFETResult:
    """Immutable result of the Risk Factor Eligibility Test for one factor.

    Attributes
    ----------
    risk_factor_id : str
        The risk factor label tested (e.g. ``USD_SOFR_5Y``).
    status : {"MODELABLE", "NMRF"}
        Overall classification.
    total_rpos : int
        Total Real Price Observations in the 12-month window.
    test_path : {"RULE_A", "RULE_B", "FAILED"}
        Which rule (if any) the factor passed through.
    min_90d_window_obs : int
        The minimum RPO count across all 90-calendar-day sub-windows.
        This is the binding constraint for Rule B.
    details : str
        Human-readable narrative for audit logging and agent output.
    """

    risk_factor_id: str
    status: Literal["MODELABLE", "NMRF"]
    total_rpos: int
    test_path: Literal["RULE_A", "RULE_B", "FAILED"]
    min_90d_window_obs: int
    details: str


# ---------------------------------------------------------------------------
# Core RFET logic
# ---------------------------------------------------------------------------
def run_rfet(
    observation_series: pd.Series,
    risk_factor_id: str = "UNKNOWN",
) -> RFETResult:
    """Run the RFET for a single risk factor's observation history.

    Parameters
    ----------
    observation_series : pd.Series
        Boolean (0/1) series with a ``DatetimeIndex``, where ``1`` indicates
        at least one Real Price Observation on that calendar day.  The index
        must span the full calendar-day range (weekends/holidays = 0).
    risk_factor_id : str, optional
        Label for the risk factor, by default ``"UNKNOWN"``.

    Returns
    -------
    RFETResult
        Frozen dataclass with classification, RPO count, and narrative.

    Raises
    ------
    ValueError
        If the series is empty or lacks a ``DatetimeIndex``.
    """
    if observation_series.empty:
        raise ValueError("Observation series is empty.")

    if not isinstance(observation_series.index, pd.DatetimeIndex):
        raise ValueError(
            "Observation series must have a DatetimeIndex for calendar-day rolling."
        )

    obs = observation_series.astype(int)

    # ── Rule A: ≥ 100 RPOs in any 365-calendar-day window ────────────────
    rolling_365 = obs.rolling("365D").sum()
    max_12m_rpos = int(rolling_365.max())

    # ── 90-day sub-window analysis (needed for Rule B) ────────────────────
    rolling_90 = obs.rolling("90D").sum()

    # Only evaluate 90-day windows that are fully mature (i.e. the window
    # genuinely spans 90 calendar days).  At the start of the series,
    # rolling('90D') ramps up from 1 day → 90 days, producing artificially
    # low counts.  We skip the first 89 days of the series AND restrict to
    # the 365-day evaluation period.
    cutoff_date = obs.index.max() - pd.Timedelta(days=365)
    mature_start = max(cutoff_date, obs.index.min()) + pd.Timedelta(days=89)
    rolling_90_mature = rolling_90.loc[rolling_90.index >= mature_start]
    min_90d_obs = int(rolling_90_mature.min()) if len(rolling_90_mature) > 0 else 0

    # Total RPOs in the last 365 calendar days
    obs_in_window = obs.loc[obs.index >= cutoff_date]
    total_rpos = int(obs_in_window.sum())

    # ── Classification ────────────────────────────────────────────────────
    if max_12m_rpos >= 100:
        status: Literal["MODELABLE", "NMRF"] = "MODELABLE"
        test_path: Literal["RULE_A", "RULE_B", "FAILED"] = "RULE_A"
        rule_detail = f"Rule A satisfied: {max_12m_rpos} RPOs in best 365-day window (≥ 100 required)."
    elif total_rpos >= 24 and min_90d_obs >= 4:
        status = "MODELABLE"
        test_path = "RULE_B"
        rule_detail = (
            f"Rule B satisfied: {total_rpos} RPOs (≥ 24) with min 90-day "
            f"sub-window = {min_90d_obs} (≥ 4 required)."
        )
    else:
        status = "NMRF"
        test_path = "FAILED"
        fail_reasons = []
        if total_rpos < 24:
            fail_reasons.append(f"total RPOs = {total_rpos} (< 24)")
        if max_12m_rpos < 100:
            fail_reasons.append(f"best 365-day window = {max_12m_rpos} RPOs (< 100)")
        if min_90d_obs < 4:
            fail_reasons.append(f"min 90-day sub-window = {min_90d_obs} RPOs (< 4)")
        rule_detail = "Neither Rule A nor Rule B satisfied: " + "; ".join(fail_reasons) + "."

    details = (
        f"RFET [{risk_factor_id}] → {status} via {test_path}\n"
        f"  Total RPOs (last 365 days): {total_rpos}\n"
        f"  Best 365-day window RPOs:   {max_12m_rpos}\n"
        f"  Min 90-day sub-window RPOs: {min_90d_obs}\n"
        f"  {rule_detail}"
    )

    return RFETResult(
        risk_factor_id=risk_factor_id,
        status=status,
        total_rpos=total_rpos,
        test_path=test_path,
        min_90d_window_obs=min_90d_obs,
        details=details,
    )


def run_rfet_batch(observation_matrix: pd.DataFrame) -> pd.DataFrame:
    """Run the RFET across all risk factors in an observation matrix.

    Parameters
    ----------
    observation_matrix : pd.DataFrame
        Boolean (0/1) DataFrame with a ``DatetimeIndex`` (rows = calendar
        days) and one column per risk factor.  Typically produced by
        :func:`frtb_auditor.pipeline.sdr_ingestor.build_observation_matrix`.

    Returns
    -------
    pd.DataFrame
        Summary table with one row per risk factor and columns:
        ``risk_factor_id``, ``status``, ``total_rpos``, ``test_path``,
        ``min_90d_window_obs``.
    """
    results = []
    for rf_col in observation_matrix.columns:
        result = run_rfet(observation_matrix[rf_col], risk_factor_id=rf_col)
        results.append(
            {
                "risk_factor_id": result.risk_factor_id,
                "status": result.status,
                "total_rpos": result.total_rpos,
                "test_path": result.test_path,
                "min_90d_window_obs": result.min_90d_window_obs,
            }
        )
    return pd.DataFrame(results)


# ---------------------------------------------------------------------------
# Self-test
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    import numpy as np

    rng = np.random.default_rng(42)

    print("=" * 70)
    print("RFET Engine — Inline Verification")
    print("=" * 70)

    # Full calendar-day range for 14 months (to have a proper 365-day window)
    dates = pd.date_range("2023-06-01", "2024-07-31", freq="D")

    # ── Test 1: Well-observed factor → MODELABLE via Rule A ───────────────
    obs_rich = pd.Series(0, index=dates, dtype=int)
    # Place observations on ~60% of business days (≈ 110+ per year)
    bdays = dates[dates.weekday < 5]
    chosen = rng.choice(bdays, size=150, replace=False)
    obs_rich.loc[chosen] = 1
    result1 = run_rfet(obs_rich, "RICH_FACTOR")
    print(f"\n{result1.details}")
    assert result1.status == "MODELABLE", f"Expected MODELABLE, got {result1.status}"

    # ── Test 2: Sparse but evenly spread → MODELABLE via Rule B ───────────
    obs_even = pd.Series(0, index=dates, dtype=int)
    # Place observations every 7 days within the last 365 calendar days
    # → ~52 observations total, ≥ 12 per any 90-day sub-window
    cutoff = dates.max() - pd.Timedelta(days=365)
    window_dates = dates[dates >= cutoff]
    even_picks = window_dates[::7]  # every 7th day
    obs_even.loc[even_picks] = 1
    result2 = run_rfet(obs_even, "EVEN_FACTOR")
    print(f"\n{result2.details}")
    assert result2.status == "MODELABLE", f"Expected MODELABLE, got {result2.status}"

    # ── Test 3: Too few observations → NMRF ───────────────────────────────
    obs_sparse = pd.Series(0, index=dates, dtype=int)
    sparse_picks = rng.choice(dates, size=10, replace=False)
    obs_sparse.loc[sparse_picks] = 1
    result3 = run_rfet(obs_sparse, "SPARSE_FACTOR")
    print(f"\n{result3.details}")
    assert result3.status == "NMRF", f"Expected NMRF, got {result3.status}"

    # ── Test 4: Clustered observations (gap > 90 days with < 4) → NMRF ───
    obs_cluster = pd.Series(0, index=dates, dtype=int)
    # Put 50 observations all in January 2024 → Rule A fails (< 100),
    # Rule B fails because the other 90-day windows have 0
    jan_days = dates[(dates >= "2024-01-01") & (dates <= "2024-01-31")]
    obs_cluster.loc[jan_days[:50]] = 1
    result4 = run_rfet(obs_cluster, "CLUSTERED_FACTOR")
    print(f"\n{result4.details}")
    assert result4.status == "NMRF", f"Expected NMRF, got {result4.status}"

    # ── Edge case: empty series ───────────────────────────────────────────
    try:
        run_rfet(pd.Series(dtype=int), "EMPTY")
        assert False, "Should have raised ValueError"
    except ValueError:
        print("\n✓ Correctly rejected empty series")

    print("\n" + "=" * 70)
    print("All RFET Engine tests passed ✓")
    print("=" * 70)
