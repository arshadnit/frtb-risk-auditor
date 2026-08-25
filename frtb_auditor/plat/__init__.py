# PLAT — P&L Attribution Test Module
"""Implements the BCBS d457 P&L Attribution Test (PLAT) using Spearman rank
correlation and Kolmogorov-Smirnov distance with final Basel traffic-light
thresholds."""

from frtb_auditor.plat.plat_engine import PLATResult, run_plat

__all__ = ["PLATResult", "run_plat"]
