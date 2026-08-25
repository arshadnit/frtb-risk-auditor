# RFET — Risk Factor Eligibility Test Module
"""Implements the BCBS d457 Risk Factor Eligibility Test using calendar-day
rolling windows ('365D', '90D') to classify risk factors as MODELABLE or NMRF."""

from frtb_auditor.rfet.rfet_engine import RFETResult, run_rfet, run_rfet_batch

__all__ = ["RFETResult", "run_rfet", "run_rfet_batch"]
