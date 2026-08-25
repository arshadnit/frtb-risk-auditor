"""Hermes FRTB Skill — AGY Agent tool bindings for the FRTB Risk Auditor.

This module exposes the RFET and PLAT regulatory engines as callable skills
for a persistent Google Antigravity (AGY) Hermes Agent.  The agent can:

* Run the Risk Factor Eligibility Test (RFET) to classify risk factors as
  MODELABLE or NMRF.
* Run the P&L Attribution Test (PLAT) to classify trading desks as
  GREEN / AMBER / RED under BCBS d457 thresholds.

The agent persists its conversation state across sessions via ``save_dir``,
enabling an auditor to maintain a running dialogue about FRTB compliance.

Usage
-----
    export GEMINI_API_KEY="your-key-here"
    python -m frtb_auditor.agent.hermes_frtb_skill

Then chat with the agent in the terminal.
"""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from frtb_auditor.pipeline.sdr_ingestor import build_observation_matrix, ingest_sdr
from frtb_auditor.plat.plat_engine import PLATResult, run_plat
from frtb_auditor.rfet.rfet_engine import RFETResult, run_rfet, run_rfet_batch

# ---------------------------------------------------------------------------
# System prompt — shapes the Hermes Agent's persona and domain knowledge
# ---------------------------------------------------------------------------
HERMES_SYSTEM_PROMPT = """\
You are a senior FRTB Risk Auditor Agent specialising in the Basel IV \
Fundamental Review of the Trading Book (BCBS d457 / CRR2).

Your expertise covers:
• Risk Factor Eligibility Tests (RFET) — classifying risk factors as \
MODELABLE or NMRF (Non-Modellable Risk Factor) based on Real Price \
Observation counts from Swap Data Repository logs.
• P&L Attribution Tests (PLAT) — evaluating trading desk model risk via \
Spearman rank correlation and Kolmogorov-Smirnov distance between \
Hypothetical P&L and Risk-Theoretical P&L.

When the user asks you to run an audit, use your tools to execute the RFET \
or PLAT engines.  Always explain the regulatory implication of the result \
in clear, professional language suitable for a Model Risk Committee report.

Respond concisely but thoroughly.  Cite specific regulatory thresholds when \
justifying pass/fail decisions.
"""


# ---------------------------------------------------------------------------
# Tool 1: RFET — Risk Factor Eligibility Test
# ---------------------------------------------------------------------------
def run_rfet_for_risk_factor(risk_factor_id: str, sdr_csv_path: str) -> str:
    """Runs the FRTB Risk Factor Eligibility Test (RFET) for a given risk factor.

    Loads the SDR transaction log from sdr_csv_path, isolates observations
    for the specified risk_factor_id, and returns MODELABLE or NMRF status
    with full supporting statistics.

    Args:
        risk_factor_id: The risk factor to test, e.g. "USD_SOFR_5Y".
        sdr_csv_path: Path to the SDR transaction log CSV file.
    """
    try:
        sdr_df = ingest_sdr(sdr_csv_path)
        obs_matrix = build_observation_matrix(sdr_df)

        if risk_factor_id not in obs_matrix.columns:
            available = sorted(obs_matrix.columns.tolist())
            return json.dumps(
                {
                    "error": f"Risk factor '{risk_factor_id}' not found in SDR data.",
                    "available_factors": available[:20],  # show first 20
                    "total_available": len(available),
                }
            )

        result: RFETResult = run_rfet(obs_matrix[risk_factor_id], risk_factor_id)
        return json.dumps(
            {
                "risk_factor_id": result.risk_factor_id,
                "status": result.status,
                "total_rpos": result.total_rpos,
                "test_path": result.test_path,
                "min_90d_window_obs": result.min_90d_window_obs,
                "details": result.details,
            }
        )
    except Exception as e:
        return json.dumps({"error": str(e)})


def run_rfet_batch_audit(sdr_csv_path: str) -> str:
    """Runs the RFET across ALL risk factors in an SDR transaction log.

    Returns a summary table showing each risk factor's MODELABLE/NMRF status,
    total RPOs, and the rule path used for classification.

    Args:
        sdr_csv_path: Path to the SDR transaction log CSV file.
    """
    try:
        sdr_df = ingest_sdr(sdr_csv_path)
        obs_matrix = build_observation_matrix(sdr_df)
        results_df = run_rfet_batch(obs_matrix)

        n_modelable = int((results_df["status"] == "MODELABLE").sum())
        n_nmrf = int((results_df["status"] == "NMRF").sum())

        summary = {
            "total_risk_factors": len(results_df),
            "modelable": n_modelable,
            "nmrf": n_nmrf,
            "modelable_pct": round(100 * n_modelable / len(results_df), 1),
            "results": results_df.to_dict(orient="records"),
        }
        return json.dumps(summary)
    except Exception as e:
        return json.dumps({"error": str(e)})


# ---------------------------------------------------------------------------
# Tool 2: PLAT — P&L Attribution Test
# ---------------------------------------------------------------------------
def run_plat_for_desk(desk_id: str, hpl_csv_path: str, rtpl_csv_path: str) -> str:
    """Runs the FRTB P&L Attribution Test (PLAT) for a trading desk.

    Reads HPL (Hypothetical P&L) and RTPL (Risk-Theoretical P&L) arrays from
    the provided CSV files, computes Spearman ρ and KS distance, and returns
    GREEN / AMBER / RED status under BCBS d457 thresholds.

    Each CSV must contain a single column of daily P&L values (one per row).

    Args:
        desk_id: Human-readable identifier for the trading desk.
        hpl_csv_path: Path to the HPL CSV file (single column of P&L values).
        rtpl_csv_path: Path to the RTPL CSV file (single column of P&L values).
    """
    try:
        hpl = pd.read_csv(hpl_csv_path, header=None).iloc[:, 0].values.astype(float)
        rtpl = pd.read_csv(rtpl_csv_path, header=None).iloc[:, 0].values.astype(float)

        result: PLATResult = run_plat(hpl, rtpl, desk_id=desk_id)
        return json.dumps(
            {
                "desk_id": result.desk_id,
                "status": result.status,
                "spearman_rho": result.spearman_rho,
                "ks_distance": result.ks_distance,
                "details": result.details,
            }
        )
    except Exception as e:
        return json.dumps({"error": str(e)})


def run_plat_inline(
    desk_id: str,
    hpl_values: str,
    rtpl_values: str,
) -> str:
    """Runs the PLAT on inline P&L arrays (comma-separated strings).

    Useful for quick ad-hoc tests without needing CSV files.

    Args:
        desk_id: Human-readable identifier for the trading desk.
        hpl_values: Comma-separated HPL values, e.g. "1.2,0.5,-0.3,..."
        rtpl_values: Comma-separated RTPL values, e.g. "1.1,0.6,-0.2,..."
    """
    try:
        hpl = np.array([float(x.strip()) for x in hpl_values.split(",")])
        rtpl = np.array([float(x.strip()) for x in rtpl_values.split(",")])

        result: PLATResult = run_plat(hpl, rtpl, desk_id=desk_id)
        return json.dumps(
            {
                "desk_id": result.desk_id,
                "status": result.status,
                "spearman_rho": result.spearman_rho,
                "ks_distance": result.ks_distance,
                "details": result.details,
            }
        )
    except Exception as e:
        return json.dumps({"error": str(e)})


# ---------------------------------------------------------------------------
# Agent configuration and REPL
# ---------------------------------------------------------------------------
ALL_TOOLS = [
    run_rfet_for_risk_factor,
    run_rfet_batch_audit,
    run_plat_for_desk,
    run_plat_inline,
]

SAVE_DIR = Path("./agent_state")


async def run_agent_repl() -> None:
    """Start an interactive REPL with the persistent Hermes FRTB Agent."""
    try:
        from google.antigravity import Agent, LocalAgentConfig
    except ImportError:
        print(
            "ERROR: google-antigravity is not installed.\n"
            "Install it with: pip install google-antigravity\n"
            "Then set GEMINI_API_KEY in your environment."
        )
        sys.exit(1)

    SAVE_DIR.mkdir(parents=True, exist_ok=True)

    # Check for an existing conversation to resume
    conv_file = SAVE_DIR / ".conversation_id"
    conversation_id = None
    if conv_file.exists():
        conversation_id = conv_file.read_text().strip()
        print(f"Resuming conversation: {conversation_id}")

    config_kwargs = {
        "tools": ALL_TOOLS,
        "system_instructions": HERMES_SYSTEM_PROMPT,
        "save_dir": str(SAVE_DIR),
    }
    if conversation_id:
        config_kwargs["conversation_id"] = conversation_id

    config = LocalAgentConfig(**config_kwargs)

    print("=" * 60)
    print("FRTB Risk Auditor — Hermes Agent")
    print("=" * 60)
    print("Type your queries below. Type 'quit' or 'exit' to end.\n")

    async with Agent(config) as agent:
        # Persist the conversation ID for future sessions
        conv_file.write_text(agent.conversation_id)

        while True:
            try:
                user_input = input("You: ").strip()
            except (EOFError, KeyboardInterrupt):
                print("\nGoodbye!")
                break

            if user_input.lower() in ("quit", "exit", "q"):
                print("Goodbye!")
                break

            if not user_input:
                continue

            response = await agent.chat(user_input)
            print("Agent: ", end="")
            async for chunk in response:
                print(chunk, end="", flush=True)
            print("\n")


# ---------------------------------------------------------------------------
# Entrypoint
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    asyncio.run(run_agent_repl())
