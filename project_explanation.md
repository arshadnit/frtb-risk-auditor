# FRTB Autonomous Risk Auditor — Complete Project Explanation

---

## 1. What the Project Is About

### The Regulatory Problem

After the 2008 financial crisis, the Basel Committee on Banking Supervision (BCBS) concluded that banks' internal market risk models dramatically underestimated tail risk. The **Fundamental Review of the Trading Book (FRTB)**, finalised in BCBS d457 (January 2019), is the global overhaul that replaces the legacy Value-at-Risk framework with a much stricter regime.

Under FRTB, every bank running an **Internal Models Approach (IMA)** for market risk capital must pass **two regulatory gate tests** for each trading desk:

```
                    ┌─────────────────────────┐
                    │   Trading Desk wants     │
                    │   to use IMA (cheaper    │
                    │   capital treatment)     │
                    └────────────┬────────────┘
                                 │
                    ┌────────────▼────────────┐
                    │     GATE 1: RFET        │
                    │  "Are your risk factors  │
                    │   observable in the      │
                    │   market?"               │
                    └────────────┬────────────┘
                                 │
               ┌─────────────────┼─────────────────┐
               │ PASS                               │ FAIL
               │ (MODELABLE)                        │ (NMRF)
               │                                    │
               ▼                                    ▼
    Factor enters ES               Factor gets punitive
    calculation (cheaper)          stress capital add-on
                                   (3–5× more expensive)
                                 │
                    ┌────────────▼────────────┐
                    │     GATE 2: PLAT        │
                    │  "Does your risk model   │
                    │   match the front-office │
                    │   pricing model?"        │
                    └────────────┬────────────┘
                                 │
          ┌──────────────────────┼──────────────────────┐
          │ GREEN               │ AMBER                 │ RED
          │                     │                       │
          ▼                     ▼                       ▼
    Desk stays on          Desk stays on           Desk ejected
    IMA, no surcharge      IMA + capital           to Standardised
                           surcharge               Approach (12 months)
```

**Failing these tests costs banks hundreds of millions in extra capital.** This project automates both tests.

### What This Solution Is

This project is an **autonomous regulatory risk auditor** — a Python system that:

1. **Ingests** portfolio and market data (CRIF files, SDR transaction logs, Treasury yields)
2. **Runs** the two FRTB gate tests (RFET and PLAT) using vectorised Pandas/NumPy
3. **Exposes** these tests as callable tools for a persistent AI agent (Google Antigravity Hermes)

The agent can then be asked natural language questions like:
> *"Run the RFET for USD_SOFR_5Y"*
> *"Is the IR Swaps desk passing PLAT?"*

...and it will execute the actual regulatory calculations and return audit-grade results.

---

## 2. The Data Pipeline — What Flows Where

```
┌─────────────────────────────────────────────────────────────────────┐
│                        DATA PIPELINE                                │
│                                                                     │
│  ┌───────────────┐   ┌───────────────┐   ┌───────────────────────┐ │
│  │ CRIF CSV      │   │ SDR CSV       │   │ Treasury Yields CSV   │ │
│  │               │   │               │   │                       │ │
│  │ TradeID       │   │ Date          │   │ Date                  │ │
│  │ Risk_Factor   │   │ Risk_Factor   │   │ 1M, 3M, 6M, 1Y,     │ │
│  │ Tenor         │   │ Price         │   │ 2Y, 5Y, 10Y, 30Y     │ │
│  │ Notional      │   │ Volume        │   │                       │ │
│  └──────┬────────┘   └──────┬────────┘   └──────────┬────────────┘ │
│         │                   │                       │              │
│         ▼                   ▼                       ▼              │
│  ┌──────────────┐   ┌──────────────┐   ┌────────────────────────┐ │
│  │ crif_parser   │   │ sdr_ingestor │   │ yield_curve            │ │
│  │ parse_crif()  │   │ ingest_sdr() │   │ load_yield_curve()     │ │
│  └──────┬────────┘   │              │   └────────────────────────┘ │
│         │            │ build_       │                              │
│         │            │ observation_ │                              │
│         │            │ matrix()     │                              │
│         │            └──────┬───────┘                              │
│         │                   │                                      │
│         ▼                   ▼                                      │
│  Portfolio              Observation                                │
│  DataFrame              Matrix                                     │
│  (who trades what)      (date × risk_factor)                       │
│                         1 = observed, 0 = not                      │
│                                │                                   │
│                    ┌───────────┴───────────┐                       │
│                    │                       │                       │
│                    ▼                       ▼                       │
│             ┌──────────┐           ┌──────────┐                   │
│             │   RFET   │           │   PLAT   │                   │
│             │  Engine  │           │  Engine  │                   │
│             └──────────┘           └──────────┘                   │
└─────────────────────────────────────────────────────────────────────┘
```

### Source Files in Detail

#### [`crif_parser.py`](file:///Users/arshadahmed/Desktop/frtb-agent-workspace/frtb_auditor/pipeline/crif_parser.py)

**What it does**: Parses an ISDA CRIF (Common Risk Interchange Format) CSV — the industry-standard format for exchanging initial margin sensitivities.

**Why it matters**: The CRIF tells us *what risk factors exist in the portfolio*. Without knowing what factors the bank is exposed to, you can't test whether those factors have enough market data.

**Key implementation details**:
- Column validation: rejects files missing `TradeID`, `Risk_Factor`, `Tenor`, or `Notional`
- Type coercion: forces `Notional` to `float64` (catches malformed numbers)
- Whitespace stripping: prevents `" USD_SOFR_5Y"` ≠ `"USD_SOFR_5Y"` bugs

#### [`sdr_ingestor.py`](file:///Users/arshadahmed/Desktop/frtb-agent-workspace/frtb_auditor/pipeline/sdr_ingestor.py)

**What it does**: Ingests Swap Data Repository (SDR) transaction logs and pivots them into an observation matrix.

**Why it matters**: This is the *input* to the RFET. The observation matrix is a `(date × risk_factor)` boolean grid: `1` means at least one real trade was observed for that factor on that day, `0` means silence.

**Key implementation details**:
- `build_observation_matrix()` reindexes to a **full calendar-day range** (including weekends/holidays as zeros). This is critical because `rolling('365D')` and `rolling('90D')` operate on calendar time — if you only have business days in the index, the windows would be wrong.
- The pivot uses `groupby().size().unstack()` — fully vectorised, no row loops.

#### [`yield_curve.py`](file:///Users/arshadahmed/Desktop/frtb-agent-workspace/frtb_auditor/pipeline/yield_curve.py)

**What it does**: Loads 250+ days of US Treasury yield curve data across 8 tenors (1M → 30Y).

**Why it matters**: The yield curve is used to construct the **Hypothetical P&L** — the portfolio's mark-to-market P&L from actual market moves. Treasury yields drive the IR risk factors that the PLAT compares.

**Key implementation details**:
- Forward-fills weekends/holidays (`.ffill()`) — markets don't move on non-business days, so the previous close carries forward.

#### [`generate_synthetic_data.py`](file:///Users/arshadahmed/Desktop/frtb-agent-workspace/scripts/generate_synthetic_data.py)

**What it does**: Generates all three CSV files with controlled randomness using fully vectorised NumPy.

**Key design choice**: The observation probabilities are deliberately tuned:
- 35 risk factors get observation probability 0.45–0.65 → they'll have ~110–165 RPOs → **MODELABLE**
- 15 risk factors get observation probability 0.04–0.12 → they'll have ~8–30 RPOs → **NMRF**

This creates a realistic portfolio where ~30% of factors fail RFET — exactly the kind of distribution a recruiter-reviewer would expect to see in a real bank's FRTB implementation.

---

## 3. RFET Module — The Liquidity Gate

### [`rfet_engine.py`](file:///Users/arshadahmed/Desktop/frtb-agent-workspace/frtb_auditor/rfet/rfet_engine.py)

#### The Regulatory Question

> "Does this risk factor have enough real trading activity to be statistically modelled?"

If a risk factor (e.g. the 30-year USD SOFR swap rate) isn't actively traded, then there isn't enough data to build a reliable statistical model of its behaviour. The regulator forces such factors into a **stress scenario capital add-on** (NMRF treatment) which is 3–5× more expensive.

#### The Two Rules

| Rule | Condition | Intuition |
|------|-----------|-----------|
| **Rule A** | ≥ 100 Real Price Observations in any 365-calendar-day window | "Is there enough total volume?" — 100 observations over a year means roughly one every 2.5 business days |
| **Rule B** | ≥ 24 RPOs AND no 90-calendar-day sub-period drops below 4 | "Is the liquidity consistent?" — even if there aren't 100, at least there's no 3-month desert |

A factor is **MODELABLE** if *either* rule passes. Otherwise it's an **NMRF**.

#### Implementation Detail: Calendar-Day Rolling Windows

```python
rolling_365 = obs.rolling("365D").sum()   # Rule A
rolling_90  = obs.rolling("90D").sum()    # Rule B sub-window check
```

Why `'365D'` and not `rolling(252)` (252 trading days)?

The BCBS regulatory text says "12 months" and "90 days" in **calendar time**, not trading time. Using integer-based windows on a business-day-only index would silently compress the window and potentially pass factors that should fail. By reindexing the observation matrix to full calendar days (in the SDR ingestor) and using `'365D'`/`'90D'`, we align exactly with the regulatory definition.

#### The Ramp-Up Fix

There's a subtle edge case: at the very start of the time series, `rolling('90D')` hasn't accumulated a full 90 days yet. On day 1, the "90-day window" is just 1 day — and it will show 0 or 1 observations, which looks like a Rule B failure even for a well-observed factor.

The fix:
```python
mature_start = max(cutoff_date, obs.index.min()) + pd.Timedelta(days=89)
rolling_90_mature = rolling_90.loc[rolling_90.index >= mature_start]
```

We only evaluate 90-day windows that have had at least 89 prior days to fill up. This is the correct regulatory interpretation — you can only evaluate a "90-day sub-period" that actually spans 90 days.

---

## 4. PLAT Module — The Model Quality Gate

### [`plat_engine.py`](file:///Users/arshadahmed/Desktop/frtb-agent-workspace/frtb_auditor/plat/plat_engine.py)

#### The Regulatory Question

> "Does the trading desk's risk model capture the same risk drivers as the front-office pricing model?"

#### HPL vs. RTPL — What Are They?

Imagine a desk holds an interest rate swap. At end-of-day:

- **Hypothetical P&L (HPL)**: Re-price the swap using *actual* end-of-day market data (curves, vols). This is the "true" daily P&L from market moves, with no intra-day trading.
- **Risk-Theoretical P&L (RTPL)**: Take the risk model's sensitivities (delta, gamma, vega) and multiply them by the same market moves. This is what the *risk model predicts* the P&L should be.

If HPL ≈ RTPL, the risk model is well-specified. If they diverge, the model is missing risk factors, has wrong Greeks, or has miscalibrated surfaces — **model risk**.

#### The Two Metrics

| Metric | What It Measures | Computation |
|--------|-----------------|-------------|
| **Spearman ρ** | Rank correlation — do HPL and RTPL *move in the same direction* on the same days? | `scipy.stats.spearmanr(hpl, rtpl)` |
| **KS distance** | Distributional similarity — do HPL and RTPL come from the *same statistical distribution*? | `scipy.stats.ks_2samp(hpl, rtpl).statistic` |

> [!IMPORTANT]
> We use `ks_2samp.statistic` (the KS **distance** — supremum of the absolute CDF difference), NOT the p-value. This matches the BCBS d457 quantitative threshold approach.

#### Traffic-Light Classification

```python
def _classify(spearman_rho, ks_distance):
    # RED: any single breach is sufficient
    if spearman_rho < 0.70 or ks_distance > 0.12:
        return "RED"
    # GREEN: both criteria must be jointly satisfied
    if spearman_rho >= 0.80 and ks_distance < 0.09:
        return "GREEN"
    # Everything else
    return "AMBER"
```

The evaluation order matters:
1. **RED first** — a single breach in *either* metric is enough to eject the desk. This is a disjunction (`OR`).
2. **GREEN second** — *both* metrics must be in the green zone. This is a conjunction (`AND`).
3. **AMBER** — everything that's not red and not green.

---

## 5. Hermes Agent Tool Binding — The Agentic Layer

### [`hermes_frtb_skill.py`](file:///Users/arshadahmed/Desktop/frtb-agent-workspace/frtb_auditor/agent/hermes_frtb_skill.py)

#### What This File Does

This is the **glue** between the regulatory engines and the AI agent. It:

1. **Wraps** the RFET and PLAT engines in tool functions that the AGY agent can call
2. **Handles** file I/O, error handling, and JSON serialisation
3. **Configures** the Hermes Agent with a domain-specific system prompt
4. **Provides** a persistent terminal REPL for interactive auditing

#### The Four Tools

```
┌─────────────────────────────────────────────────────────────┐
│                    Hermes Agent                              │
│                                                              │
│  "Run the RFET for USD_SOFR_5Y"                             │
│         │                                                    │
│         ▼                                                    │
│  ┌─────────────────────────┐  ┌─────────────────────────┐  │
│  │ run_rfet_for_risk_factor│  │ run_rfet_batch_audit    │  │
│  │                         │  │                         │  │
│  │ Single factor RFET.     │  │ All factors at once.    │  │
│  │ Returns JSON with       │  │ Returns summary with    │  │
│  │ status, RPO count,      │  │ modelable %, per-factor │  │
│  │ rule path, details.     │  │ breakdown.              │  │
│  └─────────────────────────┘  └─────────────────────────┘  │
│                                                              │
│  ┌─────────────────────────┐  ┌─────────────────────────┐  │
│  │ run_plat_for_desk       │  │ run_plat_inline         │  │
│  │                         │  │                         │  │
│  │ PLAT from CSV files.    │  │ PLAT from comma-        │  │
│  │ Reads HPL and RTPL      │  │ separated strings.      │  │
│  │ arrays from disk.       │  │ Quick ad-hoc tests.     │  │
│  └─────────────────────────┘  └─────────────────────────┘  │
└─────────────────────────────────────────────────────────────┘
```

#### How AGY Tool Binding Works

The Google Antigravity SDK uses a simple convention: **any Python function with a docstring and type hints becomes a tool**.

```python
def run_rfet_for_risk_factor(risk_factor_id: str, sdr_csv_path: str) -> str:
    """Runs the FRTB Risk Factor Eligibility Test (RFET)..."""
    ...
```

The agent reads the function name, docstring, and parameter types to understand:
- **When** to call it (user asks about RFET)
- **What arguments** to extract from the conversation
- **What the return** means (JSON string it can interpret)

These functions are passed to `LocalAgentConfig(tools=[...])` and the agent automatically gains the ability to invoke them.

#### Persistence

```python
config = LocalAgentConfig(
    tools=ALL_TOOLS,
    system_instructions=HERMES_SYSTEM_PROMPT,
    save_dir="./agent_state/",  # conversation history persists here
)
```

The `save_dir` means the agent remembers previous audit conversations. A risk officer could:
1. Monday: "Run RFET batch on our portfolio" → sees 14 NMRFs
2. Tuesday: "Which of those 14 NMRFs were closest to passing?" → agent has context from Monday

#### System Prompt

The system prompt at the top of the file shapes the agent's persona as a **senior FRTB Risk Auditor**. It instructs the agent to:
- Use regulatory terminology correctly
- Cite specific threshold values when justifying pass/fail
- Frame results in language suitable for a Model Risk Committee report

---

## 6. End-to-End Data Flow

Here's what happens when someone asks the agent "Run the RFET for USD_SOFR_5Y":

```
User: "Run the RFET for USD_SOFR_5Y using data/sdr_transactions.csv"
  │
  ▼
Hermes Agent (LLM) parses intent → calls run_rfet_for_risk_factor()
  │
  ▼
run_rfet_for_risk_factor("USD_SOFR_5Y", "data/sdr_transactions.csv")
  │
  ├── ingest_sdr("data/sdr_transactions.csv")
  │     └── pd.read_csv → clean DataFrame (5,198 rows)
  │
  ├── build_observation_matrix(sdr_df)
  │     └── groupby → pivot → reindex to full calendar days
  │         Result: (365 × 50) boolean matrix
  │
  ├── obs_matrix["USD_SOFR_5Y"]
  │     └── Extract single column → pd.Series with DatetimeIndex
  │
  ├── run_rfet(series, "USD_SOFR_5Y")
  │     ├── rolling('365D').sum() → max = 149 (≥ 100 → Rule A passes)
  │     ├── rolling('90D').sum()  → min = 27 (≥ 4 → Rule B also passes)
  │     └── Returns RFETResult(status="MODELABLE", test_path="RULE_A", ...)
  │
  └── json.dumps(result) → returns to agent
  │
  ▼
Agent formats response:
  "USD_SOFR_5Y is MODELABLE via Rule A with 149 RPOs in the
   best 365-day window. The minimum 90-day sub-window contains
   27 observations, well above the Rule B threshold of 4."
```

---

## 7. Why This Architecture — Recruiter Talking Points

### For a Quant Risk Role

> "I implemented the two highest-impact binary tests in FRTB capital calculation. The RFET determines whether a risk factor gets the cheap IMA treatment or the expensive NMRF stress add-on — a classification that can move hundreds of millions in capital. The PLAT determines whether an entire trading desk gets ejected from IMA. I used calendar-day rolling windows (`'365D'`, `'90D'`) because the regulatory text specifies calendar time, not trading time — a common implementation mistake in production systems."

### For a Risk Technology Role

> "The pipeline is designed like a PyTorch data loader — fully vectorised with NumPy/Pandas, no Python-level row loops. The observation matrix is built via `groupby().unstack()` and reindexed to full calendar days so that Pandas' time-aware `rolling()` works correctly. The agentic layer uses Google Antigravity's function-as-tool pattern, where any typed Python function with a docstring becomes an LLM-callable skill. The agent persists conversation state across sessions via `save_dir`, which is essential for multi-day audit workflows."

### For a Quant Developer Role

> "Key technical decisions: (1) `ks_2samp.statistic` for the KS *distance* rather than p-value — matching BCBS d457's quantitative threshold design. (2) The RFET's 90-day rolling window skips the first 89 days of ramp-up to avoid false NMRF classifications from partially-filled windows. (3) The synthetic data generator is seeded (`rng(42)`) and deliberately creates ~30% NMRFs to stress-test edge cases near the Rule A boundary."

---

## 8. Module Dependency Graph

```
frtb_auditor/
├── pipeline/                        ← LAYER 1: Data ingestion (no internal deps)
│   ├── crif_parser.py              Depends on: pandas
│   ├── sdr_ingestor.py             Depends on: pandas
│   └── yield_curve.py              Depends on: pandas
│
├── rfet/                            ← LAYER 2: Analytics (depends on pipeline)
│   └── rfet_engine.py              Depends on: pandas
│                                    Input: observation matrix from sdr_ingestor
│
├── plat/                            ← LAYER 2: Analytics (no pipeline dep)
│   └── plat_engine.py              Depends on: numpy, scipy
│                                    Input: raw HPL/RTPL arrays
│
└── agent/                           ← LAYER 3: Orchestration (depends on everything)
    └── hermes_frtb_skill.py        Depends on: pipeline, rfet, plat
                                     Depends on: google-antigravity (optional)
```

The layers are cleanly separated:
- **Layer 1** (pipeline) has zero internal dependencies — each parser is self-contained
- **Layer 2** (rfet, plat) can be used independently of each other
- **Layer 3** (agent) orchestrates everything but the underlying engines work perfectly without it
