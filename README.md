# FF Factor Neutralization Audit

[![CI](https://github.com/haokunli-student/ff-factor-neutralization-audit/actions/workflows/ci.yml/badge.svg)](https://github.com/haokunli-student/ff-factor-neutralization-audit/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

A reproducible, leakage-audited quantitative research pipeline evaluating **Fama-French 5-Factor (FF5) neutralization** and **volatility targeting** on cross-sectional 12-1 U.S. industry momentum over **51+ years of embargoed rolling out-of-sample (OOS) data** (1975–2026, Ken French Data Library).

![Rolling OOS Cumulative Wealth, Drawdown & Cost Decay](assets/oos_audit_summary.png)

## Key OOS Results (1975-09 to 2026-10)

Common evaluated OOS window: **614 months / 51.17 years** across **54 rolling walk-forward folds** (`train=120m`, `embargo_periods=1m`, `test=12m`), comparing dollar-neutral unit-gross portfolios on identical dates.

| Variant | FF5 `sum(\|β\|)` | HAC Alpha t-stat (0 bps) | Ann. 1-Way TO | Sharpe (0 bps) | Sharpe (10 bps) | Sharpe (20 bps) | MaxDD (0 bps) | MaxDD (10 bps) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Baseline** | 0.498 | 3.69 | 242.1% | 0.459 | 0.396 | 0.334 | -29.01% | -29.42% |
| **Neutralized (FF5)** | 0.256 | 3.88 | 263.5% | 0.388 | 0.289 | 0.190 | -20.69% | -21.32% |
| **Vol-Targeted (10%)** | 0.437 | 3.79 | 478.3% | 0.402 | 0.303 | 0.204 | -31.82% | -32.69% |

- **Neutralization works ex-ante and cuts risk ex-post**: Ex-ante standardized FF5 residuals stay `< 1e-14` (`embargo_ok=True`), realized `sum(|β|)` drops nearly in half (`0.498 -> 0.256`), annualized volatility falls `7.81% -> 5.33%`, MaxDD narrows `-29.01% -> -20.69%`, and 1H→2H Sharpe holds steady (`0.411 -> 0.380` vs. Baseline `0.605 -> 0.345`).
- **Volatility targeting trades cost drag for return scale**: Scaling weights to `10%` target vol (`avg 1.82x` leverage, capped at `2.0x`) lifts realized vol to `9.67%` and gross Sharpe to `0.402`, but raises 1-way turnover to `478.3%/yr`, eroding net Sharpe at `10–20 bps`.
- Full breakdown (FF5 factor betas, best-year-excluded checks, half-sample splits, and limitations): **[`reports/audit_report.md`](reports/audit_report.md)**.

## Repository Structure

```text
├── src/
│   ├── data_fetch.py      # Ken French FF5 + 49 VW Industries download, sentinel & schema validation
│   ├── strategy.py        # 12-1 lagged momentum, FF5 orthogonal neutralization, lagged vol targeting
│   ├── backtest.py        # Embargoed rolling OOS engine, drifted turnover, cost stress & HAC FF5 OLS
│   ├── report.py          # Generates reports/audit_report.md from local reports/metrics.json
│   └── plot_summary.py    # Generates assets/oos_audit_summary.png (cross-checked vs. metrics.json)
├── tests/
│   └── test_invariants.py # Anti-leakage lag mutation, neutrality orthogonality & embargo tests
├── reports/
│   ├── audit_report.md    # Measured OOS audit report & limitations
│   └── TEMPLATE_REPORT.md # Original audit template
└── assets/
    └── oos_audit_summary.png
```

## Quickstart & Verification

```bash
python -m venv .venv
# Windows PowerShell (use .venv/bin/python on macOS/Linux)
.\.venv\Scripts\python.exe -m pip install -r requirements.txt

# 1. Fetch & validate Ken French data into local data/ (git-ignored)
.\.venv\Scripts\python.exe -m src.data_fetch

# 2. Run rolling OOS backtest across 0 / 5 / 10 / 20 bps with 1-month embargo
.\.venv\Scripts\python.exe -m src.backtest --cost-bps 0 5 10 20 --embargo-periods 1

# 3. Generate audit report & summary figure
.\.venv\Scripts\python.exe -m src.report
.\.venv\Scripts\python.exe -m src.plot_summary

# 4. Run invariant unit tests (stdlib unittest; pytest-compatible)
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

## Guardrails & Disclaimer

- Raw market data (`data/`), virtualenvs (`.venv/`), and local JSON dumps (`reports/metrics.json`) are excluded via `.gitignore`.
- Research and educational replication only; not investment advice.
