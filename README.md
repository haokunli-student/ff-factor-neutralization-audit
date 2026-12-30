# FF Factor Neutralization Audit

A reproducible 48–72h public equity factor replication, neutralization, volatility-targeting, and rolling out-of-sample (OOS) drawdown audit pipeline.

## Scope & Guardrails
- **Data sourcing**: Uses public factor/return datasets (e.g., Ken French Data Library); raw data and caches are excluded via `.gitignore`.
- **Leakage discipline**: Explicit train/validation/OOS splits with embargo windows; no in-sample tuning claims.
- **Cost & turnover realism**: Evaluates transaction-cost sensitivity (e.g., 5 / 10 / 20 bps) and sub-period stability.

## Planned Structure
- `src/data_fetch.py`: Download and validate public factor/industry series.
- `src/strategy.py`: Baseline momentum/factor signal, neutralization, and volatility targeting.
- `src/backtest.py`: Rolling OOS evaluation, Sharpe, MaxDD, turnover, and cost stress tests.
- `src/report.py`: Generate `reports/metrics.json` and summary markdown.
- `reports/TEMPLATE_REPORT.md`: Audit report template (separating OOS metrics, cost sensitivity, and limitations).

## Quickstart (Planned)
```bash
pip install -r requirements.txt
python -m src.data_fetch
python -m src.backtest --cost-bps 0 5 10 20
python -m src.report
```

## Disclaimer
Research and educational replication only; not investment advice.
