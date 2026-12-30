# FF Factor Neutralization Audit Report

## 1. Sample, Data Validation & Split Discipline

- **Data source**: Ken French Data Library (Dartmouth Tuck) (fetched `2026-12-30T04:40:09+00:00`).
- **Aligned full sample**: `1963-07-31` to `2026-10-31` (760 monthly observations, 49 value-weighted industry portfolios).
- **Missingness**: FF5 `0/4560` (0.0000%, raw sentinels=0); 49 Industries VW `96/37240` (0.2578%, raw sentinels=2868).
- **Rolling OOS walk-forward**: `54` folds, rolling train=`120` mo, `embargo_periods=1` mo, test block=`12` mo.
  - First fold: train `1963-07-31`–`1973-06-30`, embargo `1973-07-31`–`1973-07-31`, test `1973-08-31`–`1974-07-31`.
  - Last fold: train `2016-07-31`–`2026-06-30`, embargo `2026-07-31`–`2026-07-31`, test `2026-08-31`–`2026-10-31`.
- **Common evaluated OOS window** (aligned after `36`-mo lagged vol warm-up): `1975-09-30` to `2026-10-31` (614 months / 51.17 years).
- **Lag & anti-leakage contract**:
  - Signal (12-1 momentum): `months [t-12, ..., t-2] via shift(2)`.
  - Factor betas: `trailing 60 months ending at t_fold_start - 1 - 1`.
  - Vol-target scaling: `trailing 36 months via shift(2)`.
  - Asset eligibility (`>= 90%` coverage) determined strictly on each fold's training window.
- **Numerical audit checks**: `embargo_ok=True`, max `|sum(w)|` Neutralized=`3.04e-15`, max ex-ante standardized FF5 residual `|z_beta^T w|`=`8.10e-15`, Vol-Target scale range=`[1.04, 2.00]` (avg `1.82x`).

## 2. Portfolio Variants

- **Baseline**: Cross-sectional z-score of 12-1 industry excess return momentum, dollar-neutral (`sum(w)=0`), unit gross leverage (`sum(|w|)=1.0`).
- **Neutralized**: Baseline projected onto the orthogonal complement of `[1, trailing FF5 betas]` (estimated strictly inside the embargoed training window), rescaled to unit gross leverage (`sum(|w|)=1.0`).
- **Vol-Targeted**: Neutralized weights scaled by lagged realized volatility (`lookback=36` mo, `shift=2`, `target_vol=10%`, `max_leverage=2.0x`). Scale shifts are applied to **weights**, so leverage adjustments incur realistic turnover and transaction costs.

## 3. Transaction-Cost Stress Test (Common OOS Window)

Turnover convention: `one_way = 0.5 * sum(|w_t - w_drifted_{t-1}|); cost = 2 * one_way * (bps / 10000)`. Annualized one-way turnover excludes only the initial formation trade (`t=0`).

| Variant | Cost (bps) | Ann. Return | CAGR | Ann. Vol | Sharpe | MaxDD | Ann. 1-Way TO |
|---|---:|---:|---:|---:|---:|---:|---:|
| Baseline | 0 | 3.58% | 3.33% | 7.81% | 0.459 | -29.01% | 242.1% |
| Baseline | 5 | 3.34% | 3.08% | 7.81% | 0.427 | -29.22% | 242.1% |
| Baseline | 10 | 3.10% | 2.83% | 7.82% | 0.396 | -29.42% | 242.1% |
| Baseline | 20 | 2.61% | 2.33% | 7.82% | 0.334 | -29.82% | 242.1% |
| Neutralized | 0 | 2.07% | 1.94% | 5.33% | 0.388 | -20.69% | 263.5% |
| Neutralized | 5 | 1.80% | 1.67% | 5.34% | 0.338 | -21.00% | 263.5% |
| Neutralized | 10 | 1.54% | 1.41% | 5.34% | 0.289 | -21.32% | 263.5% |
| Neutralized | 20 | 1.01% | 0.87% | 5.34% | 0.190 | -21.94% | 263.5% |
| Vol-Targeted | 0 | 3.89% | 3.48% | 9.67% | 0.402 | -31.82% | 478.3% |
| Vol-Targeted | 5 | 3.41% | 2.98% | 9.67% | 0.353 | -32.26% | 478.3% |
| Vol-Targeted | 10 | 2.93% | 2.49% | 9.68% | 0.303 | -32.69% | 478.3% |
| Vol-Targeted | 20 | 1.98% | 1.52% | 9.68% | 0.204 | -36.64% | 478.3% |

## 4. Ex-Post FF5 Factor Exposure Audit (Gross / 0 bps)

OLS regression of realized monthly OOS returns on FF5 factors (`Mkt-RF, SMB, HML, RMW, CMA`) with Newey-West HAC standard errors (`max_lags=4`).

| Variant | Ann. Alpha | Alpha t (HAC) | R² | β Mkt-RF | β SMB | β HML | β RMW | β CMA |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Baseline | +4.06% | 3.69 | 0.070 | -0.029 | 0.024 | -0.253 | -0.005 | 0.187 |
| Neutralized | +2.71% | 3.88 | 0.084 | -0.017 | -0.030 | -0.158 | -0.014 | 0.037 |
| Vol-Targeted | +4.88% | 3.79 | 0.079 | -0.013 | -0.064 | -0.275 | -0.022 | 0.065 |

## 5. Sub-Period Robustness

### Best-Year-Excluded Check

| Variant | Best Year (Ret) | Worst Year (Ret) | Excl. Best (0 bps) Sharpe | Excl. Best (0 bps) AnnRet | Excl. Best (0 bps) MaxDD | Excl. Best (10 bps) Sharpe |
|---|---|---|---:|---:|---:|---:|
| Baseline | 2022 (+25.6%) | 2016 (-15.0%) | 0.412 | 3.19% | -29.01% | 0.349 |
| Neutralized | 2020 (+21.5%) | 2016 (-13.2%) | 0.327 | 1.71% | -20.69% | 0.226 |
| Vol-Targeted | 2020 (+45.8%) | 2016 (-22.4%) | 0.337 | 3.19% | -32.74% | 0.236 |

### Half-Sample Split (0 bps)

| Variant | First Half Range | 1H Sharpe | 1H MaxDD | Second Half Range | 2H Sharpe | 2H MaxDD |
|---|---|---:|---:|---|---:|---:|
| Baseline | `1975-09-30`–`2001-03-31` | 0.605 | -17.59% | `2001-04-30`–`2026-10-31` | 0.345 | -29.01% |
| Neutralized | `1975-09-30`–`2001-03-31` | 0.411 | -14.76% | `2001-04-30`–`2026-10-31` | 0.380 | -20.69% |
| Vol-Targeted | `1975-09-30`–`2001-03-31` | 0.412 | -27.92% | `2001-04-30`–`2026-10-31` | 0.400 | -31.82% |

## 6. Key Findings

- **Factor neutralization effectiveness**: Sum of absolute ex-post FF5 betas `sum(|β|)` drops from `0.498` (Baseline) to `0.256` (Neutralized), annualized vol falls from `7.81%` to `5.33%`, MaxDD narrows from `-29.01%` to `-20.69%`, and HAC alpha t-stat moves from `3.69` to `3.88` (ex-post FF5 `R²` shifts slightly upward from `0.070` to `0.084` because total variance shrinks faster than lagged-beta estimation residual).
- **Risk-adjusted trade-off (0 bps -> 10 bps -> 20 bps)**: Baseline Sharpe `0.459` -> `0.396` -> `0.334`; Neutralized Sharpe `0.388` -> `0.289` -> `0.190`; Vol-Targeted Sharpe `0.402` -> `0.303` -> `0.204` (Vol-Targeted scales avg gross leverage to `1.82x` to realize `9.67%` vs `10%` target vol; HAC alpha t-stat is `3.79` vs `3.88` for Neutralized).
- **Turnover & cost drag**: Annualized 1-way turnover is `242.1%` (Baseline), `263.5%` (Neutralized), and `478.3%` (Vol-Targeted, reflecting leverage rebalancing on top of factor neutrality).
- **Sub-period stability**: Across halves, Baseline Sharpe moves `0.605` -> `0.345`, whereas Neutralized holds steadier (`0.411` -> `0.380`). Excluding each variant's best calendar year lowers 0 bps Sharpe modestly rather than collapsing it, though post-2001 drawdowns are deeper for all variants.
- **Beta estimation lag & regime shift**: Ex-ante orthogonality is exact (`< 1e-12`) against training-window FF5 betas, while realized ex-post betas remain small but non-zero (notably residual `HML` loading) because industry factor loadings drift across regimes.

## 7. Limitations & Assumptions

- **Retrospective industry definitions & data revisions**: Ken French industry portfolios retroactively map CRSP/Compustat securities into 49 SIC-based groups and undergo historical database revisions; this creates mild classification/revision effects that cannot be fully eliminated without vintage point-in-time snapshots.
- **Industry-level proxy vs. single-stock execution**: Portfolios are value-weighted industry indices, not investable ETFs/single stocks. Single-stock momentum carries higher idiosyncratic volatility, borrow constraints, and market impact.
- **Linear transaction-cost model & omitted frictions**: Costs are modeled symmetrically in bps per dollar traded (`2 * one_way_turnover * bps`). Short borrow fees, financing spreads, bid-ask widening during crashes, taxes, and capacity/market impact are excluded.
- **Monthly close-to-close execution**: Assumes instantaneous rebalancing at month-end close at quoted VW returns with zero slippage delay beyond the 1-month signal skip.
- **Volatility targeting cap & leverage**: Scaling weights up to `max_leverage` assumes unconstrained margin availability and linear shorting capability.
- **Scope**: Research and educational audit only; not investment advice.

## 8. Reproduction Commands

```bash
python -m venv .venv
.venv/Scripts/python.exe -m pip install -r requirements.txt
.venv/Scripts/python.exe -m src.data_fetch
.venv/Scripts/python.exe -m src.backtest --cost-bps 0 5 10 20 --embargo-periods 1
.venv/Scripts/python.exe -m src.report
```

> Local cache `data/` and machine output `reports/metrics.json` are excluded from git via `.gitignore`.
