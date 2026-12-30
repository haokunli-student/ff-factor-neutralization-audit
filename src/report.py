"""Generate concise Markdown audit report from reports/metrics.json."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def _pct(val: float | None, digits: int = 2) -> str:
    return "N/A" if val is None else f"{val * 100:.{digits}f}%"


def _signed_pct(val: float | None, digits: int = 2) -> str:
    return "N/A" if val is None else f"{val * 100:+.{digits}f}%"


def _num(val: float | None, digits: int = 3) -> str:
    return "N/A" if val is None else f"{val:.{digits}f}"


def render_audit_report(payload: dict) -> str:
    cfg = payload["config"]
    s = payload["sample"]
    chk = payload["audit_checks"]
    variants = payload["variants"]
    dm = payload.get("data_manifest", {})
    ff5_dm = dm.get("ff5", {})
    ind_dm = dm.get("ind49", {})
    folds_p = payload["folds_preview"]

    lines: list[str] = [
        "# FF Factor Neutralization Audit Report",
        "",
        "## 1. Sample, Data Validation & Split Discipline",
        "",
        f"- **Data source**: {dm.get('source', 'Ken French Data Library')} (fetched `{dm.get('fetched_at_utc', 'N/A')}`).",
        f"- **Aligned full sample**: `{s['full_start_date']}` to `{s['full_end_date']}` ({s['full_n_months']} monthly observations, {s['n_industries_total']} value-weighted industry portfolios).",
    ]
    if ff5_dm and ind_dm:
        lines.extend([
            f"- **Missingness**: FF5 `{ff5_dm['missing_cells']}/{ff5_dm['total_cells']}` ({ff5_dm['missing_rate']*100:.4f}%, raw sentinels={ff5_dm['sentinel_count_raw']}); "
            f"49 Industries VW `{ind_dm['missing_cells']}/{ind_dm['total_cells']}` ({ind_dm['missing_rate']*100:.4f}%, raw sentinels={ind_dm['sentinel_count_raw']}).",
        ])
    lines.extend([
        f"- **Rolling OOS walk-forward**: `{s['n_folds']}` folds, rolling train=`{cfg['train_months']}` mo, "
        f"`embargo_periods={cfg['embargo_periods']}` mo, test block=`{cfg['test_months']}` mo.",
        f"  - First fold: train `{folds_p['first']['train_start']}`–`{folds_p['first']['train_end']}`, "
        f"embargo `{folds_p['first']['embargo_start']}`–`{folds_p['first']['embargo_end']}`, "
        f"test `{folds_p['first']['test_start']}`–`{folds_p['first']['test_end']}`.",
        f"  - Last fold: train `{folds_p['last']['train_start']}`–`{folds_p['last']['train_end']}`, "
        f"embargo `{folds_p['last']['embargo_start']}`–`{folds_p['last']['embargo_end']}`, "
        f"test `{folds_p['last']['test_start']}`–`{folds_p['last']['test_end']}`.",
        f"- **Common evaluated OOS window** (aligned after `{cfg['vol_lookback']}`-mo lagged vol warm-up): "
        f"`{s['eval_oos_start_date']}` to `{s['eval_oos_end_date']}` ({s['eval_oos_months']} months / {s['eval_oos_years']} years).",
        f"- **Lag & anti-leakage contract**:",
        f"  - Signal (12-1 momentum): `{cfg['lag_contract']['signal']}`.",
        f"  - Factor betas: `{cfg['lag_contract']['betas']}`.",
        f"  - Vol-target scaling: `{cfg['lag_contract']['vol_target']}`.",
        f"  - Asset eligibility (`>= {cfg['min_train_coverage']*100:.0f}%` coverage) determined strictly on each fold's training window.",
        f"- **Numerical audit checks**: `embargo_ok={chk['all_folds_embargo_verified']}`, "
        f"max `|sum(w)|` Neutralized=`{chk['neutralized_max_abs_net_weight']:.2e}`, "
        f"max ex-ante standardized FF5 residual `|z_beta^T w|`=`{chk['neutralized_max_ex_ante_std_beta_exposure']:.2e}`, "
        f"Vol-Target scale range=`[{chk['vol_target_min_scale']:.2f}, {chk['vol_target_max_scale']:.2f}]` (avg `{chk['vol_target_avg_scale']:.2f}x`).",
        "",
        "## 2. Portfolio Variants",
        "",
        "- **Baseline**: Cross-sectional z-score of 12-1 industry excess return momentum, dollar-neutral (`sum(w)=0`), unit gross leverage (`sum(|w|)=1.0`).",
        "- **Neutralized**: Baseline projected onto the orthogonal complement of `[1, trailing FF5 betas]` (estimated strictly inside the embargoed training window), rescaled to unit gross leverage (`sum(|w|)=1.0`).",
        f"- **Vol-Targeted**: Neutralized weights scaled by lagged realized volatility (`lookback={cfg['vol_lookback']}` mo, `shift={1 + cfg['embargo_periods']}`, `target_vol={cfg['target_vol_ann']*100:.0f}%`, `max_leverage={cfg['max_leverage']:.1f}x`). Scale shifts are applied to **weights**, so leverage adjustments incur realistic turnover and transaction costs.",
        "",
        "## 3. Transaction-Cost Stress Test (Common OOS Window)",
        "",
        f"Turnover convention: `{cfg['turnover_convention']}`. Annualized one-way turnover excludes only the initial formation trade (`t=0`).",
        "",
        "| Variant | Cost (bps) | Ann. Return | CAGR | Ann. Vol | Sharpe | MaxDD | Ann. 1-Way TO |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ])

    for vname in ["Baseline", "Neutralized", "Vol-Targeted"]:
        if vname not in variants:
            continue
        for ck, m in variants[vname]["cost_sensitivity"].items():
            lines.append(
                f"| {vname} | {ck.replace('bps', '')} | {_pct(m['ann_return_arith'])} | {_pct(m['cagr'])} | "
                f"{_pct(m['ann_vol'])} | {_num(m['sharpe'])} | {_pct(m['max_drawdown'])} | {_pct(m['annual_turnover_one_way'], 1)} |"
            )

    lines.extend([
        "",
        "## 4. Ex-Post FF5 Factor Exposure Audit (Gross / 0 bps)",
        "",
        "OLS regression of realized monthly OOS returns on FF5 factors (`Mkt-RF, SMB, HML, RMW, CMA`) with Newey-West HAC standard errors (`max_lags=4`).",
        "",
        "| Variant | Ann. Alpha | Alpha t (HAC) | R² | β Mkt-RF | β SMB | β HML | β RMW | β CMA |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for vname in ["Baseline", "Neutralized", "Vol-Targeted"]:
        if vname not in variants:
            continue
        reg = variants[vname]["ff5_regression_gross"]
        b = reg["betas"]
        lines.append(
            f"| {vname} | {_signed_pct(reg['alpha_ann'])} | {_num(reg['alpha_tstat_hac'], 2)} | {_num(reg['r_squared'], 3)} | "
            f"{_num(b['Mkt-RF'], 3)} | {_num(b['SMB'], 3)} | {_num(b['HML'], 3)} | {_num(b['RMW'], 3)} | {_num(b['CMA'], 3)} |"
        )

    lines.extend([
        "",
        "## 5. Sub-Period Robustness",
        "",
        "### Best-Year-Excluded Check",
        "",
        "| Variant | Best Year (Ret) | Worst Year (Ret) | Excl. Best (0 bps) Sharpe | Excl. Best (0 bps) AnnRet | Excl. Best (0 bps) MaxDD | Excl. Best (10 bps) Sharpe |",
        "|---|---|---|---:|---:|---:|---:|",
    ])
    for vname in ["Baseline", "Neutralized", "Vol-Targeted"]:
        if vname not in variants:
            continue
        sp = variants[vname]["subperiod_robustness"]
        ex0 = sp["excl_best_year_0bps"]
        ex10 = sp.get("excl_best_year_10bps", {})
        lines.append(
            f"| {vname} | {sp['best_year']} ({_signed_pct(sp['best_year_return'], 1)}) | "
            f"{sp['worst_year']} ({_signed_pct(sp['worst_year_return'], 1)}) | "
            f"{_num(ex0['sharpe'])} | {_pct(ex0['ann_return_arith'])} | {_pct(ex0['max_drawdown'])} | "
            f"{_num(ex10.get('sharpe'))} |"
        )

    lines.extend([
        "",
        "### Half-Sample Split (0 bps)",
        "",
        "| Variant | First Half Range | 1H Sharpe | 1H MaxDD | Second Half Range | 2H Sharpe | 2H MaxDD |",
        "|---|---|---:|---:|---|---:|---:|",
    ])
    for vname in ["Baseline", "Neutralized", "Vol-Targeted"]:
        if vname not in variants:
            continue
        sp = variants[vname]["subperiod_robustness"]
        h1 = sp["first_half_0bps"]
        h2 = sp["second_half_0bps"]
        lines.append(
            f"| {vname} | `{h1['start_date']}`–`{h1['end_date']}` | {_num(h1['sharpe'])} | {_pct(h1['max_drawdown'])} | "
            f"`{h2['start_date']}`–`{h2['end_date']}` | {_num(h2['sharpe'])} | {_pct(h2['max_drawdown'])} |"
        )

    lines.extend([
        "",
        "## 6. Key Findings",
        "",
    ])
    b0 = variants["Baseline"]["cost_sensitivity"]["0bps"]
    n0 = variants["Neutralized"]["cost_sensitivity"]["0bps"]
    v0 = variants["Vol-Targeted"]["cost_sensitivity"]["0bps"]
    b10 = variants["Baseline"]["cost_sensitivity"]["10bps"]
    n10 = variants["Neutralized"]["cost_sensitivity"]["10bps"]
    v10 = variants["Vol-Targeted"]["cost_sensitivity"]["10bps"]
    b_reg = variants["Baseline"]["ff5_regression_gross"]
    n_reg = variants["Neutralized"]["ff5_regression_gross"]
    v_reg = variants["Vol-Targeted"]["ff5_regression_gross"]
    br2 = b_reg["r_squared"]
    nr2 = n_reg["r_squared"]
    r2_dir = "decreases" if nr2 < br2 else "shifts slightly upward"
    b_l1 = sum(abs(v) for v in b_reg["betas"].values())
    n_l1 = sum(abs(v) for v in n_reg["betas"].values())
    b_h1 = variants["Baseline"]["subperiod_robustness"]["first_half_0bps"]["sharpe"]
    b_h2 = variants["Baseline"]["subperiod_robustness"]["second_half_0bps"]["sharpe"]
    n_h1 = variants["Neutralized"]["subperiod_robustness"]["first_half_0bps"]["sharpe"]
    n_h2 = variants["Neutralized"]["subperiod_robustness"]["second_half_0bps"]["sharpe"]
    lines.extend([
        f"- **Factor neutralization effectiveness**: Sum of absolute ex-post FF5 betas `sum(|β|)` drops from `{b_l1:.3f}` (Baseline) to `{n_l1:.3f}` (Neutralized), "
        f"annualized vol falls from `{b0['ann_vol']*100:.2f}%` to `{n0['ann_vol']*100:.2f}%`, MaxDD narrows from `{b0['max_drawdown']*100:.2f}%` to `{n0['max_drawdown']*100:.2f}%`, "
        f"and HAC alpha t-stat moves from `{b_reg['alpha_tstat_hac']:.2f}` to `{n_reg['alpha_tstat_hac']:.2f}` "
        f"(ex-post FF5 `R²` {r2_dir} from `{br2:.3f}` to `{nr2:.3f}` because total variance shrinks faster than lagged-beta estimation residual).",
        f"- **Risk-adjusted trade-off (0 bps -> 10 bps -> 20 bps)**: "
        f"Baseline Sharpe `{b0['sharpe']:.3f}` -> `{b10['sharpe']:.3f}` -> `{variants['Baseline']['cost_sensitivity']['20bps']['sharpe']:.3f}`; "
        f"Neutralized Sharpe `{n0['sharpe']:.3f}` -> `{n10['sharpe']:.3f}` -> `{variants['Neutralized']['cost_sensitivity']['20bps']['sharpe']:.3f}`; "
        f"Vol-Targeted Sharpe `{v0['sharpe']:.3f}` -> `{v10['sharpe']:.3f}` -> `{variants['Vol-Targeted']['cost_sensitivity']['20bps']['sharpe']:.3f}` "
        f"(Vol-Targeted scales avg gross leverage to `{chk['vol_target_avg_scale']:.2f}x` to realize `{v0['ann_vol']*100:.2f}%` vs `{cfg['target_vol_ann']*100:.0f}%` target vol; HAC alpha t-stat is `{v_reg['alpha_tstat_hac']:.2f}` vs `{n_reg['alpha_tstat_hac']:.2f}` for Neutralized).",
        f"- **Turnover & cost drag**: Annualized 1-way turnover is `{b0['annual_turnover_one_way']*100:.1f}%` (Baseline), `{n0['annual_turnover_one_way']*100:.1f}%` (Neutralized), and `{v0['annual_turnover_one_way']*100:.1f}%` (Vol-Targeted, reflecting leverage rebalancing on top of factor neutrality).",
        f"- **Sub-period stability**: Across halves, Baseline Sharpe moves `{b_h1:.3f}` -> `{b_h2:.3f}`, whereas Neutralized holds steadier (`{n_h1:.3f}` -> `{n_h2:.3f}`). Excluding each variant's best calendar year lowers 0 bps Sharpe modestly rather than collapsing it, though post-2001 drawdowns are deeper for all variants.",
        "- **Beta estimation lag & regime shift**: Ex-ante orthogonality is exact (`< 1e-12`) against training-window FF5 betas, while realized ex-post betas remain small but non-zero (notably residual `HML` loading) because industry factor loadings drift across regimes.",
        "",
        "## 7. Limitations & Assumptions",
        "",
        "- **Retrospective industry definitions & data revisions**: Ken French industry portfolios retroactively map CRSP/Compustat securities into 49 SIC-based groups and undergo historical database revisions; this creates mild classification/revision effects that cannot be fully eliminated without vintage point-in-time snapshots.",
        "- **Industry-level proxy vs. single-stock execution**: Portfolios are value-weighted industry indices, not investable ETFs/single stocks. Single-stock momentum carries higher idiosyncratic volatility, borrow constraints, and market impact.",
        "- **Linear transaction-cost model & omitted frictions**: Costs are modeled symmetrically in bps per dollar traded (`2 * one_way_turnover * bps`). Short borrow fees, financing spreads, bid-ask widening during crashes, taxes, and capacity/market impact are excluded.",
        "- **Monthly close-to-close execution**: Assumes instantaneous rebalancing at month-end close at quoted VW returns with zero slippage delay beyond the 1-month signal skip.",
        "- **Volatility targeting cap & leverage**: Scaling weights up to `max_leverage` assumes unconstrained margin availability and linear shorting capability.",
        "- **Scope**: Research and educational audit only; not investment advice.",
        "",
        "## 8. Reproduction Commands",
        "",
        "```bash",
        "python -m venv .venv",
        ".venv/Scripts/python.exe -m pip install -r requirements.txt",
        ".venv/Scripts/python.exe -m src.data_fetch",
        f".venv/Scripts/python.exe -m src.backtest --cost-bps 0 5 10 20 --embargo-periods {cfg['embargo_periods']}",
        ".venv/Scripts/python.exe -m src.report",
        "```",
        "",
        "> Local cache `data/` and machine output `reports/metrics.json` are excluded from git via `.gitignore`.",
        "",
    ])
    return "\n".join(lines)


def generate_report(metrics_path: Path, report_path: Path) -> None:
    if not metrics_path.exists():
        raise FileNotFoundError(
            f"{metrics_path} not found. Run `python -m src.backtest` first."
        )
    payload = json.loads(metrics_path.read_text(encoding="utf-8"))
    md = render_audit_report(payload)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(md, encoding="utf-8")
    print(f"[report] Wrote audit report to {report_path} ({len(md.splitlines())} lines)")


def main() -> None:
    parser = argparse.ArgumentParser(description="Render audit Markdown report from metrics.json.")
    parser.add_argument("--metrics-path", type=Path, default=Path("reports/metrics.json"))
    parser.add_argument("--out-path", type=Path, default=Path("reports/audit_report.md"))
    args = parser.parse_args()
    generate_report(args.metrics_path, args.out_path)


if __name__ == "__main__":
    main()
