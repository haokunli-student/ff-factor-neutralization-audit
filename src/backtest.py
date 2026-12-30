"""Rolling OOS backtest with embargo isolation and transaction-cost stress tests.

Compares three dollar-neutral cross-sectional 12-1 industry momentum variants:
1. ``Baseline``: Cross-sectional z-score momentum, unit gross leverage (sum|w|=1).
2. ``Neutralized``: Baseline projected orthogonal to trailing FF5 betas + intercept,
   unit gross leverage (sum|w|=1).
3. ``Vol-Targeted``: Neutralized weights scaled by lagged realized volatility
   (with embargo shift) to target annualized volatility, capped at ``max_leverage``.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

from src.data_fetch import load_local_data
from src.strategy import (
    FF5_RISK_FACTORS,
    compute_baseline_signal,
    compute_vol_target_scale,
    cross_sectional_zscore,
    estimate_factor_betas,
    neutralize_weights_to_betas,
    normalize_dollar_neutral,
)


def _cost_key(cost_bps: float) -> str:
    return f"{int(cost_bps)}bps" if float(cost_bps).is_integer() else f"{cost_bps:g}bps"


def _compute_drifted_weights(w_prev: pd.Series, r_prev: pd.Series) -> pd.Series:
    """Self-financing end-of-month drifted weights relative to post-return equity."""
    r_clean = r_prev.reindex(w_prev.index).fillna(0.0)
    port_ret = float((w_prev * r_clean).sum())
    denom = 1.0 + port_ret
    if abs(denom) <= 1e-12 or not np.isfinite(denom):
        return w_prev.copy()
    return (w_prev * (1.0 + r_clean)) / denom


def evaluate_weight_schedule(
    weights: pd.DataFrame,
    excess_returns: pd.DataFrame,
    cost_bps_list: List[float],
) -> Tuple[pd.Series, Dict[str, pd.Series], pd.Series]:
    """Compute gross returns, net returns per cost level, and one-way turnover."""
    idx = weights.index
    cols = weights.columns
    ret_slice = excess_returns.reindex(index=idx, columns=cols)

    gross_rets = pd.Series(0.0, index=idx, dtype=float)
    one_way_to = pd.Series(0.0, index=idx, dtype=float)
    w_prev_drifted = pd.Series(0.0, index=cols, dtype=float)

    for i, dt in enumerate(idx):
        w_t = weights.loc[dt].fillna(0.0)
        r_t = ret_slice.loc[dt].fillna(0.0)
        # Turnover is 0.5 * sum(|w_t - w_prev_drifted|).
        # Cost applies to total two-way notional traded = 2 * one_way_turnover.
        if i == 0:
            one_way_to.iloc[i] = 0.5 * float(w_t.abs().sum())
        else:
            one_way_to.iloc[i] = 0.5 * float((w_t - w_prev_drifted).abs().sum())

        gross_rets.iloc[i] = float((w_t * r_t).sum())
        w_prev_drifted = _compute_drifted_weights(w_t, r_t)

    net_rets_by_cost: Dict[str, pd.Series] = {}
    for bps in cost_bps_list:
        cost_rate = bps / 10000.0
        cost_series = (2.0 * one_way_to) * cost_rate
        net_rets_by_cost[_cost_key(bps)] = gross_rets - cost_series

    return gross_rets, net_rets_by_cost, one_way_to


def compute_performance_metrics(
    returns: pd.Series,
    one_way_turnover: pd.Series | None = None,
) -> dict:
    """Compute annualized return, CAGR, vol, Sharpe, MaxDD, and optional turnover."""
    r = returns.dropna()
    n = len(r)
    if n < 2:
        return {
            "n_months": int(n),
            "ann_return_arith": None,
            "cagr": None,
            "ann_vol": None,
            "sharpe": None,
            "max_drawdown": None,
            "annual_turnover_one_way": None,
        }

    mean_m = float(r.mean())
    std_m = float(r.std(ddof=1))
    ann_ret = mean_m * 12.0
    ann_vol = std_m * np.sqrt(12.0)
    sharpe = float((mean_m / std_m) * np.sqrt(12.0)) if std_m > 1e-12 else None

    wealth = (1.0 + r).cumprod()
    running_max = wealth.cummax()
    dd = wealth / running_max - 1.0
    max_dd = float(dd.min())

    total_growth = float(wealth.iloc[-1])
    cagr = float(total_growth ** (12.0 / n) - 1.0) if total_growth > 0 else None

    ann_turnover = None
    if one_way_turnover is not None:
        to = one_way_turnover.reindex(r.index).dropna()
        # Exclude initial launch trade if index matches the very first observation.
        if len(to) > 1:
            ann_turnover = float(to.iloc[1:].mean() * 12.0)
        elif len(to) == 1:
            ann_turnover = float(to.iloc[0] * 12.0)

    return {
        "n_months": int(n),
        "ann_return_arith": ann_ret,
        "cagr": cagr,
        "ann_vol": ann_vol,
        "sharpe": sharpe,
        "max_drawdown": max_dd,
        "annual_turnover_one_way": ann_turnover,
    }


def ols_hac_ff5(
    returns: pd.Series,
    factors: pd.DataFrame,
    max_lags: int = 4,
) -> dict:
    """Ex-post OLS regression of monthly excess returns on FF5 with Newey-West HAC SEs."""
    aligned = pd.concat([returns.rename("ret"), factors[FF5_RISK_FACTORS]], axis=1).dropna()
    y = aligned["ret"].to_numpy(dtype=float)
    X_fac = aligned[FF5_RISK_FACTORS].to_numpy(dtype=float)
    n = len(y)
    X = np.column_stack([np.ones(n), X_fac])
    k = X.shape[1]

    coef, *_ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ coef
    ss_res = float(np.sum(resid ** 2))
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    r2 = float(1.0 - ss_res / ss_tot) if ss_tot > 0 else 0.0

    # Newey-West HAC covariance matrix
    XtX_inv = np.linalg.inv(X.T @ X)
    scores = X * resid[:, None]
    S = scores.T @ scores
    for lag in range(1, max_lags + 1):
        weight = 1.0 - lag / (max_lags + 1.0)
        gamma = scores[lag:].T @ scores[:-lag]
        S = S + weight * (gamma + gamma.T)
    cov_hac = XtX_inv @ S @ XtX_inv
    se_hac = np.sqrt(np.maximum(np.diag(cov_hac), 0.0))
    t_stats = np.divide(coef, se_hac, out=np.full_like(coef, np.nan), where=se_hac > 0)

    return {
        "n_months": int(n),
        "alpha_ann": float(coef[0] * 12.0),
        "alpha_tstat_hac": float(t_stats[0]),
        "r_squared": r2,
        "betas": {col: float(coef[i + 1]) for i, col in enumerate(FF5_RISK_FACTORS)},
        "beta_tstats_hac": {col: float(t_stats[i + 1]) for i, col in enumerate(FF5_RISK_FACTORS)},
    }


def compute_subperiod_robustness(
    net_returns_0bps: pd.Series,
    net_returns_10bps: pd.Series | None = None,
) -> dict:
    """Compute best-year-excluded and half-sample stability diagnostics."""
    r0 = net_returns_0bps.dropna()
    annual_rets = (1.0 + r0).groupby(r0.index.year).prod() - 1.0
    best_year = int(annual_rets.idxmax())
    best_year_ret = float(annual_rets.max())
    worst_year = int(annual_rets.idxmin())
    worst_year_ret = float(annual_rets.min())

    r0_excl = r0[r0.index.year != best_year]
    mid = len(r0) // 2
    first_half = r0.iloc[:mid]
    second_half = r0.iloc[mid:]

    out = {
        "best_year": best_year,
        "best_year_return": best_year_ret,
        "worst_year": worst_year,
        "worst_year_return": worst_year_ret,
        "excl_best_year_0bps": compute_performance_metrics(r0_excl),
        "first_half_0bps": {
            "start_date": first_half.index.min().strftime("%Y-%m-%d"),
            "end_date": first_half.index.max().strftime("%Y-%m-%d"),
            **compute_performance_metrics(first_half),
        },
        "second_half_0bps": {
            "start_date": second_half.index.min().strftime("%Y-%m-%d"),
            "end_date": second_half.index.max().strftime("%Y-%m-%d"),
            **compute_performance_metrics(second_half),
        },
    }
    if net_returns_10bps is not None:
        r10 = net_returns_10bps.dropna()
        out["excl_best_year_10bps"] = compute_performance_metrics(r10[r10.index.year != best_year])
    return out


def run_rolling_oos_backtest(
    ff5: pd.DataFrame,
    ind49: pd.DataFrame,
    cost_bps_list: List[float] = [0.0, 5.0, 10.0, 20.0],
    embargo_periods: int = 1,
    train_months: int = 120,
    test_months: int = 12,
    beta_window: int = 60,
    vol_lookback: int = 36,
    target_vol_ann: float = 0.10,
    max_leverage: float = 2.0,
    signal_lookback: int = 12,
    signal_skip: int = 1,
    min_train_coverage: float = 0.90,
) -> dict:
    """Execute purged/embargoed rolling walk-forward OOS backtest."""
    if embargo_periods < 0:
        raise ValueError(f"embargo_periods must be >= 0, got {embargo_periods}")

    excess_rets = ind49.sub(ff5["RF"], axis=0)
    signal = compute_baseline_signal(excess_rets, lookback=signal_lookback, skip=signal_skip)
    z_signal = cross_sectional_zscore(signal)

    dates = excess_rets.index
    assets = list(excess_rets.columns)
    n_total = len(dates)

    base_weights_rows: list[pd.Series] = []
    neut_weights_rows: list[pd.Series] = []
    oos_dates: list[pd.Timestamp] = []
    folds_audit: list[dict] = []
    max_ex_ante_resids: list[float] = []

    t_start = train_months + embargo_periods
    fold_id = 0

    while t_start < n_total:
        t_end = min(t_start + test_months, n_total)
        train_end = t_start - 1 - embargo_periods
        train_start = train_end + 1 - train_months

        train_idx = dates[train_start : train_end + 1]
        embargo_idx = dates[train_end + 1 : t_start]
        test_idx = dates[t_start:t_end]

        # Hard temporal isolation assertions.
        assert train_idx[-1] < test_idx[0], "Train window leaked into test window!"
        if embargo_periods > 0:
            assert len(embargo_idx) == embargo_periods, "Unexpected embargo window length!"
            assert train_idx[-1] < embargo_idx[0] <= embargo_idx[-1] < test_idx[0], (
                "Embargo isolation violated!"
            )

        # Universe eligibility determined strictly inside train window.
        train_coverage = excess_rets.loc[train_idx].notna().mean(axis=0)
        eligible = [a for a in assets if train_coverage.loc[a] >= min_train_coverage]

        # Factor betas estimated strictly on the trailing beta_window inside train window.
        beta_start = max(train_start, train_end + 1 - beta_window)
        beta_idx = dates[beta_start : train_end + 1]
        betas_fold = estimate_factor_betas(
            excess_returns=excess_rets.loc[beta_idx, eligible],
            factor_returns=ff5.loc[beta_idx],
            assets=eligible,
            min_obs=min(36, len(beta_idx)),
        )

        for dt in test_idx:
            z_t = z_signal.loc[dt, eligible]
            w_base = normalize_dollar_neutral(z_t)
            w_neut, resid_exp = neutralize_weights_to_betas(w_base, betas_fold)

            full_base = pd.Series(0.0, index=assets, dtype=float)
            full_base.loc[w_base.index] = w_base
            full_neut = pd.Series(0.0, index=assets, dtype=float)
            full_neut.loc[w_neut.index] = w_neut

            base_weights_rows.append(full_base)
            neut_weights_rows.append(full_neut)
            oos_dates.append(dt)
            if np.isfinite(resid_exp):
                max_ex_ante_resids.append(resid_exp)

        folds_audit.append(
            {
                "fold_id": fold_id,
                "train_start": train_idx[0].strftime("%Y-%m-%d"),
                "train_end": train_idx[-1].strftime("%Y-%m-%d"),
                "embargo_start": embargo_idx[0].strftime("%Y-%m-%d") if len(embargo_idx) else None,
                "embargo_end": embargo_idx[-1].strftime("%Y-%m-%d") if len(embargo_idx) else None,
                "test_start": test_idx[0].strftime("%Y-%m-%d"),
                "test_end": test_idx[-1].strftime("%Y-%m-%d"),
                "n_eligible_assets": int(len(eligible)),
                "n_beta_valid": int(betas_fold.dropna(how="any").shape[0]),
            }
        )
        fold_id += 1
        t_start = t_end

    w_base_df = pd.DataFrame(base_weights_rows, index=oos_dates, columns=assets)
    w_neut_df = pd.DataFrame(neut_weights_rows, index=oos_dates, columns=assets)

    # First pass gross neutralized returns to compute strictly lagged vol scale.
    neut_gross_full, _, _ = evaluate_weight_schedule(w_neut_df, excess_rets, [0.0])
    vt_scale_full = compute_vol_target_scale(
        neut_gross_full,
        target_vol_ann=target_vol_ann,
        lookback=vol_lookback,
        max_leverage=max_leverage,
        min_periods=min(24, vol_lookback),
        embargo_periods=embargo_periods,
    )

    # Compare all three variants on the EXACT same common OOS window where VT scale is valid.
    eval_idx = vt_scale_full.dropna().index
    w_base_eval = w_base_df.loc[eval_idx]
    w_neut_eval = w_neut_df.loc[eval_idx]
    vt_scale_eval = vt_scale_full.loc[eval_idx]
    w_vt_eval = w_neut_eval.mul(vt_scale_eval, axis=0)

    variant_weights = {
        "Baseline": w_base_eval,
        "Neutralized": w_neut_eval,
        "Vol-Targeted": w_vt_eval,
    }

    # Weight & neutrality sanity audits.
    base_max_net = float(w_base_eval.sum(axis=1).abs().max())
    neut_max_net = float(w_neut_eval.sum(axis=1).abs().max())
    base_max_gross_err = float((w_base_eval.abs().sum(axis=1) - 1.0).abs().max())
    neut_max_gross_err = float((w_neut_eval.abs().sum(axis=1) - 1.0).abs().max())
    max_ex_ante_beta_resid = float(max(max_ex_ante_resids)) if max_ex_ante_resids else None

    results: dict = {}
    for name, w_df in variant_weights.items():
        gross_r, net_by_cost, one_way_to = evaluate_weight_schedule(
            w_df, excess_rets, cost_bps_list
        )
        cost_table = {
            ck: compute_performance_metrics(r_net, one_way_to)
            for ck, r_net in net_by_cost.items()
        }
        # Recompute FF5 exposure audit on gross (0 bps) returns.
        ff5_audit = ols_hac_ff5(gross_r, ff5.loc[eval_idx], max_lags=4)
        sub_r10 = net_by_cost.get("10bps")
        subperiod = compute_subperiod_robustness(gross_r, sub_r10)
        results[name] = {
            "cost_sensitivity": cost_table,
            "ff5_regression_gross": ff5_audit,
            "subperiod_robustness": subperiod,
            "avg_gross_leverage": float(w_df.abs().sum(axis=1).mean()),
            "max_gross_leverage": float(w_df.abs().sum(axis=1).max()),
        }

    # Headline summary checks
    return {
        "config": {
            "cost_bps": [float(c) for c in cost_bps_list],
            "embargo_periods": int(embargo_periods),
            "train_months": int(train_months),
            "test_months": int(test_months),
            "beta_window": int(beta_window),
            "vol_lookback": int(vol_lookback),
            "target_vol_ann": float(target_vol_ann),
            "max_leverage": float(max_leverage),
            "signal_lookback": int(signal_lookback),
            "signal_skip": int(signal_skip),
            "min_train_coverage": float(min_train_coverage),
            "turnover_convention": "one_way = 0.5 * sum(|w_t - w_drifted_{t-1}|); cost = 2 * one_way * (bps / 10000)",
            "lag_contract": {
                "signal": f"months [t-{signal_lookback}, ..., t-{signal_skip + 1}] via shift({signal_skip + 1})",
                "betas": f"trailing {beta_window} months ending at t_fold_start - 1 - {embargo_periods}",
                "vol_target": f"trailing {vol_lookback} months via shift({1 + embargo_periods})",
            },
        },
        "sample": {
            "full_start_date": dates.min().strftime("%Y-%m-%d"),
            "full_end_date": dates.max().strftime("%Y-%m-%d"),
            "full_n_months": int(n_total),
            "n_industries_total": int(len(assets)),
            "n_folds": int(len(folds_audit)),
            "raw_oos_start_date": oos_dates[0].strftime("%Y-%m-%d"),
            "raw_oos_end_date": oos_dates[-1].strftime("%Y-%m-%d"),
            "eval_oos_start_date": eval_idx.min().strftime("%Y-%m-%d"),
            "eval_oos_end_date": eval_idx.max().strftime("%Y-%m-%d"),
            "eval_oos_months": int(len(eval_idx)),
            "eval_oos_years": round(float(len(eval_idx) / 12.0), 2),
        },
        "audit_checks": {
            "all_folds_embargo_verified": True,
            "baseline_max_abs_net_weight": base_max_net,
            "neutralized_max_abs_net_weight": neut_max_net,
            "baseline_max_gross_deviation": base_max_gross_err,
            "neutralized_max_gross_deviation": neut_max_gross_err,
            "neutralized_max_ex_ante_std_beta_exposure": max_ex_ante_beta_resid,
            "vol_target_avg_scale": float(vt_scale_eval.mean()),
            "vol_target_min_scale": float(vt_scale_eval.min()),
            "vol_target_max_scale": float(vt_scale_eval.max()),
        },
        "variants": results,
        "folds_preview": {
            "first": folds_audit[0],
            "last": folds_audit[-1],
        },
    }


def _print_console_summary(payload: dict) -> None:
    s = payload["sample"]
    cfg = payload["config"]
    chk = payload["audit_checks"]
    print(f"Full data      : {s['full_start_date']} to {s['full_end_date']} ({s['full_n_months']} mo, {s['n_industries_total']} industries)")
    print(f"Rolling OOS    : {s['n_folds']} folds | train={cfg['train_months']}m | embargo={cfg['embargo_periods']}m | test={cfg['test_months']}m")
    print(f"Common eval    : {s['eval_oos_start_date']} to {s['eval_oos_end_date']} ({s['eval_oos_months']} mo / {s['eval_oos_years']} yrs)")
    print(
        f"Audit checks   : embargo_ok={chk['all_folds_embargo_verified']} | "
        f"neut_max_net={chk['neutralized_max_abs_net_weight']:.2e} | "
        f"neut_max_resid_beta={chk['neutralized_max_ex_ante_std_beta_exposure']:.2e} | "
        f"vt_scale=[{chk['vol_target_min_scale']:.2f}, {chk['vol_target_max_scale']:.2f}] (avg {chk['vol_target_avg_scale']:.2f})"
    )
    print()
    header = f"{'Variant':<14} {'Cost':>6} {'AnnRet':>8} {'AnnVol':>8} {'Sharpe':>7} {'MaxDD':>8} {'AnnTO':>7}"
    print(header)
    print("-" * len(header))
    for vname, vdata in payload["variants"].items():
        for ck, m in vdata["cost_sensitivity"].items():
            print(
                f"{vname:<14} {ck:>6} "
                f"{m['ann_return_arith']*100:>7.2f}% "
                f"{m['ann_vol']*100:>7.2f}% "
                f"{m['sharpe']:>7.3f} "
                f"{m['max_drawdown']*100:>7.2f}% "
                f"{m['annual_turnover_one_way']*100:>6.1f}%"
            )
    print()
    print("Sub-period robustness (excluding variant's best calendar year, 0 bps):")
    for vname, vdata in payload["variants"].items():
        sp = vdata["subperiod_robustness"]
        ex = sp["excl_best_year_0bps"]
        print(
            f"  {vname:<13} excl {sp['best_year']} ({sp['best_year_return']*100:+.1f}%): "
            f"Sharpe={ex['sharpe']:.3f}, AnnRet={ex['ann_return_arith']*100:.2f}%, MaxDD={ex['max_drawdown']*100:.2f}%"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Run rolling OOS factor audit.")
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--out-path", type=Path, default=Path("reports/metrics.json"))
    parser.add_argument("--cost-bps", nargs="+", type=float, default=[0.0, 5.0, 10.0, 20.0])
    parser.add_argument("--embargo-periods", type=int, default=1)
    parser.add_argument("--train-months", type=int, default=120)
    parser.add_argument("--test-months", type=int, default=12)
    parser.add_argument("--beta-window", type=int, default=60)
    parser.add_argument("--vol-lookback", type=int, default=36)
    parser.add_argument("--target-vol", type=float, default=0.10)
    parser.add_argument("--max-leverage", type=float, default=2.0)
    parser.add_argument("--signal-lookback", type=int, default=12)
    parser.add_argument("--signal-skip", type=int, default=1)
    args = parser.parse_args()

    ff5, ind49 = load_local_data(args.data_dir)
    payload = run_rolling_oos_backtest(
        ff5=ff5,
        ind49=ind49,
        cost_bps_list=args.cost_bps,
        embargo_periods=args.embargo_periods,
        train_months=args.train_months,
        test_months=args.test_months,
        beta_window=args.beta_window,
        vol_lookback=args.vol_lookback,
        target_vol_ann=args.target_vol,
        max_leverage=args.max_leverage,
        signal_lookback=args.signal_lookback,
        signal_skip=args.signal_skip,
    )

    # Attach data provenance if manifest exists.
    manifest_path = args.data_dir / "manifest.json"
    if manifest_path.exists():
        payload["data_manifest"] = json.loads(manifest_path.read_text(encoding="utf-8"))

    args.out_path.parent.mkdir(parents=True, exist_ok=True)
    args.out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    _print_console_summary(payload)
    print(f"\n[backtest] Wrote metrics to {args.out_path}")


if __name__ == "__main__":
    main()
