"""Generate publication-grade summary chart: assets/oos_audit_summary.png.

Reuses the exact signal, neutralization, vol-targeting, and turnover helpers
from ``src.strategy`` and ``src.backtest`` without modifying their core logic,
and cross-checks computed 10 bps Sharpe & MaxDD against ``reports/metrics.json``.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.backtest import compute_performance_metrics, evaluate_weight_schedule
from src.data_fetch import load_local_data
from src.strategy import (
    compute_baseline_signal,
    compute_vol_target_scale,
    cross_sectional_zscore,
    estimate_factor_betas,
    neutralize_weights_to_betas,
    normalize_dollar_neutral,
)

PALETTE = {
    "Baseline": "#64748B",
    "Neutralized": "#0F766E",
    "Vol-Targeted": "#1D4ED8",
}
STYLES = {
    "Baseline": "--",
    "Neutralized": "-",
    "Vol-Targeted": "-",
}
WIDTHS = {
    "Baseline": 1.6,
    "Neutralized": 2.0,
    "Vol-Targeted": 1.85,
}


def _build_eval_series(
    ff5: pd.DataFrame,
    ind49: pd.DataFrame,
    cfg: dict,
) -> tuple[dict[str, dict[str, pd.Series]], pd.DatetimeIndex]:
    excess_rets = ind49.sub(ff5["RF"], axis=0)
    signal = compute_baseline_signal(
        excess_rets,
        lookback=int(cfg["signal_lookback"]),
        skip=int(cfg["signal_skip"]),
    )
    z_signal = cross_sectional_zscore(signal)

    dates = excess_rets.index
    assets = list(excess_rets.columns)
    n_total = len(dates)

    embargo = int(cfg["embargo_periods"])
    train_months = int(cfg["train_months"])
    test_months = int(cfg["test_months"])
    beta_window = int(cfg["beta_window"])
    vol_lookback = int(cfg["vol_lookback"])
    target_vol = float(cfg["target_vol_ann"])
    max_lev = float(cfg["max_leverage"])
    min_cov = float(cfg["min_train_coverage"])

    base_rows: list[pd.Series] = []
    neut_rows: list[pd.Series] = []
    oos_dates: list[pd.Timestamp] = []

    t_start = train_months + embargo
    while t_start < n_total:
        t_end = min(t_start + test_months, n_total)
        train_end = t_start - 1 - embargo
        train_start = train_end + 1 - train_months
        train_idx = dates[train_start : train_end + 1]
        test_idx = dates[t_start:t_end]

        cov = excess_rets.loc[train_idx].notna().mean(axis=0)
        eligible = [a for a in assets if cov.loc[a] >= min_cov]
        beta_start = max(train_start, train_end + 1 - beta_window)
        beta_idx = dates[beta_start : train_end + 1]
        betas_fold = estimate_factor_betas(
            excess_rets.loc[beta_idx, eligible],
            ff5.loc[beta_idx],
            eligible,
            min_obs=min(36, len(beta_idx)),
        )

        for dt in test_idx:
            w_b = normalize_dollar_neutral(z_signal.loc[dt, eligible])
            w_n, _ = neutralize_weights_to_betas(w_b, betas_fold)
            fb = pd.Series(0.0, index=assets, dtype=float)
            fn = pd.Series(0.0, index=assets, dtype=float)
            fb.loc[w_b.index] = w_b
            fn.loc[w_n.index] = w_n
            base_rows.append(fb)
            neut_rows.append(fn)
            oos_dates.append(dt)
        t_start = t_end

    w_base_df = pd.DataFrame(base_rows, index=oos_dates, columns=assets)
    w_neut_df = pd.DataFrame(neut_rows, index=oos_dates, columns=assets)

    neut_gross_full, _, _ = evaluate_weight_schedule(w_neut_df, excess_rets, [0.0])
    vt_scale_full = compute_vol_target_scale(
        neut_gross_full,
        target_vol_ann=target_vol,
        lookback=vol_lookback,
        max_leverage=max_lev,
        min_periods=min(24, vol_lookback),
        embargo_periods=embargo,
    )
    eval_idx = vt_scale_full.dropna().index
    weights_map = {
        "Baseline": w_base_df.loc[eval_idx],
        "Neutralized": w_neut_df.loc[eval_idx],
        "Vol-Targeted": w_neut_df.loc[eval_idx].mul(vt_scale_full.loc[eval_idx], axis=0),
    }

    cost_list = [float(c) for c in cfg["cost_bps"]]
    series_out: dict[str, dict[str, pd.Series]] = {}
    for name, w_df in weights_map.items():
        _, net_map, _ = evaluate_weight_schedule(w_df, excess_rets, cost_list)
        series_out[name] = net_map
    return series_out, eval_idx


def main() -> None:
    metrics_path = Path("reports/metrics.json")
    out_path = Path("assets/oos_audit_summary.png")
    payload = json.loads(metrics_path.read_text(encoding="utf-8"))
    cfg = payload["config"]
    s = payload["sample"]

    ff5, ind49 = load_local_data(Path("data"))
    series_map, eval_idx = _build_eval_series(ff5, ind49, cfg)

    # Sanity-check plotted 10 bps metrics against reports/metrics.json.
    for vname in ("Baseline", "Neutralized", "Vol-Targeted"):
        calc = compute_performance_metrics(series_map[vname]["10bps"])
        ref = payload["variants"][vname]["cost_sensitivity"]["10bps"]
        assert abs(calc["sharpe"] - ref["sharpe"]) < 1e-6, f"Sharpe mismatch for {vname}"
        assert abs(calc["max_drawdown"] - ref["max_drawdown"]) < 1e-6, f"MaxDD mismatch for {vname}"

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "axes.edgecolor": "#CBD5E1",
        "axes.linewidth": 0.8,
        "axes.titlesize": 11,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.5,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "legend.fontsize": 8.5,
        "figure.facecolor": "#FFFFFF",
        "axes.facecolor": "#FFFFFF",
    })

    fig = plt.figure(figsize=(12.6, 6.4), dpi=200)
    gs = fig.add_gridspec(2, 2, width_ratios=[1.55, 1.0], height_ratios=[1.45, 1.0], hspace=0.22, wspace=0.22)

    ax_eq = fig.add_subplot(gs[0, 0])
    ax_dd = fig.add_subplot(gs[1, 0], sharex=ax_eq)
    ax_cost = fig.add_subplot(gs[:, 1])

    # Panel A: Cumulative Wealth (10 bps)
    for vname in ("Baseline", "Neutralized", "Vol-Targeted"):
        r10 = series_map[vname]["10bps"]
        wealth = (1.0 + r10).cumprod()
        m10 = payload["variants"][vname]["cost_sensitivity"]["10bps"]
        label = f"{vname}  (Sharpe {m10['sharpe']:.3f}, MaxDD {m10['max_drawdown']*100:.1f}%)"
        ax_eq.plot(wealth.index, wealth.values, color=PALETTE[vname], linestyle=STYLES[vname], linewidth=WIDTHS[vname], label=label)

    ax_eq.axhline(1.0, color="#94A3B8", linewidth=0.8, linestyle=":")
    ax_eq.set_title("A. Rolling OOS Cumulative Wealth (Net, 10 bps Cost)", loc="left", pad=8, color="#0F172A")
    ax_eq.set_ylabel("Growth of $1 (Excess Return)")
    ax_eq.grid(axis="y", color="#E2E8F0", linewidth=0.7)
    ax_eq.grid(axis="x", color="#F1F5F9", linewidth=0.6)
    ax_eq.spines["top"].set_visible(False)
    ax_eq.spines["right"].set_visible(False)
    ax_eq.legend(frameon=True, facecolor="#FFFFFF", edgecolor="#E2E8F0", loc="upper left")
    ax_eq.tick_params(labelbottom=False)

    # Panel B: Drawdown (10 bps)
    for vname in ("Baseline", "Neutralized", "Vol-Targeted"):
        r10 = series_map[vname]["10bps"]
        wealth = (1.0 + r10).cumprod()
        dd = (wealth / wealth.cummax() - 1.0) * 100.0
        ax_dd.plot(dd.index, dd.values, color=PALETTE[vname], linestyle=STYLES[vname], linewidth=WIDTHS[vname] * 0.9, label=vname)
        if vname == "Neutralized":
            ax_dd.fill_between(dd.index, dd.values, 0.0, color=PALETTE[vname], alpha=0.09)

    ax_dd.axhline(0.0, color="#94A3B8", linewidth=0.8)
    ax_dd.set_title("B. Rolling OOS Drawdown (Net, 10 bps Cost)", loc="left", pad=8, color="#0F172A")
    ax_dd.set_ylabel("Drawdown (%)")
    ax_dd.set_ylim(-41.0, 2.0)
    ax_dd.xaxis.set_major_locator(mdates.YearLocator(10))
    ax_dd.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax_dd.grid(axis="y", color="#E2E8F0", linewidth=0.7)
    ax_dd.grid(axis="x", color="#F1F5F9", linewidth=0.6)
    ax_dd.spines["top"].set_visible(False)
    ax_dd.spines["right"].set_visible(False)

    # Panel C: Sharpe Cost Decay (0 / 5 / 10 / 20 bps)
    cost_keys = ["0bps", "5bps", "10bps", "20bps"]
    cost_labels = ["0 bps", "5 bps", "10 bps", "20 bps"]
    x = np.arange(len(cost_keys))
    bar_w = 0.25
    offsets = {"Baseline": -bar_w, "Neutralized": 0.0, "Vol-Targeted": bar_w}

    for vname in ("Baseline", "Neutralized", "Vol-Targeted"):
        sharpes = [payload["variants"][vname]["cost_sensitivity"][ck]["sharpe"] for ck in cost_keys]
        to_pct = payload["variants"][vname]["cost_sensitivity"]["0bps"]["annual_turnover_one_way"] * 100.0
        bars = ax_cost.bar(
            x + offsets[vname],
            sharpes,
            width=bar_w,
            color=PALETTE[vname],
            alpha=0.92,
            edgecolor="#FFFFFF",
            linewidth=0.5,
            label=f"{vname} (TO {to_pct:.0f}%/yr)",
        )
        for bar, val in zip(bars, sharpes):
            ax_cost.text(
                bar.get_x() + bar.get_width() / 2.0,
                val + 0.008,
                f"{val:.2f}",
                ha="center",
                va="bottom",
                fontsize=7.3,
                color="#1E293B",
            )

    ax_cost.set_title("C. Net OOS Sharpe vs. Transaction Cost", loc="left", pad=8, color="#0F172A")
    ax_cost.set_ylabel("Annualized Sharpe Ratio (Excess Return)")
    ax_cost.set_xticks(x)
    ax_cost.set_xticklabels(cost_labels)
    ax_cost.set_ylim(0.0, 0.56)
    ax_cost.grid(axis="y", color="#E2E8F0", linewidth=0.7)
    ax_cost.set_axisbelow(True)
    ax_cost.spines["top"].set_visible(False)
    ax_cost.spines["right"].set_visible(False)
    ax_cost.legend(frameon=True, facecolor="#FFFFFF", edgecolor="#E2E8F0", loc="upper right")

    fig.suptitle(
        "FF5 Factor Neutralization Audit — Rolling OOS Performance & Cost Decay",
        fontsize=14,
        fontweight="bold",
        color="#0F172A",
        y=0.972,
        x=0.06,
        ha="left",
    )
    fig.text(
        0.06,
        0.914,
        f"Common OOS window: {s['eval_oos_start_date']} to {s['eval_oos_end_date']} "
        f"({s['eval_oos_months']} mo / {s['eval_oos_years']:.1f} yrs)  |  "
        f"{s['n_folds']} rolling folds (train {cfg['train_months']}m, embargo {cfg['embargo_periods']}m, test {cfg['test_months']}m)",
        fontsize=9.2,
        color="#475569",
    )
    fig.text(
        0.06,
        0.018,
        "Source: Ken French Data Library (FF5 factors & 49 VW Industry Portfolios). Dollar-neutral 12-1 momentum; costs charged on two-way drifted traded notional. Research replication only.",
        fontsize=8.0,
        color="#64748B",
    )

    fig.subplots_adjust(left=0.065, right=0.975, top=0.845, bottom=0.095)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    print(f"[plot_summary] Saved {out_path} ({out_path.stat().st_size:,} bytes) | eval={eval_idx.min().date()}..{eval_idx.max().date()}")


if __name__ == "__main__":
    main()
