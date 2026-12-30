"""Focused invariant tests for signal lag, neutralization geometry, vol-target lag, and cost monotonicity."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.backtest import (
    compute_performance_metrics,
    evaluate_weight_schedule,
    run_rolling_oos_backtest,
)
from src.strategy import (
    FF5_RISK_FACTORS,
    apply_vol_target,
    compute_baseline_signal,
    cross_sectional_zscore,
    estimate_factor_betas,
    neutralize_weights_to_betas,
    normalize_dollar_neutral,
)


def _make_synthetic_market(
    n_months: int = 180,
    n_assets: int = 16,
    seed: int = 2026,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2005-01-31", periods=n_months, freq="ME")
    ff5_mat = rng.normal(0.004, 0.03, size=(n_months, len(FF5_RISK_FACTORS)))
    rf = np.full((n_months, 1), 0.002)
    ff5 = pd.DataFrame(
        np.hstack([ff5_mat, rf]),
        index=dates,
        columns=[*FF5_RISK_FACTORS, "RF"],
    )
    true_betas = rng.normal(0.0, 0.65, size=(n_assets, len(FF5_RISK_FACTORS)))
    true_betas[:, 0] += 1.0
    # Add mild persistent momentum drift so gross returns stay positive for Sharpe checks.
    idio = rng.normal(0.001, 0.035, size=(n_months, n_assets))
    for i in range(n_assets):
        idio[:, i] += (i - n_assets / 2.0) * 0.0008
    ind_total = ff5_mat @ true_betas.T + idio + rf
    cols = [f"IND_{i:02d}" for i in range(n_assets)]
    return ff5, pd.DataFrame(ind_total, index=dates, columns=cols)


def test_future_tampering_invariance_baseline_signal_t2_lag() -> None:
    """Extreme tampering at t and t-1 must not affect row t; t-2 must affect row t."""
    ff5, ind = _make_synthetic_market()
    excess = ind.sub(ff5["RF"], axis=0)
    base_sig = compute_baseline_signal(excess, lookback=12, skip=1)

    # Extreme tampering on trailing 2 rows (t-1 and t) and corresponding factor rows.
    ff5_tampered = ff5.copy()
    ind_tampered = ind.copy()
    ff5_tampered.iloc[-2:, :5] = 50.0
    ind_tampered.iloc[-2:] = -0.95
    excess_tampered = ind_tampered.sub(ff5_tampered["RF"], axis=0)
    tampered_sig = compute_baseline_signal(excess_tampered, lookback=12, skip=1)

    # Entire historical window up through the final row t is bit-for-bit identical.
    pd.testing.assert_frame_equal(base_sig, tampered_sig, check_exact=True)

    # Tampering month t-2 MUST move row t, confirming exact shift(skip + 1) = 2 alignment.
    excess_t2 = excess.copy()
    excess_t2.iloc[-3] = 0.75
    sig_t2 = compute_baseline_signal(excess_t2, lookback=12, skip=1)
    assert not np.allclose(
        base_sig.iloc[-1].to_numpy(dtype=float),
        sig_t2.iloc[-1].to_numpy(dtype=float),
        equal_nan=True,
    )


def test_neutralization_geometry_constraints() -> None:
    """neutralize_weights_to_betas must yield net~0, gross=1, and std factor resid~0."""
    ff5, ind = _make_synthetic_market()
    excess = ind.sub(ff5["RF"], axis=0)
    sig = compute_baseline_signal(excess, lookback=12, skip=1)
    betas = estimate_factor_betas(
        excess_returns=excess.iloc[:72],
        factor_returns=ff5.iloc[:72],
        assets=list(excess.columns),
        min_obs=36,
    )
    w_raw = normalize_dollar_neutral(cross_sectional_zscore(sig).iloc[96])
    w_neut, max_std_resid = neutralize_weights_to_betas(w_raw, betas)

    assert abs(float(w_neut.sum())) < 1e-12
    assert abs(float(w_neut.abs().sum()) - 1.0) < 1e-12
    assert max_std_resid < 1e-12

    # Explicitly verify standardized factor loading residual matrix product.
    B = betas.loc[w_neut.index].to_numpy(dtype=float)
    B_std = (B - B.mean(axis=0)) / B.std(axis=0, ddof=1)
    resid_vec = B_std.T @ w_neut.to_numpy(dtype=float)
    np.testing.assert_allclose(resid_vec, 0.0, atol=1e-12)


def test_apply_vol_target_strict_lag_no_peeking() -> None:
    """apply_vol_target must not peek at current (t) or future volatility."""
    rng = np.random.default_rng(7)
    dates = pd.date_range("2008-01-31", periods=100, freq="ME")
    # Elevated volatility so leverage scale stays strictly below max_leverage=2.0.
    rets = pd.Series(rng.normal(0.005, 0.055, size=100), index=dates)

    # 1. Tampering future tail (t+1..end) must leave all outputs through t unchanged.
    cut = 80
    out_base = apply_vol_target(rets, target_vol_ann=0.10, lookback=24, max_leverage=2.0, embargo_periods=1)
    rets_future = rets.copy()
    rets_future.iloc[cut + 1 :] = 0.85
    out_future = apply_vol_target(rets_future, target_vol_ann=0.10, lookback=24, max_leverage=2.0, embargo_periods=1)
    pd.testing.assert_series_equal(
        out_base.loc[: dates[cut]],
        out_future.loc[: dates[cut]],
        check_exact=True,
    )

    # 2. Tampering t-1 (inside embargo=1) must not alter the implied leverage scale at t.
    r_at_t = rets.iloc[cut]
    assert abs(r_at_t) > 1e-6
    scale_base_t = float(out_base.loc[dates[cut]] / r_at_t)

    rets_embargo_mut = rets.copy()
    rets_embargo_mut.iloc[cut - 1] = 1.25
    out_embargo_mut = apply_vol_target(
        rets_embargo_mut, target_vol_ann=0.10, lookback=24, max_leverage=2.0, embargo_periods=1
    )
    scale_mut_t = float(out_embargo_mut.loc[dates[cut]] / r_at_t)
    assert scale_base_t == scale_mut_t

    # 3. Tampering t-2 (just before embargo) MUST alter the implied leverage scale at t.
    rets_lag2_mut = rets.copy()
    rets_lag2_mut.iloc[cut - 2] = 1.25
    out_lag2_mut = apply_vol_target(
        rets_lag2_mut, target_vol_ann=0.10, lookback=24, max_leverage=2.0, embargo_periods=1
    )
    scale_lag2_t = float(out_lag2_mut.loc[dates[cut]] / r_at_t)
    assert scale_base_t != scale_lag2_t


def test_cost_ladder_monotonicity_0_5_10_20_bps() -> None:
    """Net returns and net Sharpe must be monotonically non-increasing across 0/5/10/20 bps."""
    ff5, ind = _make_synthetic_market()
    costs = [0.0, 5.0, 10.0, 20.0]
    payload = run_rolling_oos_backtest(
        ff5=ff5,
        ind49=ind,
        cost_bps_list=costs,
        embargo_periods=1,
        train_months=72,
        test_months=12,
        beta_window=48,
        vol_lookback=24,
        target_vol_ann=0.10,
        max_leverage=2.0,
    )
    keys = ["0bps", "5bps", "10bps", "20bps"]
    for variant in ("Baseline", "Neutralized", "Vol-Targeted"):
        cs = payload["variants"][variant]["cost_sensitivity"]
        ann_rets = [cs[k]["ann_return_arith"] for k in keys]
        sharpes = [cs[k]["sharpe"] for k in keys]
        assert all(ann_rets[i] >= ann_rets[i + 1] for i in range(len(keys) - 1)), (
            f"{variant} net return not non-increasing: {ann_rets}"
        )
        assert all(sharpes[i] >= sharpes[i + 1] for i in range(len(keys) - 1)), (
            f"{variant} net Sharpe not non-increasing: {sharpes}"
        )

    # Also verify exact unit-level cost deduction on a constant-turnover synthetic schedule.
    dates = pd.date_range("2020-01-31", periods=12, freq="ME")
    w = pd.DataFrame(
        [[0.5 if i % 2 == 0 else -0.5, -0.5 if i % 2 == 0 else 0.5] for i in range(12)],
        index=dates,
        columns=["A", "B"],
    )
    r = pd.DataFrame(0.01, index=dates, columns=["A", "B"])
    r["A"] = [0.04 + (i % 3) * 0.006 if i % 2 == 0 else -0.02 - (i % 3) * 0.004 for i in range(12)]
    r["B"] = [-0.01 - (i % 3) * 0.003 if i % 2 == 0 else 0.03 + (i % 3) * 0.005 for i in range(12)]
    _, net_by_cost, to = evaluate_weight_schedule(w, r, costs)
    rets_ladder = [compute_performance_metrics(net_by_cost[k], to)["ann_return_arith"] for k in keys]
    sharpes_ladder = [compute_performance_metrics(net_by_cost[k], to)["sharpe"] for k in keys]
    for i in range(len(keys) - 1):
        assert rets_ladder[i] > rets_ladder[i + 1]
        assert sharpes_ladder[i] >= sharpes_ladder[i + 1]
    assert np.allclose(
        (net_by_cost["0bps"] - net_by_cost["10bps"]).to_numpy(),
        (2.0 * to * (10.0 / 10000.0)).to_numpy(),
        atol=1e-12,
    )
