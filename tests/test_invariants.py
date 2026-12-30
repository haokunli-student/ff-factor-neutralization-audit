"""Invariant unit tests for anti-leakage lag alignment, neutralization, and embargo.

Uses Python standard library ``unittest`` (also compatible with ``pytest``) so no
extra test dependencies are required.
"""

from __future__ import annotations

import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from src.backtest import run_rolling_oos_backtest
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


def _make_synthetic_panel(
    n_months: int = 200,
    n_assets: int = 16,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2000-01-31", periods=n_months, freq="ME")
    ff5_data = rng.normal(0.004, 0.03, size=(n_months, len(FF5_RISK_FACTORS)))
    rf = np.full((n_months, 1), 0.002)
    ff5 = pd.DataFrame(
        np.hstack([ff5_data, rf]),
        index=dates,
        columns=[*FF5_RISK_FACTORS, "RF"],
    )
    true_betas = rng.normal(0.0, 0.7, size=(n_assets, len(FF5_RISK_FACTORS)))
    true_betas[:, 0] += 1.0  # Realistic market beta around 1.0
    idio = rng.normal(0.0, 0.04, size=(n_months, n_assets))
    ind_excess = ff5_data @ true_betas.T + idio
    ind_total = ind_excess + rf
    cols = [f"IND_{i:02d}" for i in range(n_assets)]
    return ff5, pd.DataFrame(ind_total, index=dates, columns=cols)


class TestFactorAuditInvariants(unittest.TestCase):
    def setUp(self) -> None:
        self.ff5, self.ind = _make_synthetic_panel()
        self.excess = self.ind.sub(self.ff5["RF"], axis=0)

    def test_signal_strict_lag_no_lookahead_12_1(self) -> None:
        sig = compute_baseline_signal(self.excess, lookback=12, skip=1)

        # Mutating t and t-1 must NOT change signal executable for month t.
        ex_future = self.excess.copy()
        ex_future.iloc[-2:] = 9.99
        sig_future = compute_baseline_signal(ex_future, lookback=12, skip=1)
        np.testing.assert_allclose(
            sig.iloc[-1].to_numpy(dtype=float),
            sig_future.iloc[-1].to_numpy(dtype=float),
            equal_nan=True,
            rtol=0.0,
            atol=0.0,
        )

        # Mutating t-2 MUST change signal executable for month t.
        ex_t2 = self.excess.copy()
        ex_t2.iloc[-3] = 0.50
        sig_t2 = compute_baseline_signal(ex_t2, lookback=12, skip=1)
        self.assertFalse(
            np.allclose(
                sig.iloc[-1].to_numpy(dtype=float),
                sig_t2.iloc[-1].to_numpy(dtype=float),
                equal_nan=True,
            )
        )

    def test_signal_skip_zero_blocks_contemporaneous_month(self) -> None:
        sig = compute_baseline_signal(self.excess, lookback=6, skip=0)
        ex_t = self.excess.copy()
        ex_t.iloc[-1] = 0.80
        sig_t = compute_baseline_signal(ex_t, lookback=6, skip=0)
        np.testing.assert_allclose(
            sig.iloc[-1].to_numpy(dtype=float),
            sig_t.iloc[-1].to_numpy(dtype=float),
            equal_nan=True,
        )

        ex_t1 = self.excess.copy()
        ex_t1.iloc[-2] = 0.80
        sig_t1 = compute_baseline_signal(ex_t1, lookback=6, skip=0)
        self.assertFalse(
            np.allclose(
                sig.iloc[-1].to_numpy(dtype=float),
                sig_t1.iloc[-1].to_numpy(dtype=float),
                equal_nan=True,
            )
        )

    def test_neutralization_orthogonality_and_leverage(self) -> None:
        sig = compute_baseline_signal(self.excess, lookback=12, skip=1)
        betas = estimate_factor_betas(
            excess_returns=self.excess.iloc[:60],
            factor_returns=self.ff5.iloc[:60],
            assets=list(self.excess.columns),
            min_obs=36,
        )
        z_row = cross_sectional_zscore(sig).iloc[72]
        w_raw = normalize_dollar_neutral(z_row)
        w_neut, max_std_resid = neutralize_weights_to_betas(w_raw, betas)

        self.assertAlmostEqual(float(w_raw.sum()), 0.0, places=12)
        self.assertAlmostEqual(float(w_raw.abs().sum()), 1.0, places=12)
        self.assertAlmostEqual(float(w_neut.sum()), 0.0, places=12)
        self.assertAlmostEqual(float(w_neut.abs().sum()), 1.0, places=12)
        self.assertLess(max_std_resid, 1e-12)

        # Raw beta exposure (not just standardized) must also be orthogonal.
        raw_beta_exp = np.abs(betas.to_numpy(dtype=float).T @ w_neut.to_numpy(dtype=float))
        self.assertLess(float(np.max(raw_beta_exp)), 1e-12)

    def test_vol_target_scale_embargo_lag(self) -> None:
        port_ret = self.excess.mean(axis=1)
        embargo = 2
        scale = compute_vol_target_scale(
            port_ret, target_vol_ann=0.10, lookback=24, max_leverage=2.0, min_periods=18, embargo_periods=embargo
        )

        # Mutating t, t-1, ..., t-embargo must NOT change scale at t.
        ret_mut = port_ret.copy()
        ret_mut.iloc[-(embargo + 1) :] = 0.75
        scale_mut = compute_vol_target_scale(
            ret_mut, target_vol_ann=0.10, lookback=24, max_leverage=2.0, min_periods=18, embargo_periods=embargo
        )
        self.assertEqual(float(scale.iloc[-1]), float(scale_mut.iloc[-1]))

        # Mutating t - 1 - embargo MUST change scale (when not already saturated at cap).
        ret_high = port_ret * 2.5
        s_base = compute_vol_target_scale(
            ret_high, target_vol_ann=0.10, lookback=24, max_leverage=2.0, min_periods=18, embargo_periods=embargo
        )
        ret_high_mut = ret_high.copy()
        ret_high_mut.iloc[-(embargo + 2)] = 1.50
        s_high_mut = compute_vol_target_scale(
            ret_high_mut, target_vol_ann=0.10, lookback=24, max_leverage=2.0, min_periods=18, embargo_periods=embargo
        )
        self.assertNotEqual(float(s_base.iloc[-1]), float(s_high_mut.iloc[-1]))
        self.assertLessEqual(float(scale.dropna().max()), 2.0 + 1e-12)
        self.assertGreaterEqual(float(scale.dropna().min()), 0.0)

    def test_rolling_oos_embargo_isolation_and_cost_monotonicity(self) -> None:
        for embargo in (1, 3):
            payload = run_rolling_oos_backtest(
                ff5=self.ff5,
                ind49=self.ind,
                cost_bps_list=[0.0, 5.0, 10.0, 20.0],
                embargo_periods=embargo,
                train_months=72,
                test_months=12,
                beta_window=48,
                vol_lookback=24,
                target_vol_ann=0.10,
                max_leverage=2.0,
            )
            chk = payload["audit_checks"]
            self.assertTrue(chk["all_folds_embargo_verified"])
            self.assertLess(chk["neutralized_max_abs_net_weight"], 1e-12)
            self.assertLess(chk["neutralized_max_gross_deviation"], 1e-12)
            self.assertLess(chk["neutralized_max_ex_ante_std_beta_exposure"], 1e-12)

            for key in ("first", "last"):
                f = payload["folds_preview"][key]
                self.assertLess(f["train_end"], f["embargo_start"])
                self.assertLessEqual(f["embargo_start"], f["embargo_end"])
                self.assertLess(f["embargo_end"], f["test_start"])

            for vname in ("Baseline", "Neutralized", "Vol-Targeted"):
                cs = payload["variants"][vname]["cost_sensitivity"]
                r0 = cs["0bps"]["ann_return_arith"]
                r5 = cs["5bps"]["ann_return_arith"]
                r10 = cs["10bps"]["ann_return_arith"]
                r20 = cs["20bps"]["ann_return_arith"]
                self.assertGreater(r0, r5)
                self.assertGreater(r5, r10)
                self.assertGreater(r10, r20)

    def test_negative_embargo_raises(self) -> None:
        with self.assertRaises(ValueError):
            run_rolling_oos_backtest(self.ff5, self.ind, embargo_periods=-1)
        with self.assertRaises(ValueError):
            compute_vol_target_scale(self.excess.mean(axis=1), embargo_periods=-1)

    def test_real_cached_data_invariants_if_present(self) -> None:
        data_dir = Path("data")
        if not (data_dir / "ff5_monthly.csv").exists() or not (data_dir / "ind49_vw_monthly.csv").exists():
            self.skipTest("Local data/ cache not present.")
        ff5, ind = load_local_data(data_dir)
        self.assertTrue(ff5.index.is_monotonic_increasing)
        self.assertTrue(ind.index.is_monotonic_increasing)
        self.assertEqual(int(ff5.isna().sum().sum()), 0)

        ex = ind.sub(ff5["RF"], axis=0)
        sig = compute_baseline_signal(ex, lookback=12, skip=1)
        ex_mut = ex.copy()
        ex_mut.iloc[-2:] = 9.99
        sig_mut = compute_baseline_signal(ex_mut, lookback=12, skip=1)
        np.testing.assert_allclose(
            sig.iloc[-1].to_numpy(dtype=float),
            sig_mut.iloc[-1].to_numpy(dtype=float),
            equal_nan=True,
        )


if __name__ == "__main__":
    unittest.main()
