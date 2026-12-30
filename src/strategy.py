"""Signal construction, FF5 factor neutralization, and volatility targeting.

Leakage & Lag Alignment Contract
--------------------------------
Every row indexed by month-end timestamp ``t`` holds quantities that are
*executable at the start of month ``t``* (i.e., end of month ``t-1``) to earn
the return realized *during* month ``t``:

- ``compute_baseline_signal(excess_returns, lookback=12, skip=1)``:
    At row ``t``, computes compounded excess return over months
    ``[t - lookback, ..., t - skip - 1]``. For the default 12-1 momentum
    (``lookback=12, skip=1``), row ``t`` uses strictly ``[t-12, ..., t-2]``,
    skipping the most recent month ``t-1`` (short-term reversal) and never
    touching ``t``.
- ``estimate_factor_betas(..., end_pos, window, min_obs)``:
    Called with ``end_pos <= t_pos - 1 - embargo_periods``, enforcing strict
    temporal isolation between beta estimation and OOS realization month ``t``.
- ``compute_vol_target_scale(returns, ..., embargo_periods)``:
    Applies ``.shift(1 + embargo_periods)`` to trailing realized volatility so
    the leverage multiplier applied in month ``t`` uses only returns through
    ``t - 1 - embargo_periods``.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

FF5_RISK_FACTORS = ["Mkt-RF", "SMB", "HML", "RMW", "CMA"]


def compute_baseline_signal(
    excess_returns: pd.DataFrame,
    lookback: int = 12,
    skip: int = 1,
) -> pd.DataFrame:
    """Compute lagged cross-sectional 12-1 cumulative excess return momentum.

    At index ``t`` (return earned during month ``t``), uses returns over
    ``[t - lookback, ..., t - skip - 1]`` via ``shift(skip + 1)``.
    """
    if lookback <= skip or lookback < 2 or skip < 0:
        raise ValueError(f"Invalid lookback={lookback}, skip={skip} for lagged signal.")
    window = lookback - skip
    log_rets = np.log1p(excess_returns.clip(lower=-0.999999))
    cum_ret = np.expm1(log_rets.rolling(window=window, min_periods=window).sum())
    # Explicit lag shift: (skip + 1) guarantees row t never observes t-skip..t.
    return cum_ret.shift(skip + 1)


def cross_sectional_zscore(signal: pd.DataFrame) -> pd.DataFrame:
    """Row-wise cross-sectional z-score (mean 0, std 1 over valid assets)."""
    centered = signal.sub(signal.mean(axis=1), axis=0)
    std = centered.std(axis=1, ddof=1).replace(0.0, np.nan)
    return centered.div(std, axis=0)


def normalize_dollar_neutral(weights: pd.Series) -> pd.Series:
    """Enforce exact dollar neutrality and unit gross leverage on a weight vector."""
    valid = weights.dropna()
    out = pd.Series(0.0, index=weights.index, dtype=float)
    if len(valid) < 2:
        return out
    centered = valid - valid.mean()
    gross = float(centered.abs().sum())
    if gross <= 1e-12 or not np.isfinite(gross):
        return out
    out.loc[centered.index] = centered / gross
    return out


def estimate_factor_betas(
    excess_returns: pd.DataFrame,
    factor_returns: pd.DataFrame,
    assets: list[str],
    min_obs: int = 24,
) -> pd.DataFrame:
    """Estimate OLS factor loadings (betas) for each asset on trailing window data.

    Parameters
    ----------
    excess_returns : pd.DataFrame
        Strictly trailing window of industry excess returns (already sliced <= end_date).
    factor_returns : pd.DataFrame
        Aligned trailing window of FF5 risk factors (columns = FF5_RISK_FACTORS).
    assets : list[str]
        Eligible asset universe (determined on training window only).
    min_obs : int
        Minimum non-NaN overlapping monthly observations required per asset.
    """
    X_all = factor_returns[FF5_RISK_FACTORS].to_numpy(dtype=float)
    betas = pd.DataFrame(np.nan, index=assets, columns=FF5_RISK_FACTORS, dtype=float)

    for asset in assets:
        if asset not in excess_returns.columns:
            continue
        y_all = excess_returns[asset].to_numpy(dtype=float)
        mask = np.isfinite(y_all) & np.all(np.isfinite(X_all), axis=1)
        if int(mask.sum()) < min_obs:
            continue
        y = y_all[mask]
        X = np.column_stack([np.ones(int(mask.sum())), X_all[mask]])
        coef, *_ = np.linalg.lstsq(X, y, rcond=None)
        betas.loc[asset, FF5_RISK_FACTORS] = coef[1:]

    return betas


def neutralize_weights_to_betas(
    raw_weights: pd.Series,
    betas: pd.DataFrame,
) -> tuple[pd.Series, float]:
    """Project raw weights onto the orthogonal complement of ``[1, betas]``.

    Standardizing beta columns before orthogonal projection improves numerical
    conditioning while preserving the exact same column space ``span(1, betas)``.

    Returns
    -------
    weights : pd.Series
        Dollar-neutral, factor-neutral, unit-gross weight vector.
    max_abs_exposure : float
        Maximum absolute residual standardized factor exposure ``|z_beta^T w|``.
    """
    valid_assets = raw_weights.dropna().index.intersection(betas.dropna(how="any").index)
    out = pd.Series(0.0, index=raw_weights.index, dtype=float)
    n_factors = betas.shape[1]
    if len(valid_assets) <= n_factors + 2:
        return out, float("nan")

    w = raw_weights.loc[valid_assets].to_numpy(dtype=float)
    B = betas.loc[valid_assets].to_numpy(dtype=float)

    # Standardize factor loadings across assets for well-conditioned projection.
    b_mean = B.mean(axis=0)
    b_std = B.std(axis=0, ddof=1)
    keep_cols = b_std > 1e-12
    B_std = (B[:, keep_cols] - b_mean[keep_cols]) / b_std[keep_cols]

    X = np.column_stack([np.ones(len(valid_assets)), B_std])
    coef, *_ = np.linalg.lstsq(X, w, rcond=None)
    w_proj = w - X @ coef

    gross = float(np.abs(w_proj).sum())
    if gross <= 1e-12 or not np.isfinite(gross):
        return out, float("nan")

    w_proj = w_proj / gross
    out.loc[valid_assets] = w_proj

    resid = np.abs(X[:, 1:].T @ w_proj) if X.shape[1] > 1 else np.array([0.0])
    max_abs_exposure = float(np.max(resid)) if resid.size else 0.0
    return out, max_abs_exposure


def neutralize_cross_section(
    signal: pd.DataFrame,
    exposures: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Cross-sectional z-score and optional static exposure neutralization."""
    z = cross_sectional_zscore(signal)
    if exposures is None:
        return z.apply(normalize_dollar_neutral, axis=1)
    rows = []
    for dt in z.index:
        w, _ = neutralize_weights_to_betas(z.loc[dt], exposures)
        rows.append(w)
    return pd.DataFrame(rows, index=z.index, columns=z.columns)


def compute_vol_target_scale(
    portfolio_returns: pd.Series,
    target_vol_ann: float = 0.10,
    lookback: int = 36,
    max_leverage: float = 2.0,
    min_periods: int = 24,
    embargo_periods: int = 1,
) -> pd.Series:
    """Compute lagged volatility-targeting leverage multipliers.

    With ``embargo_periods=1``, the scale applied to return month ``t`` uses
    realized volatility computed strictly over ``[t - 1 - embargo - lookback + 1,
    ..., t - 1 - embargo]`` (i.e., ``shift(1 + embargo_periods)``).
    """
    if embargo_periods < 0:
        raise ValueError(f"embargo_periods must be >= 0, got {embargo_periods}")
    shift_n = 1 + embargo_periods
    realized_vol = (
        portfolio_returns.rolling(window=lookback, min_periods=min_periods)
        .std(ddof=1)
        .shift(shift_n)
        * np.sqrt(12.0)
    )
    scale = (target_vol_ann / realized_vol.replace(0.0, np.nan)).clip(
        lower=0.0, upper=max_leverage
    )
    return scale


def apply_vol_target(
    portfolio_returns: pd.Series,
    target_vol_ann: float = 0.10,
    lookback: int = 36,
    max_leverage: float = 2.0,
    embargo_periods: int = 1,
) -> pd.Series:
    """Scale portfolio returns by lagged realized volatility (compat helper)."""
    scale = compute_vol_target_scale(
        portfolio_returns,
        target_vol_ann=target_vol_ann,
        lookback=lookback,
        max_leverage=max_leverage,
        embargo_periods=embargo_periods,
    )
    return (portfolio_returns * scale).dropna()
