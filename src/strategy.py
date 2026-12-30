"""Signal construction, neutralization, and volatility targeting stubs."""

import numpy as np
import pandas as pd


def compute_baseline_signal(returns: pd.DataFrame, lookback: int = 12) -> pd.DataFrame:
    """Compute a simple trailing return signal (placeholder)."""
    return returns.rolling(lookback).mean().shift(1)


def neutralize_cross_section(signal: pd.DataFrame, exposures: pd.DataFrame | None = None) -> pd.DataFrame:
    """Cross-sectional z-score / optional exposure neutralization (placeholder)."""
    centered = signal.sub(signal.mean(axis=1), axis=0)
    std = centered.std(axis=1).replace(0.0, np.nan)
    return centered.div(std, axis=0)


def apply_vol_target(
    portfolio_returns: pd.Series,
    target_vol_ann: float = 0.10,
    lookback: int = 36,
    max_leverage: float = 2.0,
) -> pd.Series:
    """Scale portfolio returns by lagged realized volatility (placeholder)."""
    realized_vol = portfolio_returns.rolling(lookback).std().shift(1) * np.sqrt(12.0)
    scale = (target_vol_ann / realized_vol.replace(0.0, np.nan)).clip(upper=max_leverage)
    return portfolio_returns * scale
