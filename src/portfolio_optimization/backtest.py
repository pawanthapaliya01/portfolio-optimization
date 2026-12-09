"""Out-of-sample backtest."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from portfolio_optimization.config import Config
from portfolio_optimization.metrics import annualized_statistics, series_metrics
from portfolio_optimization.optimizers import build_bounds, optimize_all


@dataclass(frozen=True)
class BacktestResult:
    """Container for backtest outputs."""

    weights: pd.DataFrame
    daily_returns: pd.DataFrame
    metrics: pd.DataFrame
    test_start: pd.Timestamp


def run_backtest(returns: pd.DataFrame, config: Config) -> BacktestResult:
    """Fit weights on the training window and evaluate on the unseen window.

    Weights are held fixed over the test period (no rebalancing).
    """
    split = int(len(returns) * config.train_fraction)
    train, test = returns.iloc[:split], returns.iloc[split:]

    mean_returns, cov = annualized_statistics(train)
    bounds = build_bounds(returns.shape[1], config.max_weight)
    weights = optimize_all(
        mean_returns.to_numpy(),
        cov.to_numpy(),
        config.risk_free_rate,
        bounds,
    )

    weights_df = pd.DataFrame(weights, index=returns.columns)
    daily = pd.DataFrame({name: test @ w for name, w in weights.items()})
    metrics = pd.DataFrame(
        {name: series_metrics(daily[name], config.risk_free_rate) for name in daily}
    ).T
    return BacktestResult(weights_df, daily, metrics, test.index[0])
