"""Performance and risk metrics."""

from __future__ import annotations

from typing import NamedTuple

import numpy as np
import pandas as pd

from portfolio_optimization.config import TRADING_DAYS


class PortfolioPerformance(NamedTuple):
    """Annualized portfolio statistics."""

    annual_return: float
    volatility: float
    sharpe: float


def annualized_statistics(
    returns: pd.DataFrame,
) -> tuple[pd.Series, pd.DataFrame]:
    """Return annualized mean returns and covariance matrix."""
    return returns.mean() * TRADING_DAYS, returns.cov() * TRADING_DAYS


def portfolio_performance(
    weights: np.ndarray,
    mean_returns: np.ndarray,
    cov: np.ndarray,
    risk_free_rate: float,
) -> PortfolioPerformance:
    """Compute annual return, volatility and Sharpe ratio for given weights."""
    annual_return = float(weights @ mean_returns)
    volatility = float(np.sqrt(weights @ cov @ weights))
    sharpe = (annual_return - risk_free_rate) / volatility
    return PortfolioPerformance(annual_return, volatility, sharpe)


def max_drawdown(daily_returns: pd.Series) -> float:
    """Maximum peak-to-trough decline of the cumulative return series."""
    cumulative = (1 + daily_returns).cumprod()
    return float((cumulative / cumulative.cummax() - 1).min())


def series_metrics(daily_returns: pd.Series, risk_free_rate: float) -> dict:
    """Summary metrics for a series of daily portfolio returns."""
    annual_return = daily_returns.mean() * TRADING_DAYS
    volatility = daily_returns.std() * np.sqrt(TRADING_DAYS)
    return {
        "Ann. Return": annual_return,
        "Ann. Volatility": volatility,
        "Sharpe": (annual_return - risk_free_rate) / volatility,
        "Max Drawdown": max_drawdown(daily_returns),
        "Total Return": (1 + daily_returns).prod() - 1,
    }
