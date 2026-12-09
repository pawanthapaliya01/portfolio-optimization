"""Unit tests for the portfolio optimization package."""

import numpy as np
import pandas as pd
import pytest

from portfolio_optimization.backtest import run_backtest
from portfolio_optimization.config import Config
from portfolio_optimization.data import compute_returns, generate_synthetic_prices
from portfolio_optimization.metrics import (
    annualized_statistics,
    max_drawdown,
    portfolio_performance,
)
from portfolio_optimization.optimizers import (
    build_bounds,
    efficient_frontier,
    equal_weight,
    max_sharpe,
    min_volatility,
    risk_parity,
)

TICKERS = ["A", "B", "C", "D"]
RF = 0.03


@pytest.fixture(scope="module")
def returns() -> pd.DataFrame:
    return compute_returns(generate_synthetic_prices(TICKERS, seed=1))


@pytest.fixture(scope="module")
def stats(returns):
    mean_returns, cov = annualized_statistics(returns)
    return mean_returns.to_numpy(), cov.to_numpy()


def test_bounds_cap_is_feasible():
    bounds = build_bounds(n_assets=5, max_weight=0.05)
    assert bounds[0][1] == pytest.approx(0.2)


@pytest.mark.parametrize("strategy", ["sharpe", "minvol", "parity"])
def test_weights_are_valid(stats, strategy):
    mu, cov = stats
    bounds = build_bounds(len(mu), 0.6)
    weights = {
        "sharpe": lambda: max_sharpe(mu, cov, RF, bounds),
        "minvol": lambda: min_volatility(cov, bounds),
        "parity": lambda: risk_parity(cov, bounds),
    }[strategy]()
    assert weights.sum() == pytest.approx(1.0, abs=1e-6)
    assert (weights >= -1e-8).all()
    assert (weights <= 0.6 + 1e-8).all()


def test_max_sharpe_beats_equal_weight(stats):
    mu, cov = stats
    bounds = build_bounds(len(mu), 1.0)
    best = portfolio_performance(max_sharpe(mu, cov, RF, bounds), mu, cov, RF)
    naive = portfolio_performance(equal_weight(len(mu)), mu, cov, RF)
    assert best.sharpe >= naive.sharpe - 1e-9


def test_min_volatility_is_lowest(stats):
    mu, cov = stats
    bounds = build_bounds(len(mu), 1.0)
    low = portfolio_performance(min_volatility(cov, bounds), mu, cov, RF)
    naive = portfolio_performance(equal_weight(len(mu)), mu, cov, RF)
    assert low.volatility <= naive.volatility + 1e-9


def test_risk_parity_equalizes_risk_contributions(stats):
    _, cov = stats
    weights = risk_parity(cov, build_bounds(len(cov), 1.0))
    contributions = weights * (cov @ weights)
    assert np.allclose(contributions, contributions.mean(), rtol=1e-2)


def test_frontier_is_monotonic(stats):
    mu, cov = stats
    vols, rets = efficient_frontier(mu, cov, build_bounds(len(mu), 1.0), n_points=15)
    assert (np.diff(rets) >= -1e-9).all()
    assert (np.diff(vols) >= -1e-6).all()


def test_max_drawdown_known_value():
    series = pd.Series([0.10, -0.50, 0.10])
    assert max_drawdown(series) == pytest.approx(-0.5)


def test_backtest_shapes(returns):
    result = run_backtest(returns, Config(tickers=tuple(TICKERS), synthetic=True))
    assert list(result.daily_returns.columns) == [
        "Max Sharpe",
        "Min Volatility",
        "Risk Parity",
        "Equal Weight",
    ]
    assert len(result.daily_returns) == len(returns) - int(len(returns) * 0.7)
