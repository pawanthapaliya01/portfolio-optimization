"""Portfolio optimizers, efficient frontier and Monte Carlo simulation."""

from __future__ import annotations

import logging
from collections.abc import Callable, Sequence

import numpy as np
from scipy.optimize import minimize

from portfolio_optimization.metrics import portfolio_performance

logger = logging.getLogger(__name__)

Bounds = list[tuple[float, float]]
Objective = Callable[[np.ndarray], float]


def build_bounds(n_assets: int, max_weight: float) -> Bounds:
    """Create long-only bounds; the cap is raised to ``1/n`` if infeasible."""
    cap = max(max_weight, 1.0 / n_assets)
    return [(0.0, cap)] * n_assets


def _solve(
    objective: Objective,
    n_assets: int,
    bounds: Bounds,
    extra_constraints: Sequence[dict] = (),
) -> np.ndarray:
    """Minimize ``objective`` subject to fully-invested and extra constraints."""
    constraints = [
        {"type": "eq", "fun": lambda w: np.sum(w) - 1.0},
        *extra_constraints,
    ]
    result = minimize(
        objective,
        x0=np.full(n_assets, 1.0 / n_assets),
        method="SLSQP",
        bounds=bounds,
        constraints=constraints,
        options={"maxiter": 1000, "ftol": 1e-10},
    )
    if not result.success:
        logger.warning("Optimizer did not converge: %s", result.message)
    return result.x


def max_sharpe(
    mean_returns: np.ndarray,
    cov: np.ndarray,
    risk_free_rate: float,
    bounds: Bounds,
) -> np.ndarray:
    """Weights that maximize the Sharpe ratio."""

    def negative_sharpe(w: np.ndarray) -> float:
        return -portfolio_performance(w, mean_returns, cov, risk_free_rate).sharpe

    return _solve(negative_sharpe, len(mean_returns), bounds)


def min_volatility(cov: np.ndarray, bounds: Bounds) -> np.ndarray:
    """Weights that minimize portfolio volatility."""
    return _solve(lambda w: float(np.sqrt(w @ cov @ w)), len(cov), bounds)


def risk_parity(cov: np.ndarray, bounds: Bounds) -> np.ndarray:
    """Weights where every asset contributes equally to portfolio risk."""

    def risk_budget_error(w: np.ndarray) -> float:
        vol = np.sqrt(w @ cov @ w)
        contributions = w * (cov @ w) / vol
        return float(np.sum((contributions - vol / len(w)) ** 2))

    return _solve(risk_budget_error, len(cov), bounds)


def equal_weight(n_assets: int) -> np.ndarray:
    """Naive 1/N allocation."""
    return np.full(n_assets, 1.0 / n_assets)


def optimize_all(
    mean_returns: np.ndarray,
    cov: np.ndarray,
    risk_free_rate: float,
    bounds: Bounds,
) -> dict[str, np.ndarray]:
    """Run every strategy and return ``{name: weights}``."""
    return {
        "Max Sharpe": max_sharpe(mean_returns, cov, risk_free_rate, bounds),
        "Min Volatility": min_volatility(cov, bounds),
        "Risk Parity": risk_parity(cov, bounds),
        "Equal Weight": equal_weight(len(mean_returns)),
    }


def efficient_frontier(
    mean_returns: np.ndarray,
    cov: np.ndarray,
    bounds: Bounds,
    n_points: int = 40,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute the efficient frontier.

    Returns
    -------
    volatilities, returns : tuple of numpy.ndarray
    """
    n_assets = len(mean_returns)
    lowest = float(min_volatility(cov, bounds) @ mean_returns)
    best = _solve(lambda w: -float(w @ mean_returns), n_assets, bounds)
    highest = float(best @ mean_returns)

    volatilities, returns = [], []
    for target in np.linspace(lowest, highest, n_points):
        target_return = {
            "type": "eq",
            "fun": lambda w, t=target: w @ mean_returns - t,
        }
        w = _solve(lambda w: float(w @ cov @ w), n_assets, bounds, [target_return])
        returns.append(float(w @ mean_returns))
        volatilities.append(float(np.sqrt(w @ cov @ w)))
    return np.array(volatilities), np.array(returns)


def monte_carlo(
    mean_returns: np.ndarray,
    cov: np.ndarray,
    risk_free_rate: float,
    n_portfolios: int = 10_000,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Simulate random long-only portfolios.

    Returns
    -------
    returns, volatilities, sharpe_ratios : tuple of numpy.ndarray
    """
    rng = np.random.default_rng(seed)
    weights = rng.dirichlet(np.ones(len(mean_returns)), n_portfolios)
    returns = weights @ mean_returns
    volatilities = np.sqrt(np.einsum("ij,jk,ik->i", weights, cov, weights))
    return returns, volatilities, (returns - risk_free_rate) / volatilities
