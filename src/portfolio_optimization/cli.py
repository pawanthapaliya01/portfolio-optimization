"""Command-line interface and pipeline orchestration."""

from __future__ import annotations

import argparse
import logging
from collections.abc import Sequence
from pathlib import Path

import pandas as pd
import seaborn as sns

from portfolio_optimization import plotting
from portfolio_optimization.backtest import run_backtest
from portfolio_optimization.config import DEFAULT_TICKERS, Config
from portfolio_optimization.data import compute_returns, load_prices
from portfolio_optimization.metrics import (
    annualized_statistics,
    portfolio_performance,
)
from portfolio_optimization.optimizers import (
    build_bounds,
    efficient_frontier,
    monte_carlo,
    optimize_all,
)

logger = logging.getLogger("portfolio_optimization")


def parse_args(argv: Sequence[str] | None = None) -> Config:
    """Parse command-line arguments into a :class:`Config`."""
    parser = argparse.ArgumentParser(description="Portfolio optimization toolkit.")
    parser.add_argument("--tickers", nargs="+", default=list(DEFAULT_TICKERS))
    parser.add_argument("--start", default="2018-01-01")
    parser.add_argument("--end", default=None)
    parser.add_argument("--rf", type=float, default=0.04, help="annual risk-free rate")
    parser.add_argument(
        "--max-weight", type=float, default=0.40, help="per-asset cap (1.0 = no cap)"
    )
    parser.add_argument("--train-frac", type=float, default=0.70)
    parser.add_argument("--simulations", type=int, default=10_000)
    parser.add_argument("--synthetic", action="store_true", help="use offline data")
    parser.add_argument("--out", type=Path, default=Path("portfolio_output"))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)

    if not 0.1 <= args.train_frac <= 0.9:
        parser.error("--train-frac must be between 0.1 and 0.9")
    return Config(
        tickers=tuple(args.tickers),
        start=args.start,
        end=args.end,
        risk_free_rate=args.rf,
        max_weight=args.max_weight,
        train_fraction=args.train_frac,
        n_simulations=args.simulations,
        synthetic=args.synthetic,
        output_dir=args.out,
        seed=args.seed,
    )


def run(config: Config) -> None:
    """Execute the full optimization pipeline."""
    config.output_dir.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid")

    prices = load_prices(
        config.tickers, config.start, config.end, config.synthetic, config.seed
    )
    returns = compute_returns(prices)
    logger.info(
        "Assets: %s | %s -> %s",
        list(returns.columns),
        returns.index[0].date(),
        returns.index[-1].date(),
    )

    # Full-sample optimization (allocation + frontier)
    mean_returns, cov = annualized_statistics(returns)
    mu, sigma = mean_returns.to_numpy(), cov.to_numpy()
    bounds = build_bounds(returns.shape[1], config.max_weight)
    weights = optimize_all(mu, sigma, config.risk_free_rate, bounds)

    weights_df = pd.DataFrame(weights, index=returns.columns)
    summary = pd.DataFrame(
        {
            name: portfolio_performance(w, mu, sigma, config.risk_free_rate)
            for name, w in weights.items()
        },
        index=["Return", "Volatility", "Sharpe"],
    ).T
    logger.info("Optimal weights (full sample):\n%s", weights_df.round(3))
    logger.info("In-sample performance:\n%s", summary.round(3))

    simulation = monte_carlo(
        mu, sigma, config.risk_free_rate, config.n_simulations, config.seed
    )
    frontier = efficient_frontier(mu, sigma, bounds, config.frontier_points)
    markers = {
        name: (row["Volatility"], row["Return"]) for name, row in summary.iterrows()
    }
    out = config.output_dir
    plotting.plot_efficient_frontier(
        simulation, frontier, markers, out / "efficient_frontier.png"
    )
    plotting.plot_weights(weights_df, out / "weights.png")
    plotting.plot_correlation(returns, out / "correlation.png")

    # Out-of-sample backtest
    result = run_backtest(returns, config)
    logger.info(
        "Backtest from %s (fixed weights, no rebalancing):\n%s",
        result.test_start.date(),
        result.metrics.round(3).to_string(),
    )
    plotting.plot_backtest(
        result.daily_returns, result.test_start, out / "backtest.png"
    )

    weights_df.to_csv(out / "weights.csv")
    summary.to_csv(out / "in_sample_summary.csv")
    result.metrics.to_csv(out / "backtest_metrics.csv")
    logger.info("Saved plots and CSVs to %s", out.resolve())


def main(argv: Sequence[str] | None = None) -> int:
    """Program entry point. Returns a process exit code."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
    try:
        run(parse_args(argv))
    except (ValueError, RuntimeError) as error:
        logger.error("%s", error)
        return 1
    return 0
