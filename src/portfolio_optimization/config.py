"""Configuration and constants."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

TRADING_DAYS = 252
DEFAULT_TICKERS = ("AAPL", "MSFT", "JPM", "XOM", "JNJ", "PG", "GLD", "TLT")


@dataclass(frozen=True)
class Config:
    """Run configuration for the optimization pipeline.

    Attributes
    ----------
    tickers : tuple of str
        Asset tickers to include.
    start, end : str or None
        Date range (``YYYY-MM-DD``) for the price download.
    risk_free_rate : float
        Annual risk-free rate used in the Sharpe ratio.
    max_weight : float
        Maximum weight per asset (1.0 means no cap).
    train_fraction : float
        Fraction of observations used for fitting in the backtest.
    n_simulations : int
        Number of random portfolios for the Monte Carlo cloud.
    frontier_points : int
        Number of points on the efficient frontier.
    synthetic : bool
        Use generated data instead of downloading prices.
    output_dir : Path
        Directory for plots and CSV files.
    seed : int
        Random seed for reproducibility.
    """

    tickers: tuple[str, ...] = DEFAULT_TICKERS
    start: str = "2018-01-01"
    end: str | None = None
    risk_free_rate: float = 0.04
    max_weight: float = 0.40
    train_fraction: float = 0.70
    n_simulations: int = 10_000
    frontier_points: int = 40
    synthetic: bool = False
    output_dir: Path = Path("portfolio_output")
    seed: int = 42
