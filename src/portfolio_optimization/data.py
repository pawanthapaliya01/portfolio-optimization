"""Price loading and return computation."""

from __future__ import annotations

import logging
from collections.abc import Sequence

import numpy as np
import pandas as pd

from portfolio_optimization.config import TRADING_DAYS

logger = logging.getLogger(__name__)


def generate_synthetic_prices(
    tickers: Sequence[str], seed: int = 42, years: int = 6
) -> pd.DataFrame:
    """Generate correlated synthetic price paths (for offline use and tests).

    Parameters
    ----------
    tickers : sequence of str
        Column names for the generated assets.
    seed : int
        Random seed.
    years : int
        Length of the history in years.

    Returns
    -------
    pandas.DataFrame
        Prices indexed by business day, one column per ticker.
    """
    rng = np.random.default_rng(seed)
    n_assets = len(tickers)
    mean = rng.uniform(0.04, 0.16, n_assets) / TRADING_DAYS
    vol = rng.uniform(0.12, 0.35, n_assets) / np.sqrt(TRADING_DAYS)
    corr = np.full((n_assets, n_assets), 0.3) + 0.7 * np.eye(n_assets)
    cov = np.outer(vol, vol) * corr
    dates = pd.bdate_range("2018-01-01", periods=TRADING_DAYS * years)
    daily = rng.multivariate_normal(mean, cov, size=len(dates))
    prices = 100 * np.exp(np.cumsum(daily, axis=0))
    return pd.DataFrame(prices, index=dates, columns=list(tickers))


def download_prices(
    tickers: Sequence[str], start: str, end: str | None
) -> pd.DataFrame:
    """Download adjusted close prices from Yahoo Finance.

    Tickers without data are dropped with a warning; rows with any missing
    value are removed so all assets share the same dates.
    """
    import yfinance as yf  # imported lazily so offline runs need no network

    data = yf.download(
        list(tickers), start=start, end=end, auto_adjust=True, progress=False
    )["Close"]
    if isinstance(data, pd.Series):
        data = data.to_frame(tickers[0])
    data = data.dropna(axis=1, how="all").dropna()

    missing = sorted(set(tickers) - set(data.columns))
    if missing:
        logger.warning("No data for %s; dropped.", missing)
    if data.shape[1] < 2:
        raise ValueError("At least two assets with price data are required.")
    return data


def load_prices(
    tickers: Sequence[str],
    start: str,
    end: str | None,
    synthetic: bool = False,
    seed: int = 42,
) -> pd.DataFrame:
    """Return a price DataFrame from Yahoo Finance or synthetic data."""
    if synthetic:
        return generate_synthetic_prices(tickers, seed=seed)
    return download_prices(tickers, start, end)


def compute_returns(prices: pd.DataFrame) -> pd.DataFrame:
    """Compute simple daily returns from prices."""
    return prices.pct_change().dropna()
