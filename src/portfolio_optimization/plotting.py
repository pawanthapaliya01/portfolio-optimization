"""Plotting helpers. Every function saves a figure to ``path``."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

_MARKERS = (("*", "red"), ("P", "blue"), ("D", "orange"), ("X", "black"))


def plot_efficient_frontier(
    simulation: tuple[np.ndarray, np.ndarray, np.ndarray],
    frontier: tuple[np.ndarray, np.ndarray],
    strategies: dict[str, tuple[float, float]],
    path: Path,
) -> None:
    """Scatter of random portfolios, frontier curve and strategy markers.

    ``strategies`` maps a name to ``(volatility, annual_return)``.
    """
    returns, volatilities, sharpes = simulation
    fig, ax = plt.subplots(figsize=(10, 6.5))
    scatter = ax.scatter(volatilities, returns, c=sharpes, cmap="viridis", s=8)
    fig.colorbar(scatter, label="Sharpe ratio")
    ax.plot(*frontier, "r--", linewidth=2, label="Efficient frontier")
    for (name, (vol, ret)), (marker, color) in zip(strategies.items(), _MARKERS):
        ax.scatter(
            vol, ret, marker=marker, s=250, c=color, edgecolor="white", label=name
        )
    ax.set(
        xlabel="Annualized volatility",
        ylabel="Annualized return",
        title="Efficient Frontier",
    )
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_weights(weights: pd.DataFrame, path: Path) -> None:
    """Grouped bar chart of weights per strategy."""
    ax = weights.T.plot(kind="bar", figsize=(11, 6), width=0.8)
    ax.set(ylabel="Weight", title="Portfolio Weights by Strategy")
    plt.xticks(rotation=0)
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


def plot_correlation(returns: pd.DataFrame, path: Path) -> None:
    """Heatmap of the daily-return correlation matrix."""
    plt.figure(figsize=(8, 6.5))
    sns.heatmap(returns.corr(), annot=True, fmt=".2f", cmap="coolwarm", center=0)
    plt.title("Correlation of Daily Returns")
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


def plot_backtest(
    daily_returns: pd.DataFrame, test_start: pd.Timestamp, path: Path
) -> None:
    """Growth of $1 for each strategy over the test period."""
    ax = (1 + daily_returns).cumprod().plot(figsize=(11, 6), linewidth=2)
    ax.set(
        title=f"Out-of-sample Backtest (from {test_start.date()})",
        ylabel="Growth of $1",
    )
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()
