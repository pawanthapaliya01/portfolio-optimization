# Portfolio Optimization

Mean-variance portfolio optimization in Python: Monte Carlo simulation, efficient
frontier, four allocation strategies (max Sharpe, min volatility, risk parity,
equal weight) and an out-of-sample backtest.

## Project layout

```
portfolio-optimization/
├── pyproject.toml
├── requirements.txt
├── README.md
├── src/portfolio_optimization/
│   ├── __init__.py
│   ├── __main__.py      # python -m portfolio_optimization
│   ├── cli.py           # argument parsing + pipeline
│   ├── config.py        # Config dataclass, constants
│   ├── data.py          # price download / synthetic data / returns
│   ├── metrics.py       # Sharpe, drawdown, annualized stats
│   ├── optimizers.py    # strategies, frontier, Monte Carlo
│   ├── backtest.py      # train/test evaluation
│   └── plotting.py      # figures
└── tests/test_portfolio.py
```

## Install

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
```

## Run

```bash
portfolio-optimize                                   # default tickers
portfolio-optimize --tickers AAPL MSFT GLD TLT --start 2019-01-01 --max-weight 0.5
portfolio-optimize --synthetic                       # no internet needed
python -m portfolio_optimization --help
```

Outputs (plots and CSVs) are written to `portfolio_output/`.

## Develop

```bash
pytest                      # tests
black src tests             # format
isort src tests             # sort imports
flake8 src tests            # lint
```

## Notes

- Long-only, fully invested, per-asset weight cap (`--max-weight`).
- Max-Sharpe is sensitive to expected-return estimates; the cap limits extreme bets.
- The backtest fits weights on the first `--train-frac` of the data and holds
  them fixed on the rest (no rebalancing, no transaction costs).
- Educational code, not investment advice.
