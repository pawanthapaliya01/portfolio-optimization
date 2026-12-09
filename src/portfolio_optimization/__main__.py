"""Allow ``python -m portfolio_optimization``."""

import sys

from portfolio_optimization.cli import main

if __name__ == "__main__":
    sys.exit(main())
