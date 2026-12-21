"""The manual rule: the forecast the buyers used before the project.

For each product and store, next week's demand is assumed to equal the
average demand of the last 4 weeks. It reacts late to changes and does not
know when a promotion is coming, which is where the model gains the most.
"""

from __future__ import annotations

import pandas as pd

from . import config
from .features import SERIES


def manual_rule_forecast(sales: pd.DataFrame, window: int = config.MANUAL_RULE_WINDOW) -> pd.Series:
    """Average demand of the previous `window` weeks, rounded to 0.1 unit.

    Returns a Series aligned with `sales` (which must be sorted by product,
    store and week). The first `window` weeks of each series are NaN.
    """
    demand = sales.groupby(SERIES, sort=False)[config.TARGET]
    return demand.transform(lambda s: s.shift(1).rolling(window).mean()).round(1)
