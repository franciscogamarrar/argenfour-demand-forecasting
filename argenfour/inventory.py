"""Inventory simulation: what happens on the shelf with a given forecast.

A better forecast is only valuable if it changes what is ordered. This module
replays 2019 week by week for every product and store with a simple, common
ordering policy (order-up-to):

    1. At the start of the week, the order placed `lead_time` weeks ago arrives.
    2. Customers buy: units sold = min(demand, stock available).
       Demand that cannot be served is a lost sale, and the week is a stockout.
    3. At the end of the week, the buyer orders up to a target:
           target = forecast for the weeks until the next order arrives
                    + safety stock
           order  = max(0, target - stock on hand - orders still in transit)

The safety stock protects against forecast error until the next order can
arrive (review period + lead time):
           safety stock = z x sigma x sqrt(review period + lead time)
where sigma is the standard deviation of the forecast error. A more accurate
forecast has a smaller sigma, so it needs less safety stock: that is how
better forecasts turn into less inventory.

The same policy is applied to both forecasts (manual rule and model), so the
only difference between the two scenarios is the forecast.
"""

from __future__ import annotations

from collections import deque

import numpy as np
import pandas as pd

from . import config
from .features import SERIES


def simulate_series(demand: np.ndarray, forecast: np.ndarray, safety_stock: float,
                    lead_time: int = config.LEAD_TIME_WEEKS) -> dict[str, np.ndarray]:
    """Replay one product in one store. Returns one array per output column."""
    n = len(demand)
    out = {k: np.zeros(n) for k in ("units_sold", "lost_sales_units", "ending_stock", "order_units", "received_units")}
    in_transit: deque[float] = deque([0.0] * lead_time)  # orders not yet received, oldest first

    # Opening stock: enough for the first week plus the safety stock.
    on_hand = float(np.ceil(forecast[0] + safety_stock))

    for t in range(n):
        received = in_transit.popleft()
        available = on_hand + received
        sold = min(demand[t], available)
        on_hand = available - sold

        # Forecast for the weeks the next order must cover. Past the last
        # forecast week, the last known forecast is repeated.
        cover = [forecast[min(t + k, n - 1)] for k in range(1, lead_time + 1)]
        target = sum(cover) + safety_stock
        order = max(0.0, float(np.ceil(target - on_hand - sum(in_transit))))
        in_transit.append(order)

        out["units_sold"][t] = sold
        out["lost_sales_units"][t] = demand[t] - sold
        out["ending_stock"][t] = on_hand
        out["order_units"][t] = order
        out["received_units"][t] = received
    return out


def safety_stock_by_series(errors: pd.DataFrame, z: float = config.SERVICE_LEVEL_Z,
                           review_period: int = config.REVIEW_PERIOD_WEEKS,
                           lead_time: int = config.LEAD_TIME_WEEKS) -> pd.Series:
    """z x sigma x sqrt(review period + lead time), per product and store.

    `errors` has product_id, store_id and `error` (demand - forecast) measured
    on a period *before* the one being simulated, on data the forecast had
    not seen (otherwise the error, and the safety stock, would be too small).
    """
    sigma = errors.groupby(SERIES)["error"].std()
    return (z * sigma * np.sqrt(review_period + lead_time)).rename("safety_stock")


def simulate(test: pd.DataFrame, forecast_col: str, safety_stock: pd.Series, products: pd.DataFrame,
             scenario: str) -> pd.DataFrame:
    """Simulate every product-store series of `test` and add value columns.

    Output columns follow the published fact_inventory_sim table.
    """
    prices = products.set_index("product_id")[["unit_cost", "unit_price"]]
    frames = []
    for (product, store), rows in test.sort_values("week_start").groupby(SERIES):
        ss = float(safety_stock.loc[(product, store)])
        sim = simulate_series(rows[config.TARGET].to_numpy(float), rows[forecast_col].to_numpy(float), ss)
        frame = rows[["week_start", "product_id", "store_id", config.TARGET]].copy()
        for col, values in sim.items():
            frame[col] = values
        frames.append(frame)

    df = pd.concat(frames, ignore_index=True)
    df["scenario"] = scenario
    df["stockout_flag"] = (df["lost_sales_units"] > 0).astype(int)
    df = df.join(prices, on="product_id")
    df["stock_value"] = (df["ending_stock"] * df["unit_cost"]).round(2)          # cash tied up in stock
    df["lost_sales_value"] = (df["lost_sales_units"] * df["unit_price"]).round(2)  # revenue not captured
    df["weeks_of_cover"] = np.where(df[config.TARGET] > 0, df["ending_stock"] / df[config.TARGET], 0).round(2)
    return df.drop(columns=["unit_cost", "unit_price"])
