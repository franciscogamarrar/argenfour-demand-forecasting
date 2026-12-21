"""Metrics, with the same definitions as the Power BI measures behind the dashboard.

Forecast quality
    MAPE      average of |demand - forecast| / demand, over every
              product-store-week with demand > 0. Lower is better.
    Accuracy  1 - MAPE. Higher is better.

Inventory (one value per scenario)
    Inventory held     stock value at week end (units x unit cost), summed over
                       products and stores, averaged over the weeks.
    Stockout rate      share of product-store-weeks with lost sales.
    Fill rate          units sold / units demanded.
    Days of inventory  ending stock / units sold x 7.
    Weeks of cover     average of ending stock / demand.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from . import config


def mape(demand: pd.Series | np.ndarray, forecast: pd.Series | np.ndarray) -> float:
    """Mean absolute percentage error over rows with demand > 0 and a forecast."""
    d = np.asarray(demand, dtype=float)
    f = np.asarray(forecast, dtype=float)
    mask = (d > 0) & ~np.isnan(f)
    return float(np.mean(np.abs(d[mask] - f[mask]) / d[mask]))


def forecast_kpis(test: pd.DataFrame, model_col: str, manual_col: str) -> dict[str, float]:
    """Error and accuracy of both forecasts, overall and in promotion weeks."""
    promo = test[test["promo_flag"] == 1]
    m, b = mape(test[config.TARGET], test[model_col]), mape(test[config.TARGET], test[manual_col])
    return {
        "mape_model": m,
        "mape_manual": b,
        "mape_reduction": (b - m) / b,
        "accuracy_model": 1 - m,
        "accuracy_manual": 1 - b,
        "accuracy_gain_pts": ((1 - m) - (1 - b)) * 100,
        "promo_accuracy_model": 1 - mape(promo[config.TARGET], promo[model_col]),
        "promo_accuracy_manual": 1 - mape(promo[config.TARGET], promo[manual_col]),
    }


def inventory_kpis(sim: pd.DataFrame) -> dict[str, float]:
    """Inventory KPIs for one scenario."""
    weekly_stock = sim.groupby("week_start")["stock_value"].sum()
    with_demand = sim[sim[config.TARGET] > 0]
    return {
        "inventory_held": float(weekly_stock.mean()),
        "stockout_rate": float(sim["stockout_flag"].mean()),
        "fill_rate": float(sim["units_sold"].sum() / sim[config.TARGET].sum()),
        "days_of_inventory": float(sim["ending_stock"].sum() / sim["units_sold"].sum() * 7),
        "weeks_of_cover": float((with_demand["ending_stock"] / with_demand[config.TARGET]).mean()),
        "lost_sales_usd": float(sim["lost_sales_value"].sum()) if "lost_sales_value" in sim else float("nan"),
    }


def category_mape(test: pd.DataFrame, model_col: str, manual_col: str) -> pd.DataFrame:
    """MAPE of both forecasts by product category."""
    rows = []
    for category, g in test.groupby("category"):
        rows.append({
            "category": category,
            "mape_model": mape(g[config.TARGET], g[model_col]),
            "mape_manual": mape(g[config.TARGET], g[manual_col]),
        })
    return pd.DataFrame(rows)
