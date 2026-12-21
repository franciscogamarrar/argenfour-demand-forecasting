"""Load the dataset.

The workbook in data/ holds a star schema:

    dim_product                  product_id, product_name, category, unit_cost, unit_price
    dim_store                    store_id, store_name, format
    dim_date                     week_start (Monday), year, month, week_of_year, quarter
    fact_sales_forecast          weekly demand and promotions per product and store,
                                 plus the published forecasts (manual rule and model)
    fact_inventory_sim           published inventory simulation (manual rule and model)
    fact_inventory_actual        the stock the stores actually held (baseline)
    fact_demand_forecast_future  published 13-week forecast (Q1 2020)

The pipeline only uses the *raw* inputs: the three dimensions plus weekly
demand and promotions. The published forecasts and simulations are loaded
separately, to compare against them.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from . import config


@dataclass
class RawData:
    """The inputs a real project would extract from the sales database."""

    products: pd.DataFrame
    stores: pd.DataFrame
    calendar: pd.DataFrame
    sales: pd.DataFrame  # week_start, product_id, store_id, promo_flag, demand_units


@dataclass
class PublishedResults:
    """The tables behind the dashboard, used to validate and compare."""

    sales_forecast: pd.DataFrame
    inventory_sim: pd.DataFrame
    inventory_actual: pd.DataFrame
    future_forecast: pd.DataFrame


def _read(path: Path, sheet: str) -> pd.DataFrame:
    df = pd.read_excel(path, sheet_name=sheet)
    if "week_start" in df.columns:
        df["week_start"] = pd.to_datetime(df["week_start"])
    return df


def load_raw(path: Path = config.DATA_PATH) -> RawData:
    """Load the raw inputs: dimensions plus weekly demand and promotions."""
    sales = _read(path, "fact_sales_forecast")
    sales = sales[["week_start", "product_id", "store_id", "promo_flag", "demand_units"]]
    return RawData(
        products=_read(path, "dim_product"),
        stores=_read(path, "dim_store"),
        calendar=_read(path, "dim_date"),
        sales=sales.sort_values(["product_id", "store_id", "week_start"]).reset_index(drop=True),
    )


def load_published(path: Path = config.DATA_PATH) -> PublishedResults:
    """Load the published forecasts and simulations (the dashboard's source)."""
    return PublishedResults(
        sales_forecast=_read(path, "fact_sales_forecast"),
        inventory_sim=_read(path, "fact_inventory_sim"),
        inventory_actual=_read(path, "fact_inventory_actual"),
        future_forecast=_read(path, "fact_demand_forecast_future"),
    )
