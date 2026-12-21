"""Feature engineering.

Turns the weekly sales table into one row per product-store-week with the
inputs listed in config.FEATURES. Every feature only uses information
available *before* the week being forecast: lags and rolling means are
shifted by one week, so the model never sees the demand it has to predict.
"""

from __future__ import annotations

import pandas as pd

from . import config

SERIES = ["product_id", "store_id"]


def add_demand_history(df: pd.DataFrame) -> pd.DataFrame:
    """Add lags and rolling means of demand, per product and store.

    The input must be sorted by product, store and week. Rows at the start of
    each series get NaN where there is not enough history yet.
    """
    df = df.copy()
    demand = df.groupby(SERIES, sort=False)[config.TARGET]
    df["lag_1"] = demand.shift(1)
    df["lag_2"] = demand.shift(2)
    df["lag_52"] = demand.shift(52)
    # shift(1) first: the average of the 4 weeks *before* this one.
    df["roll_4"] = demand.transform(lambda s: s.shift(1).rolling(4).mean())
    df["roll_13"] = demand.transform(lambda s: s.shift(1).rolling(13).mean())
    return df


def add_calendar_and_attributes(df: pd.DataFrame, products: pd.DataFrame, stores: pd.DataFrame,
                                calendar: pd.DataFrame) -> pd.DataFrame:
    """Add week of year and month (from dim_date), category and store size."""
    cal = calendar[["week_start", "week_of_year", "month", "year"]]
    df = df.merge(cal, on="week_start", how="left")

    categories = sorted(products["category"].unique())
    cat_code = {c: i for i, c in enumerate(categories)}
    df = df.merge(products[["product_id", "category"]], on="product_id", how="left")
    df["cat_code"] = df["category"].map(cat_code)

    df = df.merge(stores[["store_id", "format"]], on="store_id", how="left")
    df["size_factor"] = df["format"].map(config.STORE_SIZE_FACTOR)
    return df


def build_features(sales: pd.DataFrame, products: pd.DataFrame, stores: pd.DataFrame,
                   calendar: pd.DataFrame) -> pd.DataFrame:
    """Full feature table: one row per product-store-week."""
    df = sales.sort_values(SERIES + ["week_start"]).reset_index(drop=True)
    df = add_demand_history(df)
    df = add_calendar_and_attributes(df, products, stores, calendar)
    return df.sort_values(SERIES + ["week_start"]).reset_index(drop=True)


def training_rows(features: pd.DataFrame, years: list[int]) -> pd.DataFrame:
    """Rows the model can learn from.

    In the first year of data, "same week last year" (lag_52) does not exist
    yet. Instead of losing the whole year, we use the 13-week average as a
    stand-in for it. Rows without the 13 weeks of history are dropped.
    """
    train = features[features["year"].isin(years)].copy()
    train["lag_52"] = train["lag_52"].fillna(train["roll_13"])
    return train.dropna(subset=config.FEATURES)
