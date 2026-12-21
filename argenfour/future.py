"""Forecast the next 13 weeks (Q1 2020).

After the evaluation, the model is retrained on all the history (2018-2019)
and forecasts week by week into the future. Future demand is unknown, so each
week's forecast becomes the "demand history" (lags and rolling means) for the
weeks after it. This is called a recursive forecast.

Promotions for 2020 are not known yet, so we assume the same promotion
calendar as the same weeks of 2019.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from . import config
from .features import SERIES, add_calendar_and_attributes, training_rows
from .model import predict, train_model


def _history_features(history: np.ndarray) -> dict[str, float]:
    """Lags and rolling means for the week right after `history`."""
    return {
        "lag_1": history[-1],
        "lag_2": history[-2],
        "lag_52": history[-52],
        "roll_4": history[-4:].mean(),
        "roll_13": history[-13:].mean(),
    }


def forecast_future(features: pd.DataFrame, raw_sales: pd.DataFrame, products: pd.DataFrame,
                    stores: pd.DataFrame, calendar: pd.DataFrame,
                    horizon: int = config.FORECAST_HORIZON_WEEKS) -> pd.DataFrame:
    """Return one row per product, store and future week with the forecast."""
    years = sorted(features["year"].dropna().unique().astype(int))
    model = train_model(training_rows(features, years))

    last_week = raw_sales["week_start"].max()
    future_weeks = [last_week + pd.Timedelta(weeks=k) for k in range(1, horizon + 1)]
    prices = products.set_index("product_id")["unit_price"]

    rows = []
    for (product, store), g in raw_sales.sort_values("week_start").groupby(SERIES):
        history = g[config.TARGET].to_numpy(float)
        promo_by_week = dict(zip(g["week_start"], g["promo_flag"]))
        for week in future_weeks:
            row = {"week_start": week, "product_id": product, "store_id": store,
                   # Same promotion as the same week one year earlier (52 weeks back).
                   "promo_flag": int(promo_by_week.get(week - pd.Timedelta(weeks=52), 0))}
            row.update(_history_features(history))
            frame = add_calendar_and_attributes(pd.DataFrame([row]), products, stores, calendar)
            forecast = float(predict(model, frame)[0])
            history = np.append(history, forecast)  # the forecast becomes history
            row["forecast_units"] = forecast
            rows.append(row)

    out = pd.DataFrame(rows)[["week_start", "product_id", "store_id", "promo_flag", "forecast_units"]]
    out["forecast_value_usd"] = (out["forecast_units"] * out["product_id"].map(prices)).round(2)
    return out
