"""Gradient Boosting demand model.

Why Gradient Boosting:
  * it performs very well on tabular data of this size (thousands of rows);
  * it captures interactions without being told, for example "promotion AND
    large store" or "December AND beverages";
  * it trains in seconds and reports which inputs it relies on (feature
    importance), which makes it easy to explain to the business.

One model is trained for all products and stores together: they share
patterns (seasonality, promotion uplift), and the category and store size
features let it adjust the level for each one.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.model_selection import GroupKFold, cross_val_predict

from . import config


def train_model(train: pd.DataFrame) -> GradientBoostingRegressor:
    """Fit the model on rows that have every feature."""
    model = GradientBoostingRegressor(**config.MODEL_PARAMS)
    model.fit(train[config.FEATURES], train[config.TARGET])
    return model


def predict(model: GradientBoostingRegressor, rows: pd.DataFrame) -> np.ndarray:
    """Forecast demand in units, never negative, rounded to 0.1 unit."""
    forecast = model.predict(rows[config.FEATURES])
    return np.clip(forecast, 0, None).round(1)


def out_of_fold_forecast(train: pd.DataFrame, folds: int = config.CV_FOLDS) -> np.ndarray:
    """Forecast each training row with a model that did not see that week.

    The training weeks are split into `folds` groups; each group is forecast
    by a model trained on the others. Errors measured this way are honest
    estimates of the error on new data, and they size the safety stock.
    """
    oof = cross_val_predict(
        GradientBoostingRegressor(**config.MODEL_PARAMS),
        train[config.FEATURES], train[config.TARGET],
        groups=train["week_start"], cv=GroupKFold(n_splits=folds),
    )
    return np.clip(oof, 0, None).round(1)


def feature_importance(model: GradientBoostingRegressor) -> pd.DataFrame:
    """Share of the model's decisions explained by each input, largest first."""
    return (
        pd.DataFrame({"feature": config.FEATURES, "importance": model.feature_importances_})
        .sort_values("importance", ascending=False)
        .reset_index(drop=True)
    )
