"""Tests for the building blocks. Run with:  python -m pytest"""

import numpy as np
import pandas as pd
import pytest

from argenfour import config
from argenfour.baseline import manual_rule_forecast
from argenfour.evaluation import mape
from argenfour.features import add_demand_history
from argenfour.inventory import simulate_series


def _series(demand):
    n = len(demand)
    return pd.DataFrame({
        "week_start": pd.date_range("2018-01-01", periods=n, freq="7D"),
        "product_id": "P001", "store_id": "S01", "promo_flag": 0, "demand_units": demand,
    })


def test_mape_ignores_zero_demand_and_missing_forecast():
    assert mape([100, 0, 50], [90, 10, np.nan]) == pytest.approx(0.10)


def test_manual_rule_is_average_of_previous_four_weeks():
    df = _series([10, 20, 30, 40, 50, 60])
    f = manual_rule_forecast(df)
    assert f.iloc[:4].isna().all()
    assert f.iloc[4] == 25.0  # (10 + 20 + 30 + 40) / 4
    assert f.iloc[5] == 35.0


def test_features_never_use_the_week_being_forecast():
    df = add_demand_history(_series(list(range(1, 60))))
    row = df.iloc[55]  # demand that week = 56
    assert row["lag_1"] == 55
    assert row["roll_4"] == pytest.approx(np.mean([52, 53, 54, 55]))
    assert row["lag_52"] == 4


def test_inventory_balance_holds_every_week():
    rng = np.random.default_rng(0)
    demand = rng.integers(50, 150, size=30).astype(float)
    forecast = np.full(30, 100.0)
    out = simulate_series(demand, forecast, safety_stock=20)
    opening = np.concatenate([[np.ceil(100 + 20)], out["ending_stock"][:-1]])
    # stock at start + received - sold = stock at end
    assert np.allclose(opening + out["received_units"] - out["units_sold"], out["ending_stock"])
    assert np.allclose(out["units_sold"] + out["lost_sales_units"], demand)
    assert (out["ending_stock"] >= 0).all()


def test_orders_arrive_after_the_lead_time():
    out = simulate_series(np.full(5, 100.0), np.full(5, 100.0), safety_stock=0, lead_time=config.LEAD_TIME_WEEKS)
    assert np.allclose(out["received_units"][1:], out["order_units"][:-1])


@pytest.mark.skipif(not config.DATA_PATH.exists(), reason="dataset not present")
def test_published_dataset_matches_dashboard():
    from argenfour.data import load_published
    from argenfour.validate import published_kpis

    k = published_kpis(load_published())
    assert k["product_store_weeks"] == 9360
    assert k["mape_model"] == pytest.approx(0.1525, abs=1e-4)
    assert k["mape_manual"] == pytest.approx(0.1903, abs=1e-4)
    assert k["inventory_model"] == pytest.approx(24997.71, abs=0.01)
    assert k["inventory_manual"] == pytest.approx(30874.41, abs=0.01)
    assert k["stockout_model"] == pytest.approx(0.02746, abs=1e-5)
    assert k["future_units"] == pytest.approx(451002)
