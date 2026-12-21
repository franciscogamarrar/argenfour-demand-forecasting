"""End-to-end pipeline.

    python -m argenfour.pipeline

Steps
    1. Load the raw data (dimensions, weekly demand, promotions).
    2. Build the features.
    3. Forecast 2019 with the manual rule (average of the last 4 weeks).
    4. Train the Gradient Boosting model on 2018 and forecast 2019.
    5. Measure forecast error for both.
    6. Simulate 2019 inventory with each forecast and measure the impact.
    7. Retrain on 2018-2019 and forecast the next 13 weeks.
    8. Save every table to outputs/ and print a report that compares the
       results with the published dataset behind the dashboard.
"""

from __future__ import annotations

import json

import pandas as pd

from . import config
from .baseline import manual_rule_forecast
from .data import load_published, load_raw
from .evaluation import category_mape, forecast_kpis, inventory_kpis
from .features import build_features, training_rows
from .future import forecast_future
from .inventory import safety_stock_by_series, simulate
from .model import feature_importance, out_of_fold_forecast, predict, train_model


def step(n: int, text: str) -> None:
    print(f"\n[{n}/8] {text}")


def run() -> dict:
    step(1, "Loading raw data")
    raw = load_raw()
    print(f"      {raw.sales['product_id'].nunique()} products x {raw.sales['store_id'].nunique()} stores x "
          f"{raw.sales['week_start'].nunique()} weeks = {len(raw.sales):,} rows")

    step(2, "Building features")
    features = build_features(raw.sales, raw.products, raw.stores, raw.calendar)

    step(3, "Manual rule forecast (average of the last 4 weeks)")
    features["forecast_manual"] = manual_rule_forecast(features)

    step(4, f"Training Gradient Boosting on {config.TRAIN_YEAR}, forecasting {config.TEST_YEAR}")
    train = training_rows(features, [config.TRAIN_YEAR])
    model = train_model(train)
    test = features[features["year"] == config.TEST_YEAR].copy()
    test["forecast_model"] = predict(model, test)
    importance = feature_importance(model)
    print(f"      trained on {len(train):,} rows, tested on {len(test):,} rows")

    step(5, "Measuring forecast error")
    fk = forecast_kpis(test, "forecast_model", "forecast_manual")
    print(f"      MAPE model {fk['mape_model']:.1%} vs manual rule {fk['mape_manual']:.1%}")

    step(6, "Simulating 2019 inventory with each forecast")
    # Safety stock comes from each forecast's error in the training year, so the
    # simulation of 2019 does not use any 2019 information. The model's error is
    # measured on weeks it did not train on (out-of-fold), like the manual rule's.
    past = train.copy()
    past["forecast_model"] = out_of_fold_forecast(train)
    ss_model = safety_stock_by_series(past.assign(error=past[config.TARGET] - past["forecast_model"]))
    ss_manual = safety_stock_by_series(past.assign(error=past[config.TARGET] - past["forecast_manual"]))
    sim = pd.concat([
        simulate(test, "forecast_model", ss_model, raw.products, config.SCENARIO_MODEL),
        simulate(test, "forecast_manual", ss_manual, raw.products, config.SCENARIO_MANUAL),
    ], ignore_index=True)
    ik = {s: inventory_kpis(g) for s, g in sim.groupby("scenario")}

    step(7, f"Retraining on all history and forecasting the next {config.FORECAST_HORIZON_WEEKS} weeks")
    future = forecast_future(features, raw.sales, raw.products, raw.stores, raw.calendar)

    step(8, "Saving outputs")
    config.OUTPUT_DIR.mkdir(exist_ok=True)
    cols = ["week_start", "product_id", "store_id", "promo_flag", config.TARGET, "forecast_manual", "forecast_model"]
    test[cols].rename(columns={"forecast_manual": "forecast_before"}).to_csv(config.OUTPUT_DIR / "fact_sales_forecast_2019.csv", index=False)
    sim.to_csv(config.OUTPUT_DIR / "fact_inventory_sim.csv", index=False)
    future.to_csv(config.OUTPUT_DIR / "fact_demand_forecast_future.csv", index=False)
    importance.to_csv(config.OUTPUT_DIR / "model_feature_importance.csv", index=False)
    category_mape(test, "forecast_model", "forecast_manual").to_csv(config.OUTPUT_DIR / "mape_by_category.csv", index=False)

    results = {
        "forecast": fk,
        "inventory": ik,
        "future": {"units": float(future["forecast_units"].sum()), "usd": float(future["forecast_value_usd"].sum())},
    }
    (config.OUTPUT_DIR / "kpi_summary.json").write_text(json.dumps(results, indent=2))
    print(f"      written to {config.OUTPUT_DIR}")

    report(results, importance)
    return results


def report(results: dict, importance: pd.DataFrame) -> None:
    """Print this run next to the published figures shown in the dashboard."""
    from .validate import published_kpis

    pub = published_kpis(load_published())
    fk, ik, fut = results["forecast"], results["inventory"], results["future"]
    m, b = ik[config.SCENARIO_MODEL], ik[config.SCENARIO_MANUAL]
    lines = [
        ("Forecast error (MAPE), model", f"{fk['mape_model']:.1%}", f"{pub['mape_model']:.1%}"),
        ("Forecast error (MAPE), manual rule", f"{fk['mape_manual']:.1%}", f"{pub['mape_manual']:.1%}"),
        ("Forecast accuracy, model", f"{fk['accuracy_model']:.0%}", f"{pub['accuracy_model']:.0%}"),
        ("Promo-week accuracy, model", f"{fk['promo_accuracy_model']:.0%}", f"{pub['promo_accuracy_model']:.0%}"),
        ("Promo-week accuracy, manual rule", f"{fk['promo_accuracy_manual']:.0%}", f"{pub['promo_accuracy_manual']:.0%}"),
        ("Inventory held, model (USD/week)", f"${m['inventory_held']:,.0f}", f"${pub['inventory_model']:,.0f}"),
        ("Inventory held, manual rule (USD/week)", f"${b['inventory_held']:,.0f}", f"${pub['inventory_manual']:,.0f}"),
        ("Inventory reduction vs. manual rule", f"{1 - m['inventory_held'] / b['inventory_held']:.0%}", f"{pub['inventory_reduction']:.0%}"),
        ("Stockout rate, model", f"{m['stockout_rate']:.2%}", f"{pub['stockout_model']:.2%}"),
        ("Stockout rate, manual rule", f"{b['stockout_rate']:.2%}", f"{pub['stockout_manual']:.2%}"),
        ("Next 13 weeks, units", f"{fut['units']:,.0f}", f"{pub['future_units']:,.0f}"),
        ("Next 13 weeks, USD", f"${fut['usd']:,.0f}", f"${pub['future_usd']:,.0f}"),
    ]
    width = max(len(l[0]) for l in lines)
    print("\n" + "=" * (width + 30))
    print(f"{'Result':<{width}}  {'This run':>12}  {'Published':>12}")
    print("-" * (width + 30))
    for name, mine, theirs in lines:
        print(f"{name:<{width}}  {mine:>12}  {theirs:>12}")
    print("=" * (width + 30))
    print("Top features:", ", ".join(f"{r.feature} ({r.importance:.0%})" for r in importance.head(4).itertuples()))


if __name__ == "__main__":
    run()
