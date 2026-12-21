"""Recompute every headline figure of the dashboard from the published dataset.

    python -m argenfour.validate

The dashboard reads the published tables in data/argenfour_dataset.xlsx. This
script applies the same definitions as the Power BI measures to those tables,
so anyone can check where each number comes from. The workbook's
"Validation" sheet does the same with Excel formulas.
"""

from __future__ import annotations

from . import config
from .data import PublishedResults, load_published
from .evaluation import inventory_kpis, mape


def published_kpis(pub: PublishedResults) -> dict[str, float]:
    sf = pub.sales_forecast[pub.sales_forecast["forecast_model"].notna()]  # the 2019 test year
    promo = sf[sf["promo_flag"] == 1]
    sim = pub.inventory_sim
    model = inventory_kpis(sim[sim["scenario"] == config.SCENARIO_MODEL])
    manual = inventory_kpis(sim[sim["scenario"] == config.SCENARIO_MANUAL])
    actual = inventory_kpis(pub.inventory_actual)
    m, b = mape(sf["demand_units"], sf["forecast_model"]), mape(sf["demand_units"], sf["forecast_before"])
    return {
        "product_store_weeks": len(sf),
        "mape_model": m,
        "mape_manual": b,
        "mape_reduction": (b - m) / b,
        "accuracy_model": 1 - m,
        "accuracy_manual": 1 - b,
        "accuracy_gain_pts": (b - m) * 100,
        "promo_accuracy_model": 1 - mape(promo["demand_units"], promo["forecast_model"]),
        "promo_accuracy_manual": 1 - mape(promo["demand_units"], promo["forecast_before"]),
        "inventory_model": model["inventory_held"],
        "inventory_manual": manual["inventory_held"],
        "inventory_actual": actual["inventory_held"],
        "inventory_reduction": 1 - model["inventory_held"] / manual["inventory_held"],
        "stockout_model": model["stockout_rate"],
        "stockout_manual": manual["stockout_rate"],
        "stockout_actual": actual["stockout_rate"],
        "fill_rate_model": model["fill_rate"],
        "fill_rate_manual": manual["fill_rate"],
        "fill_rate_actual": actual["fill_rate"],
        "future_units": float(pub.future_forecast["forecast_units"].sum()),
        "future_usd": float(pub.future_forecast["forecast_value_usd"].sum()),
    }


def main() -> None:
    k = published_kpis(load_published())
    print("Dashboard figures, recomputed from the published dataset")
    print(f"  Test period: {k['product_store_weeks']:,} product-store-weeks (2019)")
    print(f"  Forecast accuracy   model {k['accuracy_model']:.0%}   manual rule {k['accuracy_manual']:.0%}   (+{k['accuracy_gain_pts']:.1f} pts)")
    print(f"  Forecast error      model {k['mape_model']:.1%}  manual rule {k['mape_manual']:.1%}  (-{k['mape_reduction']:.0%})")
    print(f"  Promo-week accuracy model {k['promo_accuracy_model']:.0%}   manual rule {k['promo_accuracy_manual']:.0%}")
    print(f"  Inventory held      model ${k['inventory_model']:,.0f}  manual rule ${k['inventory_manual']:,.0f}  "
          f"actual ${k['inventory_actual']:,.0f}  (-{k['inventory_reduction']:.0%} vs. manual rule)")
    print(f"  Stockout rate       model {k['stockout_model']:.2%}  manual rule {k['stockout_manual']:.2%}  actual {k['stockout_actual']:.2%}")
    print(f"  Fill rate           model {k['fill_rate_model']:.1%}  manual rule {k['fill_rate_manual']:.1%}  actual {k['fill_rate_actual']:.1%}")
    print(f"  Next 13 weeks       {k['future_units']:,.0f} units  ${k['future_usd']:,.0f}")


if __name__ == "__main__":
    main()
