# Demand Forecasting & Inventory Optimization

Weekly demand forecasting for a retail chain, and what better forecasts are worth on the shelf.

A Gradient Boosting model replaces the manual ordering rule the buyers used (*"order what sold on average in the last 4 weeks"*). Trained on 2018 and tested on 2019, a year it never saw, it cuts forecast error by 20%. Replaying 2019 with the same ordering policy shows the stores would hold **19% less inventory** and run out of stock **less often**.

| Result (2019 test year, 9,360 product-store-weeks) | Model | Manual rule | Actual |
|---|---:|---:|---:|
| Forecast accuracy (1 − MAPE) | **85%** | 81% | — |
| Forecast error (MAPE) | **15.3%** | 19.0% | — |
| Accuracy in promotion weeks | **85%** | 72% | — |
| Inventory held (avg. weekly value, USD) | **$24,998** | $30,874 | $31,943 |
| Stockout rate (product-store-weeks out of stock) | **2.75%** | 3.66% | 5.06% |
| Fill rate (units sold / units demanded) | **99.7%** | 99.5% | 98.6% |

Next 13 weeks (Q1 2020): **451,002 units, $1.13M** forecast by product and store, ready for purchasing.

These are the figures in the published dataset and the dashboard. `python -m argenfour.validate` recomputes them.

---

## The business problem

Six stores and 30 products (Beverages, Dairy, Snacks, Personal Care, Cleaning, Grocery). Every week a buyer decides how much to order of each product for each store.

* **Order too much** → cash tied up in stock.
* **Order too little** → empty shelf, lost sale, unhappy customer.

The manual rule reacts late to changes and does not know when a promotion is coming. The goal: forecast demand more accurately and measure the impact on inventory and stockouts.

## How it works

```
 Sales database          Python                          Power BI / Fabric
┌──────────────┐   ┌───────────────────────────────┐   ┌──────────────────┐
│ weekly sales │   │ features → model → forecast   │   │ semantic model   │
│ promotions   │──▶│ manual rule (baseline)        │──▶│ dashboard        │
│ products     │   │ inventory simulation          │   │ 13-week forecast │
│ stores       │   │ 13-week forecast              │   │ download         │
└──────────────┘   └───────────────────────────────┘   └──────────────────┘
```

| Step | Module | What it does |
|---|---|---|
| 1. Load | `data.py` | Reads dimensions (products, stores, calendar) and weekly demand with promotions. |
| 2. Features | `features.py` | Builds the model inputs for each product-store-week. All of them are known *before* the week starts, so there is no leakage. |
| 3. Baseline | `baseline.py` | The manual rule: average demand of the previous 4 weeks. |
| 4. Model | `model.py` | Gradient Boosting (300 trees, depth 4, learning rate 0.05), one model for all products and stores. Trained on 2018, tested on 2019. |
| 5. Evaluate | `evaluation.py` | MAPE and accuracy, overall, by category and in promotion weeks. |
| 6. Simulate | `inventory.py` | Replays 2019 week by week with each forecast: order-up-to policy, 1-week lead time, safety stock at a 95% service level. |
| 7. Forecast | `future.py` | Retrains on 2018–2019 and forecasts the next 13 weeks recursively. Promotions are assumed to repeat the 2019 calendar. |
| 8. Report | `pipeline.py` | Saves every table to `outputs/` and compares the run with the published figures. |

### Features

| Feature | Meaning | Importance |
|---|---|---:|
| `roll_4` | average demand of the last 4 weeks (recent level) | 68% |
| `lag_52` | demand the same week last year (seasonality) | 13% |
| `roll_13` | average demand of the last 13 weeks | 6% |
| `week_of_year` | position in the year (holiday peaks) | 5% |
| `promo_flag` | product on promotion that week | 4% |
| `lag_1`, `lag_2` | demand 1 and 2 weeks ago | 4% |
| `cat_code`, `size_factor`, `month` | category, store size, month | 1% |

*Importance from the published model (`model_feature_importance` sheet).*

### Why Gradient Boosting

* Strong on tabular data of this size, with no need for millions of rows.
* Captures interactions on its own (promotion × store size, season × category).
* Fast to train and explainable through feature importance.

### Inventory policy

Each week the buyer orders up to *next week's forecast + safety stock*. The order arrives a week later.

```
safety stock = z × σ × √(review period + lead time)        z = 1.65 (95% service level)
```

σ is the standard deviation of each forecast's error per product and store, measured on 2018 on weeks the forecast had not seen. A more accurate forecast has a smaller σ, so it needs less safety stock. That is how better forecasts become less inventory, without more stockouts.

## Run it

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows   (macOS/Linux: source .venv/bin/activate)
pip install -r requirements.txt

python -m argenfour.validate    # recompute the dashboard figures from the published dataset
python -m argenfour.pipeline    # run the full pipeline from the raw data
python -m pytest                # tests
```

## Reproducibility

`argenfour.pipeline` rebuilds everything from the raw demand. On the forecast it lands on the published results. The inventory simulation implements the documented policy above, so its figures differ in size but agree in direction: less inventory **and** fewer stockouts with the model.

| | This pipeline | Published |
|---|---:|---:|
| MAPE, model / manual rule | 15.4% / 19.0% | 15.3% / 19.0% |
| Promo-week accuracy, model / manual rule | 85% / 72% | 85% / 72% |
| Inventory held, model / manual rule | $24,654 / $33,253 | $24,998 / $30,874 |
| Stockout rate, model / manual rule | 1.38% / 2.86% | 2.75% / 3.66% |
| Next 13 weeks | 449,588 units | 451,002 units |

The workbook's **Validation** sheet recomputes all 100 dashboard figures with Excel formulas over the same tables.

## Data

`data/argenfour_dataset.xlsx` is a star schema with weekly grain (Monday week start). It covers 2018–2019 actuals plus the Q1 2020 forecast. Company, store and product names are anonymized.

| Table | Grain | Key columns |
|---|---|---|
| `dim_product` | product | category, unit_cost, unit_price |
| `dim_store` | store | store_name, format (Hypermarket, Supermarket, Express) |
| `dim_date` | week | year, month, week_of_year, quarter |
| `fact_sales_forecast` | product × store × week | demand_units, promo_flag, forecast_before, forecast_model |
| `fact_inventory_sim` | product × store × week × scenario | units_sold, lost_sales_units, ending_stock, order_units, stock_value, stockout_flag |
| `fact_inventory_actual` | product × store × week | the inventory actually held (baseline) |
| `fact_demand_forecast_future` | product × store × week (Q1 2020) | forecast_units, forecast_value_usd |
| `kpi_summary`, `model_feature_importance` | — | headline KPIs and feature importance |

## Project structure

```
argenfour-demand-forecasting/
├── argenfour/
│   ├── config.py        settings: periods, features, model and inventory parameters
│   ├── data.py          load raw inputs and published results
│   ├── features.py      lags, rolling means, calendar, category, store size
│   ├── baseline.py      manual rule (4-week average)
│   ├── model.py         Gradient Boosting: train, predict, out-of-fold error
│   ├── inventory.py     order-up-to inventory simulation
│   ├── evaluation.py    MAPE, accuracy and inventory KPIs
│   ├── future.py        recursive 13-week forecast
│   ├── pipeline.py      end-to-end run and report
│   └── validate.py      dashboard figures from the published dataset
├── data/argenfour_dataset.xlsx
├── docs/                consulting case presentation (PowerPoint)
├── tests/test_pipeline.py
└── requirements.txt
```

## Dashboard

The results are published as a Power BI semantic model and an executive dashboard on Microsoft Fabric. The dashboard has four pages: Home, Executive Summary, Demand Analysis and Demand Planning.

* Interactive demo (public): https://claude.ai/artifact/3sPagN459GtKpGZgyQAhub

## Presentation

The business case as a 10-slide deck: problem, scope, architecture, model, results, dashboard and recommendations. It includes speaker notes.

* [Demand forecasting & inventory optimization — consulting case (PowerPoint)](docs/Demand%20forecasting%20%26%20inventory%20optimization%20%E2%80%94%20consulting%20case.pptx)

## Author & contact

**Francisco Gamarra**
Email: [franciscogamarrar@gmail.com](mailto:franciscogamarrar@gmail.com)

Questions, feedback or collaboration ideas are welcome.
