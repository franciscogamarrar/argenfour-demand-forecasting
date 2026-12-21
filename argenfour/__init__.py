"""Argenfour demand forecasting and inventory optimization.

A weekly demand-forecasting pipeline for a retail chain (6 stores x 30 products).
It compares a Gradient Boosting model with the manual ordering rule the buyers
used, and measures the business impact on inventory and stockouts.

Modules, in the order the pipeline uses them:

    config      settings: paths, periods, model parameters, inventory policy
    data        load the raw tables from the dataset workbook
    features    build the model inputs (lags, rolling means, calendar, promo)
    baseline    the manual rule: average of the last 4 weeks
    model       train the Gradient Boosting model and forecast
    inventory   simulate weekly ordering and stock for any forecast
    evaluation  forecast error (MAPE) and inventory KPIs
    future      forecast the next 13 weeks
    pipeline    run everything end to end  (python -m argenfour.pipeline)
    validate    recompute the dashboard figures from the published dataset
                (python -m argenfour.validate)
"""

__version__ = "1.0.0"
