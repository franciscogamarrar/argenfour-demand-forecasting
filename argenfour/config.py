"""Project settings.

Everything that a reader may want to change lives here, so the other modules
contain logic only.
"""

from pathlib import Path

# ---------------------------------------------------------------- paths
ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT / "data" / "argenfour_dataset.xlsx"
OUTPUT_DIR = ROOT / "outputs"

# ---------------------------------------------------------------- periods
# The model learns from 2018 and is evaluated on 2019, a year it has never seen.
TRAIN_YEAR = 2018
TEST_YEAR = 2019
# After the evaluation, the model is retrained on 2018-2019 and forecasts the
# next 13 weeks (Q1 2020).
FORECAST_HORIZON_WEEKS = 13

# ---------------------------------------------------------------- features
# Inputs the model sees for each product-store-week. All of them are known
# before the week starts, so the model never peeks at the demand it predicts.
FEATURES = [
    "lag_1",         # demand 1 week ago
    "lag_2",         # demand 2 weeks ago
    "lag_52",        # demand the same week last year (seasonality)
    "roll_4",        # average demand of the last 4 weeks (recent level)
    "roll_13",       # average demand of the last 13 weeks (quarter level)
    "week_of_year",  # position in the year (holiday peaks)
    "month",
    "promo_flag",    # 1 when the product is on promotion that week
    "cat_code",      # product category, as a number
    "size_factor",   # relative size of the store
]
TARGET = "demand_units"

# Relative store size by format, used as a numeric feature.
STORE_SIZE_FACTOR = {"Hypermarket": 1.0, "Supermarket": 0.6, "Express": 0.3}

# ---------------------------------------------------------------- model
# Gradient Boosting: 300 small trees, each one correcting the errors of the
# trees before it. A low learning rate and shallow trees avoid overfitting.
MODEL_PARAMS = {
    "n_estimators": 300,
    "max_depth": 4,
    "learning_rate": 0.05,
    "random_state": 42,
}

# ---------------------------------------------------------------- manual rule
# What buyers did before the project: order what sold on average in the last
# 4 weeks.
MANUAL_RULE_WINDOW = 4

# ---------------------------------------------------------------- inventory policy
# Each week the store orders up to "next week's forecast + safety stock".
# Orders are placed once a week (review period) and arrive one week later
# (lead time). The safety stock covers forecast error over review period +
# lead time at a 95% service level (z = 1.65):
#     safety stock = z x sigma x sqrt(review period + lead time)
REVIEW_PERIOD_WEEKS = 1
LEAD_TIME_WEEKS = 1
SERVICE_LEVEL_Z = 1.65
# Folds used to measure the model's error on weeks it did not train on.
CV_FOLDS = 5

# ---------------------------------------------------------------- scenario names
# Same labels as the published dataset and the dashboard.
SCENARIO_MODEL = "After (model)"
SCENARIO_MANUAL = "Before (manual)"
