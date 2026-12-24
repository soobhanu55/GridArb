from xgboost import XGBRegressor

from arena.models._table import fit_predict

NAME, KIND = "XGBoost", "machine learning"
ABOUT = "Gradient-boosted trees on the last two weeks of prices and the calendar, retrained every day."


def forecast(history, slots):
    return fit_predict(XGBRegressor(n_estimators=300, max_depth=6, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8, random_state=0), history, slots)
