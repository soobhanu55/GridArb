from sklearn.linear_model import RidgeCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import make_column_transformer

from arena.models._table import fit_predict

NAME, KIND = "Linear regression", "machine learning"
ABOUT = "Ridge regression on the last two weeks of prices and the calendar, retrained every day."


def forecast(history, slots):
    prep = make_column_transformer((OneHotEncoder(handle_unknown="ignore"), ["dow", "slot"]), remainder=StandardScaler())
    return fit_predict(make_pipeline(prep, RidgeCV([1, 10, 100, 1000])), history, slots)
