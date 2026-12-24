from sklearn.ensemble import RandomForestRegressor

from arena.models._table import fit_predict

NAME, KIND = "Random forest", "machine learning"
ABOUT = "200 decision trees on the last two weeks of prices and the calendar, retrained every day."


def forecast(history, slots):
    return fit_predict(RandomForestRegressor(200, min_samples_leaf=5, max_features=0.5, n_jobs=-1, random_state=0), history, slots)
