import pandas as pd

from arena.models._table import day_grid, slot_of_day

NAME, KIND = "Last week", "rule"
ABOUT = "Copies the prices of the same weekday last week. No model at all, and the score everyone has to beat."


def forecast(history, slots):
    return day_grid(history).loc[pd.Timestamp(slots[0].date()) - pd.Timedelta(days=7)].to_numpy()[slot_of_day(slots)]
