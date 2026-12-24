from arena.models._table import day_grid, slot_of_day

NAME, KIND = "Yesterday", "rule"
ABOUT = "Copies the prices of the day before."


def forecast(history, slots):
    return day_grid(history).iloc[-1].to_numpy()[slot_of_day(slots)]
