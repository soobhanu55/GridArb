from datetime import date
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from arena import battery, market, run
from arena.models import run as run_model
from arena.store import Folder

DAY = date(2026, 3, 10)


def series(first=date(2026, 1, 1), last=DAY, seed=0) -> pd.Series:
    idx = pd.date_range(pd.Timestamp(first, tz=market.TZ), pd.Timestamp(last, tz=market.TZ) + pd.DateOffset(days=1), freq="15min", inclusive="left")
    h = idx.hour + idx.minute / 60
    return pd.Series(80 + 40 * np.sin((h - 9) / 24 * 4 * np.pi) + np.random.default_rng(seed).normal(0, 5, len(idx)), index=idx)


def model(fn, name="m"):
    return SimpleNamespace(NAME=name, KIND="rule", ABOUT="", forecast=fn)


COPY = model(lambda h, s: h.to_numpy()[-len(s):])


# ---- battery ----
def test_flat_prices_earn_nothing():
    assert abs(battery.profit(battery.schedule(np.full(96, 50.0)), np.full(96, 50.0))) < 1e-6


def test_one_cheap_and_one_expensive_block_by_hand():
    p = np.r_[np.full(16, 0.0), np.full(64, 50.0), np.full(16, 100.0)]  # 4 h free, 16 h at 50, 4 h at 100
    t = battery.schedule(p)
    # the first 4 h store 4 * sqrt(0.9) MWh, which sells as 4 * 0.9 = 3.6 MWh; the middle tops up the rest and sells it at 100
    room = 4 - 4 * np.sqrt(0.9)
    assert battery.profit(t, p) == pytest.approx(360 + room * np.sqrt(0.9) * 100 - room / np.sqrt(0.9) * 50, abs=0.01)


@pytest.mark.parametrize("seed", range(5))
def test_plan_respects_the_battery(seed):
    p = np.random.default_rng(seed).normal(30, 80, 96)  # many negative prices
    t = battery.schedule(p)
    level = battery.charge_level(t)
    assert np.abs(t).max() <= 0.25 + 1e-6 and level.min() > -1e-6 and level.max() < 4 + 1e-6


def test_negative_prices_do_not_pay_for_charging_and_discharging_at_once():
    p = np.full(96, -10.0)
    # Taking turns, x hours in and 24 - x out must end at or below 4 MWh: x = 14.63 h, so 10 * (2x - 24) = 52.6 EUR at most.
    # Doing both at once would earn 62 EUR.
    assert 52 < battery.profit(battery.schedule(p), p) < 52.6


# ---- market calendar ----
@pytest.mark.parametrize("day,n", [(date(2026, 3, 29), 92), (date(2026, 10, 25), 100), (DAY, 96)])
def test_clock_change_days(day, n):
    assert len(market.slots(day)) == n


def test_gate_closes_at_noon_the_day_before_also_across_a_clock_change():
    assert market.gate_closure(date(2026, 3, 30)).isoformat() == "2026-03-29T12:00:00+02:00"


def test_a_model_never_sees_the_day_it_forecasts():
    seen = {}

    def spy(h, s):
        seen["last"], seen["first"] = h.index[-1], s[0]
        return np.zeros(len(s))

    run.make_forecast(series(), DAY, {"spy": model(spy)}, "live", market.gate_closure(DAY))
    assert seen["last"] < seen["first"] == pd.Timestamp(DAY, tz=market.TZ)


@pytest.mark.parametrize("name", ["last_week", "yesterday", "linear", "random_forest", "xgb"])
def test_future_prices_do_not_change_a_forecast(name):
    pytest.importorskip("xgboost")
    import importlib

    m, a = importlib.import_module(f"arena.models.{name}"), series()
    b = a.copy()
    b[b.index >= pd.Timestamp(DAY, tz=market.TZ)] = 9999
    fa, fb = (run_model(m, market.known_before(x, DAY), market.slots(DAY)) for x in (a, b))
    np.testing.assert_allclose(fa, fb, rtol=1e-6)


@pytest.mark.parametrize("day", [date(2026, 3, 29), date(2026, 10, 25)])
def test_table_models_survive_clock_changes(day):
    from arena.models import last_week, linear

    h = market.known_before(series(date(day.year, day.month - 2, 1), day), day)
    for m in (last_week, linear):
        assert len(run_model(m, h, market.slots(day))) == len(market.slots(day))


@pytest.mark.parametrize("bad", [lambda h, s: np.zeros(3), lambda h, s: np.full(len(s), np.nan)])
def test_bad_forecasts_are_refused(bad):
    with pytest.raises(ValueError):
        run_model(model(bad), series(), market.slots(DAY))


# ---- the daily job ----
def at(text):
    return lambda: pd.Timestamp(text, tz=market.TZ)


MORNING, EVENING = at("2026-03-10 09:00"), at("2026-03-10 18:00")
TOMORROW = date(2026, 3, 11)


def test_forecast_in_the_morning_settled_in_the_evening(tmp_path):
    store = Folder(tmp_path)
    s = run.daily(store, {"copy": COPY}, series(), MORNING)
    assert [p["day"] for p in s["pending"]] == ["2026-03-11"] and s["days"] == []
    s = run.daily(store, {"copy": COPY}, series(last=TOMORROW), EVENING)
    assert s["pending"] == [] and s["days"][0]["mode"] == "live"
    d = store.read("data/days/2026-03-11.json")
    assert d["entries"]["copy"]["profit"] <= d["perfect"]["profit"] + 1e-6
    assert run.daily(store, {"copy": COPY}, series(last=TOMORROW), EVENING)["days"] == s["days"]  # running again changes nothing


def test_a_saved_forecast_is_never_replaced(tmp_path):
    store = Folder(tmp_path)
    run.daily(store, {"copy": COPY}, series(), MORNING)
    before = store.read("data/forecasts/2026-03-11.json")
    run.daily(store, {"copy": model(lambda h, s: np.zeros(len(s)))}, series(), at("2026-03-10 10:00"))
    assert store.read("data/forecasts/2026-03-11.json") == before
    with pytest.raises(FileExistsError):
        store.write("data/forecasts/2026-03-11.json", {}, once=True)


def test_no_forecast_after_the_gate(tmp_path):
    assert run.daily(Folder(tmp_path), {"copy": COPY}, series(), at("2026-03-10 12:00"))["pending"] == []


def test_a_forecast_that_finishes_after_the_gate_does_not_count(tmp_path):
    times = iter(["2026-03-10 11:59", "2026-03-10 12:01", "2026-03-10 12:01"])
    s = run.daily(Folder(tmp_path), {"copy": COPY}, series(), lambda: pd.Timestamp(next(times), tz=market.TZ))
    assert s["pending"] == []


def test_a_live_day_replaces_its_backtest(tmp_path):
    store = Folder(tmp_path)
    run.daily(store, {"copy": COPY}, series(), MORNING)
    old = {"day": "2026-03-11", "mode": "backtest", "perfect": 1, "scores": {"copy": [1, 1]}}
    store.write("data/summary.json", {"days": [old]})
    s = run.daily(store, {"copy": COPY}, series(last=TOMORROW), EVENING)
    assert [d["mode"] for d in s["days"]] == ["live"]


def test_one_broken_model_does_not_stop_the_others(tmp_path):
    def boom(h, s):
        raise RuntimeError("boom")

    run.daily(Folder(tmp_path), {"copy": COPY, "boom": model(boom)}, series(), MORNING)
    f = Folder(tmp_path).read("data/forecasts/2026-03-11.json")
    assert list(f["entries"]) == ["copy"] and f["failed"] == ["boom"]


def test_missing_prices_mean_no_forecast(tmp_path):
    assert run.daily(Folder(tmp_path), {"copy": COPY}, series(last=date(2026, 3, 9)), MORNING)["pending"] == []


def test_the_example_on_the_website_really_runs():
    import html
    import re
    from pathlib import Path

    page = (Path(__file__).parent.parent / "web" / "index.html").read_text("utf8")
    space = {}
    exec(html.unescape(re.search(r"<pre><code>(.*?)</code>", page, re.S)[1]), space)  # our own page, not user input
    for day in (DAY, date(2026, 3, 29)):
        assert len(run_model(SimpleNamespace(**space), market.known_before(series(last=day), day), market.slots(day))) == len(market.slots(day))
