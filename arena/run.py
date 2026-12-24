"""The daily job. Safe to run at any time and as often as you like: it only does what is still missing.

    python -m arena.run web                  results in a folder
    python -m arena.run https://ACCOUNT.blob.core.windows.net

Before noon it forecasts the next delivery day and saves that once; a saved forecast is never overwritten.
When the auction result is out, it settles every plan at the real prices.
"""

from __future__ import annotations

import hashlib
import logging
import sys
from datetime import date

import numpy as np
import pandas as pd

from arena import battery, market, models
from arena.store import dump, open_store

log = logging.getLogger("arena")


def make_forecast(prices: pd.Series, day: date, contestants: dict, mode: str, now: pd.Timestamp) -> dict:
    history, slots = market.known_before(prices, day), market.slots(day)
    if history.empty or history.index[-1] + pd.Timedelta(minutes=15) != slots[0]:
        raise ValueError(f"prices before {day} are incomplete")
    entries, failed = {}, []
    for key, model in contestants.items():
        try:
            y = models.run(model, history, slots)
            entries[key] = {"forecast": np.round(y, 2).tolist(), "trades": np.round(battery.schedule(y), 4).tolist()}
        except Exception:  # one broken contestant must not stop the others; it earns nothing that day
            log.exception("%s failed for %s", key, day)
            failed.append(key)
    if not entries:
        raise RuntimeError(f"every model failed for {day}")
    return {"day": day.isoformat(), "mode": mode, "created_at": now.isoformat(timespec="seconds"),
            "gate_closure": market.gate_closure(day).isoformat(), "start": slots[0].isoformat(), "entries": entries, "failed": failed}


def settle(forecast: dict, real: pd.Series) -> dict:
    p = real.to_numpy()
    ideal = battery.schedule(p)
    entries = {}
    for key, e in forecast["entries"].items():
        entries[key] = {**e, "profit": round(battery.profit(np.array(e["trades"]), p), 2),
                        "mae": round(float(np.abs(np.array(e["forecast"]) - p).mean()), 2)}
    return {**forecast, "sha256": hashlib.sha256(dump(forecast).encode()).hexdigest(), "actual": np.round(p, 2).tolist(),
            "perfect": {"trades": np.round(ideal, 4).tolist(), "profit": round(battery.profit(ideal, p), 2)}, "entries": entries}


def summary(settled: list[dict], contestants: dict, pending: list[dict], now: pd.Timestamp) -> dict:
    return {
        "generated_at": now.isoformat(timespec="seconds"),
        "models": {k: {"name": m.NAME, "kind": m.KIND, "about": m.ABOUT} for k, m in contestants.items()},
        "days": [{"day": d["day"], "mode": d["mode"], "perfect": d["perfect"]["profit"],
                  "scores": {k: [e["profit"], e["mae"]] for k, e in d["entries"].items()}} for d in sorted(settled, key=lambda d: d["day"])],
        "pending": [{"day": d["day"], "created_at": d["created_at"], "gate_closure": d["gate_closure"]} for d in pending],
    }


def score_row(d: dict) -> dict:
    return {"day": d["day"], "mode": d["mode"], "perfect": {"profit": d["perfect"]["profit"]},
            "entries": {k: {"profit": e["profit"], "mae": e["mae"]} for k, e in d["entries"].items()}}


def unpack(s: dict) -> list[dict]:
    """The rows of an existing summary, in the shape `summary` takes."""
    return [{"day": d["day"], "mode": d["mode"], "perfect": {"profit": d["perfect"]},
             "entries": {k: {"profit": v[0], "mae": v[1]} for k, v in d["scores"].items()}} for d in s["days"]]


def daily(store, contestants: dict, prices: pd.Series, clock=lambda: pd.Timestamp.now(market.TZ)) -> dict:
    now = clock()
    target = (now + pd.DateOffset(days=1)).date()
    if target.isoformat() not in store.names("data/forecasts") and now < market.gate_closure(target):
        try:
            f = make_forecast(prices, target, contestants, "live", now)
            # Models take minutes. A forecast that is finished after the gate has closed does not count.
            f["created_at"] = clock().isoformat(timespec="seconds")
            if clock() < market.gate_closure(target):
                store.write(f"data/forecasts/{target}.json", f, once=True)
        except ValueError as e:
            log.warning("no forecast: %s", e)
    old = store.read("data/summary.json") or {"days": []}
    rows = unpack(old)
    done, pending = {r["day"] for r in rows if r["mode"] == "live"}, []
    for name in store.names("data/forecasts"):
        if name in done:
            continue
        f = store.read(f"data/forecasts/{name}.json")
        real = market.actual(prices, date.fromisoformat(name))
        if real is None:
            pending.append(f)
            continue
        d = settle(f, real)
        store.write(f"data/days/{name}.json", d)
        rows = [r for r in rows if r["day"] != name] + [score_row(d)]
        log.info("settled %s: %s", name, {k: e["profit"] for k, e in d["entries"].items()})
    s = summary(rows, contestants, pending, now)
    store.write("data/summary.json", s)
    return s


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    daily(open_store(sys.argv[1]), models.load(), market.fetch_prices())


if __name__ == "__main__":
    main()
