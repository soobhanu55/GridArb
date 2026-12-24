"""Replays past days with exactly the daily job's code and information cutoff, so the board is not empty on day one.

    python -m arena.backtest web --days 180          every model
    python -m arena.backtest web --only my_model     add one model to the days that are already there

Backtest days are labelled as such: the pretrained models were released in autumn 2025, but only live days prove that nobody saw the answer.
"""

from __future__ import annotations

import argparse
import os
from concurrent.futures import ProcessPoolExecutor
from datetime import date, timedelta

import pandas as pd

from arena import market, models, run
from arena.store import open_store


def one(args) -> tuple[str, date, dict]:
    key, day, prices = args
    if models.load()[key].KIND == "pretrained AI":
        import torch

        torch.set_num_threads(max(1, (os.cpu_count() or 4) // 4))
    return key, day, run.make_forecast(prices, day, {key: models.load()[key]}, "backtest", market.gate_closure(day) - pd.Timedelta(hours=2))


def main() -> None:
    a = argparse.ArgumentParser()
    a.add_argument("target")
    a.add_argument("--days", type=int, default=180)
    a.add_argument("--only", nargs="+", metavar="MODEL")
    a.add_argument("--workers", type=int, default=4)
    a = a.parse_args()
    store, contestants, prices = open_store(a.target), models.load(), market.fetch_prices()
    last = prices.index[-1].date()
    days = [last - timedelta(days=i) for i in range(a.days)][::-1]
    keys = a.only if a.only else list(contestants)
    merged: dict[date, dict] = {d: f for d in days if (f := store.read(f"data/days/{d}.json"))}
    jobs = [(k, d, prices) for k in keys for d in days if merged.get(d, {}).get("mode") != "live"]
    with ProcessPoolExecutor(a.workers) as pool:
        for n, (key, day, f) in enumerate(pool.map(one, jobs, chunksize=6), 1):
            old = merged.get(day)
            merged[day] = {**f, "entries": {**(old["entries"] if old else {}), **f["entries"]}, "failed": sorted({*(old["failed"] if old else []), *f["failed"]} - set(f["entries"]))}
            if n % 60 == 0:
                print(f"{n}/{len(jobs)} {key}", flush=True)
    settled = []
    for day, f in merged.items():
        if f["mode"] == "live":
            settled.append(f)
            continue
        entries = {k: {"forecast": e["forecast"], "trades": e["trades"]} for k, e in sorted(f["entries"].items())}
        base = {k: f[k] for k in ("day", "mode", "created_at", "gate_closure", "start", "failed")}
        d = run.settle({**base, "entries": entries}, market.actual(prices, day))
        store.write(f"data/days/{day}.json", d)
        settled.append(d)
    old = store.read("data/summary.json") or {"days": []}
    inside = {d["day"] for d in settled}
    settled += [r for r in run.unpack(old) if r["day"] not in inside]  # days outside this window stay on the board
    store.write("data/summary.json", run.summary(settled, contestants, old.get("pending", []), pd.Timestamp.now(market.TZ)))


if __name__ == "__main__":
    main()
