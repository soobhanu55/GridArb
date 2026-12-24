"""One file per contestant. A file in this folder that defines `NAME`, `KIND`, `ABOUT` and `forecast` is entered automatically.

    def forecast(history: pd.Series, slots: pd.DatetimeIndex) -> np.ndarray

`history` holds every price known on the morning of the auction (EUR/MWh, Berlin time, quarter-hourly) and ends where `slots` begins.
Return one price per slot.
"""

from __future__ import annotations

import importlib
import pkgutil
from types import ModuleType

import numpy as np

KINDS = {"rule", "machine learning", "pretrained AI"}


def load() -> dict[str, ModuleType]:
    found = {}
    for info in pkgutil.iter_modules(__path__):
        if info.name.startswith("_"):
            continue
        m = importlib.import_module(f"{__name__}.{info.name}")
        if m.KIND not in KINDS:
            raise ValueError(f"{info.name}: KIND must be one of {sorted(KINDS)}")
        found[info.name] = m
    return found


def run(model: ModuleType, history, slots) -> np.ndarray:
    """A forecast that is safe to score: right length, finite, inside the auction's price limits."""
    y = np.asarray(model.forecast(history.copy(), slots), dtype=float)
    if y.shape != (len(slots),) or not np.isfinite(y).all():
        raise ValueError(f"expected {len(slots)} finite prices, got shape {y.shape}")
    return np.clip(y, -500, 5000)
