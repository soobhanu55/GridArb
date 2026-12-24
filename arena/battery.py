"""The battery every model trades with: 1 MW, 4 MWh, 90% round trip, empty at the start of each day.

It either charges or discharges, never both. Without that rule a linear program earns money at negative prices by doing both
at once and burning the energy as losses, which one inverter cannot do.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import bmat, csr_matrix, eye

POWER_MW, CAPACITY_MWH, ROUND_TRIP = 1.0, 4.0, 0.9
SLOT_H = 0.25


def schedule(prices: np.ndarray) -> np.ndarray:
    """Most profitable plan for these prices, as MWh traded with the grid per slot: positive sells, negative buys."""
    p = np.asarray(prices, dtype=float)
    n, e, eta = len(p), POWER_MW * SLOT_H, np.sqrt(ROUND_TRIP)
    tri = csr_matrix(np.tril(np.ones((n, n))))
    i, zero = eye(n, format="csr"), csr_matrix((n, n))
    # variables: energy bought, energy sold, 1 if the slot is a buying slot
    limits = [
        LinearConstraint(bmat([[eta * tri, -tri / eta, zero]]), 0, CAPACITY_MWH),
        LinearConstraint(bmat([[i, zero, -e * i]]), -np.inf, 0),
        LinearConstraint(bmat([[zero, i, e * i]]), -np.inf, e),
    ]
    r = milp(np.r_[p, -p, np.zeros(n)], constraints=limits, bounds=Bounds(0, np.r_[np.full(2 * n, e), np.ones(n)]),
             integrality=np.r_[np.zeros(2 * n), np.ones(n)], options={"time_limit": 20, "mip_rel_gap": 1e-6})
    if r.x is None:
        raise RuntimeError(f"battery schedule failed: {r.message}")
    return r.x[n : 2 * n] - r.x[:n]


def profit(trades: np.ndarray, prices: np.ndarray) -> float:
    return float(np.dot(trades, prices))


def charge_level(trades: np.ndarray) -> np.ndarray:
    eta = np.sqrt(ROUND_TRIP)
    return np.cumsum(np.where(trades < 0, -trades * eta, -trades / eta))
