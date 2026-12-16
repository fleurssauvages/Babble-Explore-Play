"""Watson-Peters LBPS temperature of the MPPI weights (as the reference controller, Franka_MPPI)."""
from __future__ import annotations

import math

import numpy as np


def _score(c: np.ndarray, alpha: float, delta: float, rho: float, spread: float) -> float:
    """The LBPS objective: the weighted mean return less a penalty on the effective sample size."""
    w = np.exp(np.clip(-alpha * (c - rho), -745.0, 0.0))
    sw, sw2 = float(np.sum(w)), float(np.sum(w * w))
    ess = sw * sw / sw2
    return float(np.sum(w * (-c)) / sw) - spread * math.sqrt((1.0 - delta) / (delta * max(ess, 1e-300)))


def lbps_temperature(costs, delta: float, iterations: int = 32) -> float:
    """The temperature of the weights exp(-cost / temperature) over finite ``costs``: the inverse of the alpha that
    maximises the LBPS objective (bracketed by doubling, then golden-section search).  The objective's reward norm
    is the costs' spread (invariant to a common baseline); 1 when they do not spread."""
    c = np.asarray(costs, dtype=np.float64).reshape(-1)
    rho = float(np.min(c))
    spread = float(np.max(c) - rho)
    if c.size <= 1 or spread <= 1e-12:
        return 1.0

    def score(a: float) -> float:
        return _score(c, a, delta, rho, spread)

    score0 = score(0.0)
    alpha1 = 1.0 / spread
    left, right = 0.0, alpha1
    if score(alpha1) > score0:
        prevprev, prev, prev_score = 0.0, alpha1, score(alpha1)
        for _ in range(40):
            nxt = prev * 2.0
            nxt_score = score(nxt)
            if nxt_score <= prev_score:
                left, right = prevprev, nxt
                break
            prevprev, prev, prev_score = prev, nxt, nxt_score
        else:
            return 1.0 / prev

    golden = 0.6180339887498949
    a, b = left, right
    x1, x2 = b - golden * (b - a), a + golden * (b - a)
    f1, f2 = score(x1), score(x2)
    for _ in range(max(8, int(iterations))):
        if f1 > f2:
            b, x2, f2 = x2, x1, f1
            x1 = b - golden * (b - a)
            f1 = score(x1)
        else:
            a, x1, f1 = x1, x2, f2
            x2 = a + golden * (b - a)
            f2 = score(x2)
    alpha = 0.5 * (a + b)
    if score0 >= score(alpha):
        alpha = 0.0
    return 1.0 / max(alpha, 1e-14 / spread)
