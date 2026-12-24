"""Erlang-C (M/M/c) expected queue wait, used only where its assumptions hold."""
from __future__ import annotations

import math


RHO_MAX = 0.9  # near saturation the steady-state assumption fails in practice


def erlang_c_wait(lam: float, mu: float, c: int, rho_max: float = 1.0) -> float | None:
    """Expected wait in queue Wq for arrival rate lam, service rate mu per port, c ports.

    Returns None when utilisation >= rho_max (default 1: no steady state exists).
    """
    if lam <= 0:
        return 0.0
    a = lam / mu
    rho = a / c
    if rho >= rho_max:
        return None
    s = sum(a ** k / math.factorial(k) for k in range(c))
    top = a ** c / math.factorial(c) * (1 / (1 - rho))
    pc = top / (s + top)
    return pc / (c * mu - lam)
