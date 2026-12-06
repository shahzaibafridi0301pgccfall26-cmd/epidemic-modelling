"""Gillespie stochastic simulation of the SIR model."""
from __future__ import annotations
import math
import random


def gillespie_sir(N, I0, beta, gamma, seed=None, record=False):
    """Exact stochastic simulation. Returns final size (number ever infected,
    including initial cases) and optionally the trajectory."""
    rnd = random.Random(seed)
    S, I, R = N - I0, I0, 0
    t = 0.0
    traj = [(t, I)] if record else None
    while I > 0:
        a_inf = beta * S * I / N
        a_rec = gamma * I
        a0 = a_inf + a_rec
        t += -math.log(1.0 - rnd.random()) / a0
        if rnd.random() * a0 < a_inf:
            S -= 1
            I += 1
        else:
            I -= 1
            R += 1
        if record:
            traj.append((t, I))
    return (N - S), traj
