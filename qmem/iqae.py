"""Iterative quantum amplitude estimation (IQAE) as a threshold-search method.

Ported from the partner's ``amplitude_estimation/sample.ipynb`` (section 4:
Grinko, Gacon, Zoufal & Woerner 2019, Chernoff-Hoeffding intervals) onto the
shared ``CountingOracle`` so that it is charged on the same axis as BBHT and
the classical searches in ``research/exp1_threshold_search.py``.

What it answers.  Not "which slot is above the threshold" but "how many
are": the fraction a = M/N of marked slots, to +-eps with confidence
1 - alpha.  Two stopping rules are offered:

* ``iqae_count``   eps = 0.5/N, so the interval pins down the exact count
                   (the notebook's default, ``count_eps=0.5``).
* ``iqae_exists``  stop as soon as the interval excludes a = 0 (or lies
                   below 1/N): "there is / is not a marked slot".  This is
                   the closest IQAE comes to the search question.

Accounting.  One shot with k Grover powers costs k phase-flip queries plus
one query to evaluate the predicate into the flag qubit before measuring:
k + 1 queries, charged to the oracle.  The notebook counts 2k + 1 per shot
because its state preparation A computes the flag coherently and
Q = A S_0 A^dag S_chi therefore calls the predicate twice per power; that
figure is returned as well (``queries_2k1``) but not charged.

Measurement outcomes are exact ideal-device statistics,
Binomial(shots, sin^2((2k + 1) theta)) with theta = asin(sqrt(a)), the
notebook's ``analytic`` backend; ``qmem.amplitude`` checks that formula
against the explicit statevector.  The oracle's ground-truth ``marked`` is
used only to draw those outcomes; it is not counted.
"""

import math
from dataclasses import dataclass, field
from typing import Callable

import numpy as np

from .oracle import CountingOracle


def find_next_k(k: int, theta_l: float, theta_u: float, upper_half: bool,
                r: int = 2) -> tuple[int, bool]:
    """Largest K = 4k' + 2 (>= r * K_i) with K [theta_l, theta_u] in one half-plane mod 2 pi."""
    K_i = 4 * k + 2
    width = theta_u - theta_l
    if width <= 0:
        return k, upper_half
    K_max = math.floor(math.pi / width)
    K = K_max - (K_max - 2) % 4
    two_pi = 2 * math.pi
    while K >= r * K_i:
        lo = (K * theta_l) % two_pi
        hi = (K * theta_u) % two_pi
        if lo <= math.pi and hi <= math.pi:
            return (K - 2) // 4, True
        if lo >= math.pi and hi >= math.pi:
            return (K - 2) // 4, False
        K -= 4
    return k, upper_half


@dataclass
class IQAEResult:
    a_lower: float
    a_upper: float
    rounds: int
    queries: int            # (k + 1) * shots per round, what the oracle was charged
    queries_2k1: int        # (2k + 1) * shots per round, the notebook's convention
    decided: bool           # stopped because the question was answered (not a budget/round cap)
    ks: list = field(default_factory=list)

    @property
    def a(self) -> float:
        return 0.5 * (self.a_lower + self.a_upper)


def iqae(oracle: CountingOracle, threshold: float, eps: float, alpha: float, shots: int,
         rng: np.random.Generator, *, stop: Callable[[float, float], bool] | None = None,
         max_queries: int | None = None, max_rounds: int | None = None) -> IQAEResult:
    """Estimate a = |{i : values[i] > threshold}| / N to +-eps with confidence 1 - alpha.

    ``stop(a_lower, a_upper)`` may end the run early once the interval
    answers the caller's question.  The run also ends (undecided) when
    ``max_queries`` or ``max_rounds`` is exhausted.
    """
    if not 0 < eps < 0.5:
        raise ValueError("eps must be in (0, 0.5)")
    if not 0 < alpha < 1:
        raise ValueError("alpha must be in (0, 1)")

    n = oracle.n
    a_true = oracle.marked(threshold).size / n      # ground truth, used only to draw outcomes
    theta = math.asin(math.sqrt(a_true))

    T = max(1, math.ceil(math.log2(math.pi / (8 * eps))))
    log_term = math.log(2 * T / alpha)
    max_rounds = 100 * T if max_rounds is None else max_rounds

    theta_l, theta_u = 0.0, math.pi / 2
    k, upper_half = 0, True
    pooled_ones = pooled_shots = 0
    rounds = queries_2k1 = 0
    start = oracle.queries
    ks: list[int] = []

    def a_interval() -> tuple[float, float]:
        lo = min(max(theta_l, 0.0), math.pi / 2)
        hi = min(max(theta_u, lo), math.pi / 2)
        return math.sin(lo) ** 2, math.sin(hi) ** 2

    while True:
        a_lo, a_hi = a_interval()
        if theta_u - theta_l <= 2 * eps or a_hi - a_lo <= 2 * eps:
            decided = True
            break
        if stop is not None and stop(a_lo, a_hi):
            decided = True
            break
        if rounds >= max_rounds or (max_queries is not None and oracle.queries - start >= max_queries):
            decided = False
            break

        k_new, upper_half = find_next_k(k, theta_l, theta_u, upper_half)
        if k_new != k:
            pooled_ones = pooled_shots = 0          # shots pool only while k is unchanged
        k = k_new

        p = min(max(math.sin((2 * k + 1) * theta) ** 2, 0.0), 1.0)
        pooled_ones += int(rng.binomial(shots, p))
        pooled_shots += shots
        rounds += 1
        oracle.queries += shots * (k + 1)
        queries_2k1 += shots * (2 * k + 1)
        ks.append(k)

        p_hat = pooled_ones / pooled_shots
        eps_p = math.sqrt(log_term / (2 * pooled_shots))
        p_min = min(max(p_hat - eps_p, 0.0), 1.0)
        p_max = min(max(p_hat + eps_p, 0.0), 1.0)
        if upper_half:
            est_l = 2 * math.asin(math.sqrt(p_min))
            est_u = 2 * math.asin(math.sqrt(p_max))
        else:
            est_l = 2 * math.pi - 2 * math.asin(math.sqrt(p_max))
            est_u = 2 * math.pi - 2 * math.asin(math.sqrt(p_min))

        K = 4 * k + 2
        two_pi = 2 * math.pi
        new_l = (two_pi * math.floor(K * theta_l / two_pi) + est_l) / K
        new_u = (two_pi * math.floor(K * theta_u / two_pi) + est_u) / K
        if new_l > theta_u or new_u < theta_l:
            theta_l, theta_u = new_l, new_u         # inconsistent (prob <= alpha): trust the newest
        else:
            theta_l, theta_u = max(theta_l, new_l), min(theta_u, new_u)

    a_lo, a_hi = a_interval()
    return IQAEResult(a_lo, a_hi, rounds, oracle.queries - start, queries_2k1, decided, ks)


def iqae_count(oracle: CountingOracle, threshold: float, rng: np.random.Generator,
               shots: int = 32, alpha: float = 0.05, **kw) -> IQAEResult:
    """The notebook's default use: the number of marked slots to +-0.5 (eps = 0.5/N)."""
    return iqae(oracle, threshold, min(0.5 / oracle.n, 0.49), alpha, shots, rng, **kw)


def iqae_exists(oracle: CountingOracle, threshold: float, rng: np.random.Generator,
                shots: int = 32, alpha: float = 0.05, **kw) -> tuple[bool | None, IQAEResult]:
    """Decide whether any slot is above the threshold.

    Runs IQAE at count precision but stops as soon as the interval excludes
    a = 0 (answer True) or lies entirely below 1/N (answer False).
    Returns (answer or None if undecided, result).
    """
    floor = 1.0 / oracle.n
    res = iqae(oracle, threshold, min(0.5 / oracle.n, 0.49), alpha, shots, rng,
               stop=lambda lo, hi: lo > 0.0 or hi < floor, **kw)
    if not res.decided:
        return None, res
    return (res.a_lower > 0.0) if res.a_lower > 0.0 or res.a_upper < floor else None, res
