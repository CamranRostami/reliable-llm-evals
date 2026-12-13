"""How many evaluation cases do you need?

Power and sample size for a paired comparison of two systems on the same
cases, tested with McNemar's test (normal approximation, Connor 1987).

The key input is the **discordance rate**: the share of cases where the two
systems disagree (one right, the other wrong). Required sample size depends on
it far more than on accuracy itself. Two systems that disagree on 20% of cases
need roughly twice as many cases to show the same delta as two that disagree on
10%. Estimate it from a pilot run with :func:`discordance_rate`.

Notation: effect = candidate accuracy - baseline accuracy (p01 - p10);
discordance = p01 + p10, where p01 is P(baseline wrong, candidate right).

Reference: Connor, R. J. (1987). Sample size for testing differences in
proportions for the paired-sample design. Biometrics, 43(1), 207-211.
"""

from __future__ import annotations

import math
import random
from collections.abc import Sequence
from statistics import NormalDist

_NORMAL = NormalDist()


def _check(effect: float, discordance: float, alpha: float) -> None:
    if not 0 < discordance <= 1:
        raise ValueError("Discordance must be in (0, 1]")
    if effect == 0 or abs(effect) >= discordance:
        raise ValueError("Need 0 < |effect| < discordance (wins and losses can't both be negative)")
    if not 0 < alpha < 1:
        raise ValueError("Alpha must be in (0, 1)")


def discordance_rate(baseline: Sequence[int], candidate: Sequence[int]) -> float:
    """Share of cases where exactly one system is correct (estimate from a pilot)."""
    if not baseline or len(baseline) != len(candidate):
        raise ValueError("Paired samples must have equal nonzero length")
    return sum(b != c for b, c in zip(baseline, candidate, strict=True)) / len(baseline)


def sample_size(effect: float, discordance: float, alpha: float = 0.05, power: float = 0.8) -> int:
    """Cases needed to detect `effect` with the given power (two-sided test)."""
    _check(effect, discordance, alpha)
    if not 0 < power < 1:
        raise ValueError("Power must be in (0, 1)")
    z_alpha = _NORMAL.inv_cdf(1 - alpha / 2)
    z_beta = _NORMAL.inv_cdf(power)
    d2 = effect**2
    n = (z_alpha * math.sqrt(discordance) + z_beta * math.sqrt(discordance - d2)) ** 2 / d2
    return math.ceil(n)


def power_at(n: int, effect: float, discordance: float, alpha: float = 0.05) -> float:
    """Power to detect `effect` with `n` cases (two-sided test; the far tail is ignored)."""
    _check(effect, discordance, alpha)
    if n < 1:
        raise ValueError("n must be positive")
    z_alpha = _NORMAL.inv_cdf(1 - alpha / 2)
    z = (abs(effect) * math.sqrt(n) - z_alpha * math.sqrt(discordance)) / math.sqrt(discordance - effect**2)
    return _NORMAL.cdf(z)


def minimum_detectable_effect(n: int, discordance: float, alpha: float = 0.05, power: float = 0.8) -> float | None:
    """Smallest |effect| detectable with `n` cases at the given power.

    Returns None if no effect is detectable (n too small for this discordance).
    """
    if not 0 < power < 1:
        raise ValueError("Power must be in (0, 1)")
    lo, hi = 1e-9, discordance * (1 - 1e-9)
    if power_at(n, hi, discordance, alpha) < power:
        return None
    for _ in range(100):
        mid = (lo + hi) / 2
        if power_at(n, mid, discordance, alpha) >= power:
            hi = mid
        else:
            lo = mid
    return hi


def simulate_power(
    n: int,
    effect: float,
    discordance: float,
    alpha: float = 0.05,
    simulations: int = 4000,
    seed: int = 0,
) -> float:
    """Monte Carlo power of the McNemar z-test, as a check on :func:`power_at`."""
    _check(effect, discordance, alpha)
    p01 = (discordance + effect) / 2  # candidate wins
    p10 = (discordance - effect) / 2  # candidate loses
    z_alpha = _NORMAL.inv_cdf(1 - alpha / 2)
    rng = random.Random(seed)
    rejections = 0
    for _ in range(simulations):
        wins = losses = 0
        for _ in range(n):
            u = rng.random()
            if u < p01:
                wins += 1
            elif u < p01 + p10:
                losses += 1
        if wins + losses and abs(wins - losses) / math.sqrt(wins + losses) > z_alpha:
            rejections += 1
    return rejections / simulations
