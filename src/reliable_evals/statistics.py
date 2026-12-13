"""Paired comparisons of binary outcomes.

Outcomes are 1 (correct) or 0 (incorrect) for the same cases scored under a
baseline and a candidate system. The delta is candidate accuracy minus
baseline accuracy.
"""

from __future__ import annotations

import random
from collections.abc import Hashable, Sequence
from math import comb


def _check_pairs(baseline: Sequence[int], candidate: Sequence[int]) -> None:
    if not baseline or len(baseline) != len(candidate):
        raise ValueError("Paired samples must have equal nonzero length")
    if any(v not in (0, 1) for v in [*baseline, *candidate]):
        raise ValueError("Outcomes must be binary (0 or 1)")


def _check_bootstrap_args(iterations: int, confidence: float) -> None:
    if iterations < 100:
        raise ValueError("Use at least 100 bootstrap iterations")
    if not 0 < confidence < 1:
        raise ValueError("Confidence must be between zero and one")


def _percentile_interval(estimates: list[float], confidence: float) -> tuple[float, float]:
    estimates = sorted(estimates)
    tail = (1 - confidence) / 2
    last = len(estimates) - 1
    return estimates[int(tail * last)], estimates[int((1 - tail) * last)]


def paired_bootstrap_delta(
    baseline: Sequence[int],
    candidate: Sequence[int],
    iterations: int = 2000,
    seed: int = 42,
    confidence: float = 0.95,
) -> tuple[float, float]:
    """Percentile bootstrap interval for the accuracy delta, resampling cases.

    Assumes cases are independent. If several cases come from the same user,
    session, or source document, use :func:`cluster_bootstrap_delta`.
    """
    _check_pairs(baseline, candidate)
    _check_bootstrap_args(iterations, confidence)
    differences = [c - b for b, c in zip(baseline, candidate, strict=True)]
    n = len(differences)
    rng = random.Random(seed)
    estimates = [sum(differences[rng.randrange(n)] for _ in range(n)) / n for _ in range(iterations)]
    return _percentile_interval(estimates, confidence)


def cluster_bootstrap_delta(
    baseline: Sequence[int],
    candidate: Sequence[int],
    clusters: Sequence[Hashable],
    iterations: int = 2000,
    seed: int = 42,
    confidence: float = 0.95,
) -> tuple[float, float]:
    """Percentile bootstrap interval for the accuracy delta, resampling whole clusters.

    Cases that share a cluster (a user, session, or source document) tend to
    succeed or fail together, so they carry less information than independent
    cases. Resampling clusters keeps that correlation; resampling cases ignores
    it and gives intervals that are too narrow. Each bootstrap estimate is the
    mean difference over all cases in the resampled clusters.
    """
    _check_pairs(baseline, candidate)
    _check_bootstrap_args(iterations, confidence)
    if len(clusters) != len(baseline):
        raise ValueError("Need one cluster label per case")
    groups: dict[Hashable, list[int]] = {}
    for b, c, key in zip(baseline, candidate, clusters, strict=True):
        groups.setdefault(key, []).append(c - b)
    if len(groups) < 2:
        raise ValueError("Need at least two clusters")
    sums = [sum(g) for g in groups.values()]
    sizes = [len(g) for g in groups.values()]
    k = len(sums)
    rng = random.Random(seed)
    estimates = []
    for _ in range(iterations):
        picks = [rng.randrange(k) for _ in range(k)]
        estimates.append(sum(sums[i] for i in picks) / sum(sizes[i] for i in picks))
    return _percentile_interval(estimates, confidence)


def mcnemar_exact(baseline: Sequence[int], candidate: Sequence[int]) -> dict[str, float | int]:
    """McNemar's exact test: are wins and losses balanced?

    Only discordant cases (one system right, the other wrong) carry information.
    Under the null of equal accuracy, wins ~ Binomial(wins + losses, 0.5).
    Returns the two-sided exact p-value.
    """
    _check_pairs(baseline, candidate)
    wins = sum(c > b for b, c in zip(baseline, candidate, strict=True))
    losses = sum(c < b for b, c in zip(baseline, candidate, strict=True))
    discordant = wins + losses
    if discordant == 0:
        return {"wins": 0, "losses": 0, "p_value": 1.0}
    tail = sum(comb(discordant, k) for k in range(min(wins, losses) + 1))
    p_value = min(1.0, 2 * tail / 2**discordant)
    return {"wins": wins, "losses": losses, "p_value": p_value}


def cluster_sign_flip_test(
    baseline: Sequence[int],
    candidate: Sequence[int],
    clusters: Sequence[Hashable],
    iterations: int = 10000,
    seed: int = 42,
) -> dict[str, float | int]:
    """Cluster-aware test of equal accuracy: a sign-flip permutation test on cluster totals.

    Under the null, the two systems are exchangeable within each cluster, so
    swapping them flips the sign of that cluster's total difference. The
    p-value is the share of random sign flips whose |total| is at least the
    observed |total| (with the +1 correction, so it is never zero). Valid
    whatever the correlation inside a cluster; McNemar's test is not.
    """
    _check_pairs(baseline, candidate)
    if len(clusters) != len(baseline):
        raise ValueError("Need one cluster label per case")
    if iterations < 100:
        raise ValueError("Use at least 100 permutations")
    totals: dict[Hashable, int] = {}
    for b, c, key in zip(baseline, candidate, clusters, strict=True):
        totals[key] = totals.get(key, 0) + (c - b)
    if len(totals) < 2:
        raise ValueError("Need at least two clusters")
    sums = [s for s in totals.values() if s]
    observed = abs(sum(sums))
    rng = random.Random(seed)
    extreme = sum(abs(sum(s if rng.random() < 0.5 else -s for s in sums)) >= observed for _ in range(iterations))
    return {"n_clusters": len(totals), "p_value": (1 + extreme) / (1 + iterations)}


def holm_adjust(p_values: Sequence[float]) -> list[float]:
    """Holm step-down adjustment for multiple comparisons (controls family-wise error).

    Returns adjusted p-values in the input order. Compare each to alpha.
    """
    if any(not 0 <= p <= 1 for p in p_values):
        raise ValueError("p-values must be between zero and one")
    m = len(p_values)
    order = sorted(range(m), key=lambda i: p_values[i])
    adjusted = [0.0] * m
    running_max = 0.0
    for rank, i in enumerate(order):
        running_max = max(running_max, min(1.0, (m - rank) * p_values[i]))
        adjusted[i] = running_max
    return adjusted
