"""Does the change hurt any segment?

An overall improvement can hide a regression in one segment (a task type,
language, or customer group). Testing many segments inflates false alarms, so
p-values are Holm-adjusted across segments. When cases are clustered (several
turns per session), pass the cluster labels: intervals then come from the
cluster bootstrap and p-values from the cluster sign-flip test.
"""

from __future__ import annotations

from collections.abc import Hashable, Sequence

from .statistics import (
    cluster_bootstrap_delta,
    cluster_sign_flip_test,
    holm_adjust,
    mcnemar_exact,
    paired_bootstrap_delta,
)


def segment_report(
    baseline: Sequence[int],
    candidate: Sequence[int],
    segments: Sequence[Hashable],
    clusters: Sequence[Hashable] | None = None,
    alpha: float = 0.05,
    iterations: int = 2000,
    seed: int = 42,
) -> list[dict]:
    """Per-segment accuracies, delta with a bootstrap CI, a p-value, and the Holm-adjusted p-value.

    A segment is flagged as a significant regression (or improvement) when its
    delta is negative (positive) and its Holm-adjusted p-value is below alpha.
    """
    if len(segments) != len(baseline) or len(baseline) != len(candidate):
        raise ValueError("Need one segment label per case")
    if clusters is not None and len(clusters) != len(baseline):
        raise ValueError("Need one cluster label per case")
    if not 0 < alpha < 1:
        raise ValueError("Alpha must be in (0, 1)")
    groups: dict[Hashable, list[int]] = {}
    for i, key in enumerate(segments):
        groups.setdefault(key, []).append(i)
    rows = []
    for key in sorted(groups, key=str):
        idx = groups[key]
        b = [baseline[i] for i in idx]
        c = [candidate[i] for i in idx]
        n = len(idx)
        test = mcnemar_exact(b, c)
        row_clusters = [clusters[i] for i in idx] if clusters is not None else None
        if row_clusters is not None and len(set(row_clusters)) >= 2:
            ci = cluster_bootstrap_delta(b, c, row_clusters, iterations=iterations, seed=seed)
            p_value = cluster_sign_flip_test(b, c, row_clusters, seed=seed)["p_value"]
            method = "cluster_sign_flip"
        else:
            ci = paired_bootstrap_delta(b, c, iterations=iterations, seed=seed)
            p_value = test["p_value"]
            method = "mcnemar_exact"
        rows.append(
            {
                "segment": key,
                "n": n,
                "baseline_accuracy": sum(b) / n,
                "candidate_accuracy": sum(c) / n,
                "delta": (sum(c) - sum(b)) / n,
                "delta_ci": ci,
                "wins": test["wins"],
                "losses": test["losses"],
                "test": method,
                "p_value": p_value,
            }
        )
    for row, adj in zip(rows, holm_adjust([r["p_value"] for r in rows]), strict=True):
        row["p_value_holm"] = adj
        row["significant_regression"] = row["delta"] < 0 and adj < alpha
        row["significant_improvement"] = row["delta"] > 0 and adj < alpha
    return rows
