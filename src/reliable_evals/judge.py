"""Can the LLM judge be trusted?

Before an LLM judge replaces human grading, measure it against human labels
on the same items: chance-corrected agreement (Cohen's kappa) and, for
pass/fail labels, whether it is systematically lenient or strict.
"""

from __future__ import annotations

import random
from collections import Counter
from collections.abc import Hashable, Sequence


def cohen_kappa(human: Sequence[Hashable], judge: Sequence[Hashable]) -> float | None:
    """Cohen's kappa. None when undefined (both raters always give the same single label)."""
    if not human or len(human) != len(judge):
        raise ValueError("Need equal nonzero numbers of human and judge labels")
    n = len(human)
    observed = sum(h == j for h, j in zip(human, judge, strict=True)) / n
    h_counts, j_counts = Counter(human), Counter(judge)
    expected = sum(h_counts[k] * j_counts[k] for k in h_counts) / n**2
    if expected == 1:
        return None
    return (observed - expected) / (1 - expected)


def judge_agreement(
    human: Sequence[Hashable],
    judge: Sequence[Hashable],
    iterations: int = 2000,
    seed: int = 42,
    confidence: float = 0.95,
) -> dict:
    """Agreement report: observed agreement, kappa with a bootstrap CI, confusion counts.

    For binary labels (0/1, 1 = pass) it adds pass rates, bias (judge pass rate
    minus human pass rate; positive means lenient), and the judge's precision
    and recall against human passes.
    """
    kappa = cohen_kappa(human, judge)
    n = len(human)
    rng = random.Random(seed)
    boots = []
    for _ in range(iterations):
        picks = [rng.randrange(n) for _ in range(n)]
        k = cohen_kappa([human[i] for i in picks], [judge[i] for i in picks])
        if k is not None:
            boots.append(k)
    ci = None
    if len(boots) >= iterations // 2:
        boots.sort()
        tail = (1 - confidence) / 2
        ci = (boots[int(tail * (len(boots) - 1))], boots[int((1 - tail) * (len(boots) - 1))])
    confusion: dict[str, dict[str, int]] = {}
    for h, j in zip(human, judge, strict=True):
        row = confusion.setdefault(str(h), {})
        row[str(j)] = row.get(str(j), 0) + 1
    report: dict = {
        "n": n,
        "agreement": sum(h == j for h, j in zip(human, judge, strict=True)) / n,
        "cohen_kappa": kappa,
        "kappa_ci": ci,
        "confusion_human_by_judge": confusion,
    }
    if set(human) | set(judge) <= {0, 1}:
        tp = sum(h == 1 and j == 1 for h, j in zip(human, judge, strict=True))
        judge_pass, human_pass = sum(judge), sum(human)
        report.update(
            {
                "human_pass_rate": human_pass / n,
                "judge_pass_rate": judge_pass / n,
                "judge_bias": (judge_pass - human_pass) / n,
                "judge_precision": tp / judge_pass if judge_pass else None,
                "judge_recall": tp / human_pass if human_pass else None,
            }
        )
    return report
