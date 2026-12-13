"""Reliable LLM evals: paired comparisons with honest uncertainty."""

from .judge import cohen_kappa, judge_agreement
from .metrics import compare_cases, match
from .power import discordance_rate, minimum_detectable_effect, power_at, sample_size, simulate_power
from .segments import segment_report
from .statistics import (
    cluster_bootstrap_delta,
    cluster_sign_flip_test,
    holm_adjust,
    mcnemar_exact,
    paired_bootstrap_delta,
)

__version__ = "0.2.0"

__all__ = [
    "cluster_bootstrap_delta",
    "cluster_sign_flip_test",
    "cohen_kappa",
    "compare_cases",
    "discordance_rate",
    "holm_adjust",
    "judge_agreement",
    "match",
    "mcnemar_exact",
    "minimum_detectable_effect",
    "paired_bootstrap_delta",
    "power_at",
    "sample_size",
    "segment_report",
    "simulate_power",
]
