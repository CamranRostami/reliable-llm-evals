"""Command line: compare two systems, plan sample size, or audit an LLM judge.

reliable-evals [compare] DATASET.jsonl [options]   # default command
reliable-evals power --discordance 0.1 --effect -0.02
reliable-evals judge LABELS.jsonl
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

from .judge import judge_agreement
from .metrics import compare_cases, match
from .power import discordance_rate, minimum_detectable_effect, power_at, sample_size
from .segments import segment_report
from .statistics import cluster_bootstrap_delta, cluster_sign_flip_test, mcnemar_exact, paired_bootstrap_delta

COMMANDS = ("compare", "power", "judge")


def load_jsonl(path: Path) -> list[dict]:
    rows = []
    for number, line in enumerate(path.read_text().splitlines(), start=1):
        if line.strip():
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as err:
                raise ValueError(f"{path}:{number}: invalid JSON ({err.msg})") from err
    return rows


def _field(cases: list[dict], name: str) -> list[str]:
    if any(name not in row for row in cases):
        raise ValueError(f"Every case needs a '{name}' field")
    return [str(row[name]) for row in cases]


def evaluate(
    path: Path,
    tolerance: float = 0.0,
    *,
    gate: str = "point",
    segment_field: str | None = None,
    cluster_field: str | None = None,
    fail_on_segment_regression: bool = False,
    alpha: float = 0.05,
    iterations: int = 2000,
    seed: int = 42,
) -> dict:
    """Compare baseline and candidate responses in a JSONL file.

    gate="point" (v0.1 behavior) passes if delta >= -tolerance.
    gate="ci" passes only if the lower 95% bound of the delta is >= -tolerance,
    i.e. the data rule out a regression larger than the tolerance. With a
    cluster field, the cluster bootstrap interval is used.
    """
    if not 0 <= tolerance <= 1:
        raise ValueError("Tolerance must be between zero and one")
    if gate not in ("point", "ci"):
        raise ValueError("gate must be 'point' or 'ci'")
    cases = load_jsonl(path)
    report = compare_cases(cases)
    baseline = [match(r["baseline_response"], r["reference"]) for r in cases]
    candidate = [match(r["candidate_response"], r["reference"]) for r in cases]
    report["delta_ci_95"] = paired_bootstrap_delta(baseline, candidate, iterations=iterations, seed=seed)
    report["mcnemar_p_value"] = mcnemar_exact(baseline, candidate)["p_value"]
    report["discordance_rate"] = discordance_rate(baseline, candidate)
    interval = report["delta_ci_95"]
    clusters = _field(cases, cluster_field) if cluster_field else None
    if clusters is not None:
        report["n_clusters"] = len(set(clusters))
        report["cluster_delta_ci_95"] = cluster_bootstrap_delta(
            baseline, candidate, clusters, iterations=iterations, seed=seed
        )
        report["cluster_p_value"] = cluster_sign_flip_test(baseline, candidate, clusters, seed=seed)["p_value"]
        case_width = report["delta_ci_95"][1] - report["delta_ci_95"][0]
        cluster_width = report["cluster_delta_ci_95"][1] - report["cluster_delta_ci_95"][0]
        if case_width > 0:
            # Kish design effect, estimated from the ratio of interval widths (variance ratio).
            deff = (cluster_width / case_width) ** 2
            report["design_effect"] = deff
            report["effective_n"] = report["n"] / deff
        interval = report["cluster_delta_ci_95"]
    passed = report["delta"] >= -tolerance if gate == "point" else interval[0] >= -tolerance
    if segment_field:
        report["segments"] = segment_report(
            baseline,
            candidate,
            _field(cases, segment_field),
            clusters=clusters,
            alpha=alpha,
            iterations=iterations,
            seed=seed,
        )
        if fail_on_segment_regression and any(s["significant_regression"] for s in report["segments"]):
            passed = False
    report["gate"] = gate
    report["regression_gate_passed"] = passed
    return report


def _compare(argv: list[str]) -> int:
    p = argparse.ArgumentParser(prog="reliable-evals compare", description="Paired comparison of two systems.")
    p.add_argument("dataset", type=Path)
    p.add_argument("--tolerance", type=float, default=0.0, help="Allowed accuracy drop (default 0)")
    p.add_argument(
        "--gate",
        choices=("point", "ci"),
        default="point",
        help="point: delta >= -tolerance. ci: lower 95%% bound >= -tolerance",
    )
    p.add_argument("--segment-field", help="Report per segment, Holm-adjusted (e.g. 'segment')")
    p.add_argument("--cluster-field", help="Cluster bootstrap over this field (e.g. 'session_id')")
    p.add_argument(
        "--fail-on-segment-regression", action="store_true", help="Fail the gate if any segment regresses significantly"
    )
    p.add_argument("--alpha", type=float, default=0.05)
    p.add_argument("--iterations", type=int, default=2000)
    p.add_argument("--seed", type=int, default=42)
    a = p.parse_args(argv)
    report = evaluate(
        a.dataset,
        a.tolerance,
        gate=a.gate,
        segment_field=a.segment_field,
        cluster_field=a.cluster_field,
        fail_on_segment_regression=a.fail_on_segment_regression,
        alpha=a.alpha,
        iterations=a.iterations,
        seed=a.seed,
    )
    print(json.dumps(report, indent=2))
    return 0 if report["regression_gate_passed"] else 1


def _power(argv: list[str]) -> int:
    p = argparse.ArgumentParser(
        prog="reliable-evals power",
        description="Sample size or minimum detectable effect for a paired comparison (McNemar, Connor 1987).",
    )
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--discordance", type=float, help="Share of cases where the systems disagree")
    src.add_argument("--pilot", type=Path, help="Estimate discordance from a pilot JSONL comparison")
    goal = p.add_mutually_exclusive_group(required=True)
    goal.add_argument("--effect", type=float, help="Delta to detect, e.g. -0.02 for a 2-point regression")
    goal.add_argument("--n", type=int, help="Number of cases you have")
    p.add_argument("--alpha", type=float, default=0.05)
    p.add_argument("--power", type=float, default=0.8)
    p.add_argument(
        "--design-effect",
        type=float,
        default=1.0,
        help="Variance inflation from clustering (from `compare --cluster-field`); default 1",
    )
    a = p.parse_args(argv)
    if a.design_effect < 1:
        raise ValueError("Design effect must be at least 1")
    discordance = a.discordance
    if a.pilot:
        cases = load_jsonl(a.pilot)
        compare_cases(cases)  # validates the file
        discordance = discordance_rate(
            [match(r["baseline_response"], r["reference"]) for r in cases],
            [match(r["candidate_response"], r["reference"]) for r in cases],
        )
    out: dict = {"discordance": discordance, "alpha": a.alpha, "power": a.power, "design_effect": a.design_effect}
    if a.effect is not None:
        n_independent = sample_size(a.effect, discordance, a.alpha, a.power)
        out.update(effect=a.effect, required_n=math.ceil(n_independent * a.design_effect))
    else:
        effective = max(1, int(a.n / a.design_effect))
        mde = minimum_detectable_effect(effective, discordance, a.alpha, a.power)
        out.update(n=a.n, effective_n=effective, minimum_detectable_effect=mde)
        if mde is not None:
            out["power_at_mde"] = power_at(effective, mde, discordance, a.alpha)
    print(json.dumps(out, indent=2))
    return 0


def _judge(argv: list[str]) -> int:
    p = argparse.ArgumentParser(prog="reliable-evals judge", description="Agreement between an LLM judge and humans.")
    p.add_argument("dataset", type=Path)
    p.add_argument("--human-field", default="human_label")
    p.add_argument("--judge-field", default="judge_label")
    p.add_argument("--iterations", type=int, default=2000)
    p.add_argument("--seed", type=int, default=42)
    a = p.parse_args(argv)
    rows = load_jsonl(a.dataset)
    for name in (a.human_field, a.judge_field):
        if any(name not in r for r in rows):
            raise SystemExit(f"Every row needs a '{name}' field")
    report = judge_agreement(
        [r[a.human_field] for r in rows], [r[a.judge_field] for r in rows], iterations=a.iterations, seed=a.seed
    )
    print(json.dumps(report, indent=2))
    return 0


def main(argv: list[str] | None = None) -> None:
    args = list(sys.argv[1:] if argv is None else argv)
    command = args.pop(0) if args and args[0] in COMMANDS else "compare"
    handler = {"compare": _compare, "power": _power, "judge": _judge}[command]
    try:
        code = handler(args)
    except ValueError as err:
        raise SystemExit(f"error: {err}") from err
    if code:
        raise SystemExit(code)


if __name__ == "__main__":
    main()
