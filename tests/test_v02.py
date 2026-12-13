"""Tests for v0.2: each method is checked against a hand-computed value or a simulation."""

import json
import random
from math import comb
from pathlib import Path

import pytest

from reliable_evals.cli import evaluate, main
from reliable_evals.judge import cohen_kappa, judge_agreement
from reliable_evals.power import (
    discordance_rate,
    minimum_detectable_effect,
    power_at,
    sample_size,
    simulate_power,
)
from reliable_evals.segments import segment_report
from reliable_evals.statistics import (
    cluster_bootstrap_delta,
    cluster_sign_flip_test,
    holm_adjust,
    mcnemar_exact,
    paired_bootstrap_delta,
)

SESSIONS = Path("examples/synthetic_sessions.jsonl")
JUDGE = Path("examples/synthetic_judge.jsonl")


def pairs(wins: int, losses: int, both_right: int = 0, both_wrong: int = 0) -> tuple[list[int], list[int]]:
    baseline = [0] * wins + [1] * losses + [1] * both_right + [0] * both_wrong
    candidate = [1] * wins + [0] * losses + [1] * both_right + [0] * both_wrong
    return baseline, candidate


# --- McNemar --------------------------------------------------------------


def test_mcnemar_matches_binomial_by_hand():
    b, c = pairs(wins=8, losses=2, both_right=30)
    result = mcnemar_exact(b, c)
    assert (result["wins"], result["losses"]) == (8, 2)
    assert result["p_value"] == pytest.approx(2 * (comb(10, 0) + comb(10, 1) + comb(10, 2)) / 2**10)  # 0.109375


def test_mcnemar_no_discordant_cases():
    assert mcnemar_exact([1, 0, 1], [1, 0, 1])["p_value"] == 1.0


def test_mcnemar_is_symmetric_and_handles_large_n():
    b, c = pairs(wins=700, losses=640, both_right=2000)
    assert mcnemar_exact(b, c)["p_value"] == pytest.approx(mcnemar_exact(c, b)["p_value"])
    assert 0 < mcnemar_exact(b, c)["p_value"] < 1


# --- Holm -----------------------------------------------------------------


def test_holm_worked_example():
    # sorted: 0.005*4=0.02, 0.01*3=0.03, 0.03*2=0.06, max(0.06, 0.04*1)=0.06
    assert holm_adjust([0.01, 0.04, 0.03, 0.005]) == pytest.approx([0.03, 0.06, 0.06, 0.02])


def test_holm_caps_at_one_and_keeps_order():
    assert holm_adjust([0.5, 0.9]) == [1.0, 1.0]
    assert holm_adjust([]) == []


# --- Bootstraps -----------------------------------------------------------


def test_bootstrap_v01_behavior_unchanged():
    assert paired_bootstrap_delta([0, 1], [0, 1]) == (0.0, 0.0)
    lo, hi = paired_bootstrap_delta(*pairs(wins=30, losses=10, both_right=60))
    assert lo < 0.2 < hi


def test_cluster_bootstrap_is_wider_when_clusters_move_together():
    # 20 sessions of 10 turns: each session is all wins or all losses.
    baseline, candidate, clusters = [], [], []
    for s in range(20):
        win = s % 2 == 0
        baseline += [0 if win else 1] * 10
        candidate += [1 if win else 0] * 10
        clusters += [s] * 10
    case_lo, case_hi = paired_bootstrap_delta(baseline, candidate)
    clu_lo, clu_hi = cluster_bootstrap_delta(baseline, candidate, clusters)
    assert (clu_hi - clu_lo) > 2 * (case_hi - case_lo)


def test_cluster_bootstrap_needs_two_clusters():
    with pytest.raises(ValueError):
        cluster_bootstrap_delta([0, 1], [1, 1], ["a", "a"])


# --- Cluster sign-flip test -----------------------------------------------


def test_sign_flip_detects_consistent_wins():
    b, c = pairs(wins=40, losses=0, both_right=40)
    clusters = [i % 20 for i in range(80)]
    assert cluster_sign_flip_test(b, c, clusters, iterations=2000)["p_value"] < 0.001


def test_sign_flip_is_calibrated_under_the_null():
    """Under no true difference, about 5% of runs should be flagged at alpha=0.05."""
    rng = random.Random(0)
    runs, hits = 400, 0
    for run in range(runs):
        b, c, clusters = [], [], []
        for s in range(30):
            fit = rng.gauss(0, 1)  # session-level noise shared by all its turns
            for _ in range(8):
                u = rng.random()
                b.append(int(u < 0.75 - 0.1 * fit))
                c.append(int(u < 0.75 + 0.1 * fit))
                clusters.append(s)
        hits += cluster_sign_flip_test(b, c, clusters, iterations=500, seed=run)["p_value"] < 0.05
    assert 0.02 <= hits / runs <= 0.08


# --- Power ----------------------------------------------------------------


def test_formula_power_matches_simulation():
    n = sample_size(effect=-0.03, discordance=0.12, power=0.8)
    simulated = simulate_power(n, effect=-0.03, discordance=0.12, simulations=2000, seed=1)
    assert simulated == pytest.approx(0.8, abs=0.03)


def test_sample_size_and_power_are_inverses():
    n = sample_size(0.02, 0.10)
    assert power_at(n, 0.02, 0.10) >= 0.8
    assert power_at(n - 1, 0.02, 0.10) < 0.8


def test_doubling_discordance_roughly_doubles_n():
    ratio = sample_size(0.02, 0.20) / sample_size(0.02, 0.10)
    assert 1.9 < ratio < 2.1


def test_minimum_detectable_effect():
    mde = minimum_detectable_effect(1000, 0.10)
    assert power_at(1000, mde, 0.10) == pytest.approx(0.8, abs=1e-6)
    assert minimum_detectable_effect(1, 0.10) is None


def test_power_input_checks():
    with pytest.raises(ValueError):
        sample_size(0.0, 0.1)
    with pytest.raises(ValueError):
        sample_size(0.2, 0.1)  # an effect can't exceed the discordance
    assert discordance_rate([1, 0, 1, 1], [1, 1, 0, 1]) == 0.5


# --- Judge ----------------------------------------------------------------


def test_kappa_textbook_example():
    # 50 items: 20 yes/yes, 5 yes/no, 10 no/yes, 15 no/no. po=0.7, pe=0.5, kappa=0.4
    human = [1] * 20 + [1] * 5 + [0] * 10 + [0] * 15
    judge = [1] * 20 + [0] * 5 + [1] * 10 + [0] * 15
    assert cohen_kappa(human, judge) == pytest.approx(0.4)
    report = judge_agreement(human, judge, iterations=500)
    assert report["agreement"] == pytest.approx(0.7)
    assert report["judge_bias"] == pytest.approx(0.1)  # judge passes 30/50, humans 25/50
    assert report["kappa_ci"][0] < 0.4 < report["kappa_ci"][1]


def test_kappa_undefined_and_categorical():
    assert cohen_kappa(["a", "a"], ["a", "a"]) is None
    assert cohen_kappa(["a", "b", "c"], ["a", "b", "c"]) == 1.0
    assert "judge_bias" not in judge_agreement(["a", "b", "c"], ["a", "c", "c"], iterations=200)


# --- Segments -------------------------------------------------------------


def test_segment_report_flags_only_the_regressing_segment():
    b1, c1 = pairs(wins=0, losses=25, both_right=75)  # segment "x": candidate much worse
    b2, c2 = pairs(wins=5, losses=5, both_right=90)  # segment "y": no change
    rows = segment_report(b1 + b2, c1 + c2, ["x"] * 100 + ["y"] * 100, iterations=500)
    by_name = {r["segment"]: r for r in rows}
    assert by_name["x"]["significant_regression"] and not by_name["y"]["significant_regression"]
    assert by_name["x"]["delta"] == pytest.approx(-0.25)
    assert by_name["x"]["p_value_holm"] >= by_name["x"]["p_value"]


def test_segment_report_uses_cluster_test_when_given_clusters():
    b, c = pairs(wins=10, losses=10, both_right=80)
    rows = segment_report(b, c, ["x"] * 100, clusters=[i % 10 for i in range(100)], iterations=500)
    assert rows[0]["test"] == "cluster_sign_flip"


# --- End to end on the example data -----------------------------------------


def test_example_story_point_gate_passes_but_cluster_gate_does_not():
    point = evaluate(SESSIONS)
    naive = evaluate(SESSIONS, tolerance=0.02, gate="ci")
    clustered = evaluate(SESSIONS, tolerance=0.02, gate="ci", cluster_field="session_id")
    assert point["regression_gate_passed"] and naive["regression_gate_passed"]
    assert not clustered["regression_gate_passed"]
    assert clustered["design_effect"] > 1.5
    assert clustered["cluster_delta_ci_95"][0] < naive["delta_ci_95"][0]


def test_cli_power_and_judge(capsys):
    main(["power", "--discordance", "0.1", "--effect", "-0.02"])
    assert json.loads(capsys.readouterr().out)["required_n"] == sample_size(-0.02, 0.1)
    main(["judge", str(JUDGE), "--iterations", "200"])
    report = json.loads(capsys.readouterr().out)
    assert report["n"] == 400 and report["judge_bias"] > 0


def test_cli_legacy_invocation_still_works(capsys):
    main(["examples/synthetic_cases.jsonl"])
    assert json.loads(capsys.readouterr().out)["n"] == 6


def test_cli_reports_bad_json_with_line_number(tmp_path):
    bad = tmp_path / "bad.jsonl"
    bad.write_text('{"id": "1"}\nnot json\n')
    with pytest.raises(SystemExit, match="bad.jsonl:2"):
        main([str(bad)])
