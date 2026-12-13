"""Generate the synthetic example datasets (stdlib only, deterministic).

    python scripts/make_synthetic.py

examples/synthetic_sessions.jsonl
    720 support-assistant turns in 60 sessions across 4 segments. Turns in the
    same session share a difficulty, so outcomes are correlated within a
    session. Both systems see the same turns and mostly succeed or fail
    together (common random numbers). The candidate's true effect differs by
    segment (better on three, worse on "disputes") and also by session: one
    system suits some sessions' phrasing better than the other does, so wins
    and losses cluster. Parameters were chosen to illustrate these effects.

examples/synthetic_judge.jsonl
    400 items with a human pass/fail label and an LLM judge label. The judge
    agrees on most items but is lenient: it passes 30% of human failures.

Everything here is invented. No real users, products, or companies.
"""

from __future__ import annotations

import json
import math
import random
from pathlib import Path

OUT = Path(__file__).resolve().parent.parent / "examples"

BASE_ACCURACY = 0.80
TRUE_EFFECT = {"account_access": 0.04, "billing": 0.06, "disputes": -0.10, "general": 0.03}
SESSIONS, TURNS = 60, 12
SESSION_SD = 1.0  # spread of session difficulty, logit scale
SHARED_DRAW = 0.8  # chance the candidate reuses the baseline's random draw on a turn
SESSION_FIT_SD = 0.8  # how much better one system suits some sessions than the other, logit scale


def logit(p: float) -> float:
    return math.log(p / (1 - p))


def sigmoid(x: float) -> float:
    return 1 / (1 + math.exp(-x))


def sessions(
    rng: random.Random,
    effects: dict[str, float] = TRUE_EFFECT,
    n_sessions: int = SESSIONS,
    session_fit_sd: float = SESSION_FIT_SD,
) -> list[dict]:
    rows = []
    segments = sorted(effects)
    for s in range(n_sessions):
        segment = segments[s % len(segments)]
        difficulty = rng.gauss(0, SESSION_SD)
        fit = rng.gauss(0, session_fit_sd)  # split symmetrically: with zero effect the systems are exchangeable
        for t in range(TURNS):
            p_base = sigmoid(logit(BASE_ACCURACY) - difficulty - fit / 2)
            p_cand = sigmoid(logit(BASE_ACCURACY + effects[segment]) - difficulty + fit / 2)
            u = rng.random()
            u_cand = u if rng.random() < SHARED_DRAW else rng.random()
            answer = f"resolution-{s:02d}-{t:02d}"
            rows.append(
                {
                    "id": f"s{s:02d}-t{t:02d}",
                    "session_id": f"s{s:02d}",
                    "segment": segment,
                    "reference": answer,
                    "baseline_response": answer if u < p_base else "escalate to agent",
                    "candidate_response": answer if u_cand < p_cand else "escalate to agent",
                }
            )
    return rows


def judge(rng: random.Random, n: int = 400) -> list[dict]:
    rows = []
    for i in range(n):
        human = int(rng.random() < 0.65)
        judge_label = int(rng.random() < (0.95 if human else 0.30))
        rows.append({"id": f"j{i:03d}", "human_label": human, "judge_label": judge_label})
    return rows


def write(path: Path, rows: list[dict]) -> None:
    path.write_text("".join(json.dumps(r, separators=(",", ":")) + "\n" for r in rows))
    print(f"wrote {len(rows)} rows to {path.relative_to(OUT.parent)}")


if __name__ == "__main__":
    write(OUT / "synthetic_sessions.jsonl", sessions(random.Random(7)))
    write(OUT / "synthetic_judge.jsonl", judge(random.Random(11)))
