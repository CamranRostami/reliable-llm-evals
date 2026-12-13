"""Draw docs/false_alarms.png from docs/false_alarm_experiment.md.

pip install matplotlib   # figures only; the package itself has no dependencies
python scripts/false_alarm_experiment.py
python scripts/make_figures.py
"""

from __future__ import annotations

import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
SOURCE = ROOT / "docs" / "false_alarm_experiment.md"
OUT = ROOT / "docs" / "false_alarms.png"

SURFACE, INK, MUTED, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
MCNEMAR, CLUSTER = "#2a78d6", "#eb6834"  # categorical slots 1 and 2, validated for the light surface


def read_table() -> tuple[list[float], list[float], list[float]]:
    rows = re.findall(r"^\| ([\d.]+) \| ([\d.]+)% \| ([\d.]+)% \|$", SOURCE.read_text(), flags=re.M)
    if not rows:
        raise SystemExit(f"No results table in {SOURCE}; run scripts/false_alarm_experiment.py first")
    spread = [float(r[0]) for r in rows]
    return spread, [float(r[1]) for r in rows], [float(r[2]) for r in rows]


def main() -> None:
    spread, mcnemar, cluster = read_table()
    runs = re.search(r"--runs (\d+)", SOURCE.read_text())
    fig, ax = plt.subplots(figsize=(8, 4.6), dpi=200)
    fig.patch.set_facecolor(SURFACE)
    ax.set_facecolor(SURFACE)

    ax.axhline(5, color=MUTED, linewidth=1.2, linestyle=(0, (4, 3)), zorder=1)
    ax.text(0.45, 5.8, "Nominal 5% false-alarm rate", color=MUTED, fontsize=9, va="bottom")

    for values, color, marker, label in (
        (mcnemar, MCNEMAR, "o", "McNemar (assumes independent turns)"),
        (cluster, CLUSTER, "s", "Cluster sign-flip test"),
    ):
        ax.plot(
            spread,
            values,
            color=color,
            linewidth=2,
            marker=marker,
            markersize=8,
            markeredgecolor=SURFACE,
            markeredgewidth=2,
            label=label,
            zorder=3,
        )
        below = abs(values[-1] - 5) < 1.5  # keep the label off the 5% reference line
        ax.annotate(
            f"{values[-1]:.1f}%",
            (spread[-1], values[-1]),
            xytext=(10, -6 if below else 0),
            textcoords="offset points",
            va="top" if below else "center",
            color=INK,
            fontsize=10,
        )

    ax.set_xlabel("How much one system suits some sessions better than the other (logit SD)", color=MUTED, fontsize=9)
    ax.set_ylabel("Runs flagged as significant (%)", color=MUTED, fontsize=9)
    ax.set_xticks(spread)
    ax.set_xlim(spread[0] - 0.08, spread[-1] + 0.22)
    ax.set_ylim(0, max(mcnemar) * 1.15)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(colors=MUTED, labelsize=9, length=0)

    fig.suptitle(
        "When nothing changed, how often does each test claim a difference?",
        x=0.06,
        ha="left",
        color=INK,
        fontsize=12,
        fontweight="bold",
    )
    ax.set_title(
        f"Baseline and candidate equally good · 720 turns in 60 sessions · {runs.group(1) if runs else ''} "
        "simulated evaluations per point · synthetic data",
        loc="left",
        color=MUTED,
        fontsize=8.5,
    )
    ax.legend(loc="upper left", frameon=False, fontsize=9, labelcolor=INK)
    fig.tight_layout()
    fig.savefig(OUT, facecolor=SURFACE)
    print(f"wrote {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
