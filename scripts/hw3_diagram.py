"""Architecture diagram for HW3: the HW2 baseline and the issue-attention design.

    python scripts/hw3_diagram.py      # writes outputs/hw3/figures/fig1_architecture.png

Drawn at 14 x 6.4 in with large fonts so that it stays legible at a 7-inch page width.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

PROJECT = Path(__file__).resolve().parents[1]
FIGURES = PROJECT / "outputs" / "hw3" / "figures"

SURFACE = "#fcfcfb"
TEXT = "#0b0b0b"
TEXT_SECONDARY = "#52514e"
NEUTRAL_FILL = "#f0efec"
NEUTRAL_EDGE = "#8c8b86"
NEW_FILL = "#cde2fb"
NEW_EDGE = "#2a78d6"
ARROW = "→"
MINUS = "−"
PI = "π"
ALPHA = "α"
SIGMA = "Σ"
DOT = "·"
NL = "\n"


def box(axis, x, y, w, h, title, body="", new=False, title_size=14):
    axis.add_patch(
        FancyBboxPatch(
            (x, y), w, h,
            boxstyle="round,pad=0.02,rounding_size=0.08",
            facecolor=NEW_FILL if new else NEUTRAL_FILL,
            edgecolor=NEW_EDGE if new else NEUTRAL_EDGE,
            linewidth=2.0 if new else 1.3,
        )
    )
    if body:
        axis.text(x + w / 2, y + h - 0.12, title, ha="center", va="top", fontsize=title_size,
                  fontweight="bold", color=TEXT)
        axis.text(x + w / 2, y + h - 0.5, body, ha="center", va="top", fontsize=11,
                  color=TEXT_SECONDARY, linespacing=1.35)
    else:
        axis.text(x + w / 2, y + h / 2, title, ha="center", va="center", fontsize=title_size,
                  fontweight="bold", color=TEXT)


def arrow(axis, start, end, new=False):
    axis.add_patch(
        FancyArrowPatch(start, end, arrowstyle="-|>", mutation_scale=16, linewidth=1.6,
                        color=NEW_EDGE if new else NEUTRAL_EDGE, shrinkA=2, shrinkB=2)
    )


def main() -> None:
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig, axis = plt.subplots(figsize=(14, 6.6))
    fig.patch.set_facecolor(SURFACE)
    axis.set_xlim(0, 14)
    axis.set_ylim(0, 6.6)
    axis.axis("off")

    # ---------------- A. Baseline ----------------
    axis.text(0.1, 6.58, "A. Baseline (HW2): 24,450 parameters", fontsize=17, fontweight="bold",
              color=TEXT, va="top")
    box(axis, 0.1, 3.8, 4.5, 2.2, "188 input features", NL.join([
        "13 numeric (stance, length, Elo, ...)",
        "24 debate category (one-hot)",
        "33 political / religious ideology",
        "48 voter big-issue stances (+1 / -1 / 0)",
        "6 hand-made belief features",
        "64 argument-text hash (32 per side)",
    ]))
    row_y, row_h = 4.5, 0.9
    stages = [
        (f"Linear{NL}188 {ARROW} 128", 4.95, 1.55),
        ("Tanh", 6.85, 1.05),
        (f"Dropout{NL}0.3", 8.25, 1.35),
        (f"Linear{NL}128 {ARROW} 2", 9.95, 1.5),
        (f"Softmax{NL}Stay / Switch", 11.8, 2.1),
    ]
    previous = (4.6, row_y + row_h / 2)
    for label, x, width in stages:
        box(axis, x, row_y, width, row_h, label, title_size=13)
        arrow(axis, previous, (x, row_y + row_h / 2))
        previous = (x + width, row_y + row_h / 2)

    axis.plot([0.1, 13.9], [3.68, 3.68], color="#d6d5d0", linewidth=1.2)

    # ---------------- B. HW3 design ----------------
    axis.text(0.1, 3.55, "B. HW3: issue-attention layer (+1,200 parameters; new parts in blue)",
              fontsize=17, fontweight="bold", color=TEXT, va="top")
    inputs = [
        ("Category c (24)", 2.35),
        ("Voter v (48)", 1.6),
        ("Backed debater (48)", 0.85),
        ("Opponent (48)", 0.1),
    ]
    for label, y in inputs:
        box(axis, 0.1, y, 3.1, 0.6, label, title_size=12.5)
    box(axis, 3.7, 2.05, 4.0, 1.1, "Issue relevance", NL.join([
        f"{PI} = softmax(b + W{DOT}c)",
        "starts uniform: b = W = 0",
    ]), new=True)
    arrow(axis, (3.2, 2.65), (3.7, 2.6), new=True)
    box(axis, 3.7, 0.1, 4.0, 1.75, "Masked weighting", NL.join([
        "m_s[i] = 1 if both answered issue i",
        f"{ALPHA}_s = {PI}{DOT}m_s / {SIGMA} {PI}{DOT}m_s",
        f"A_s = {SIGMA} {ALPHA}_s {DOT} v {DOT} d_s   (agreement)",
        f"C_s = {SIGMA} {PI} {DOT} m_s   (coverage)",
    ]), new=True)
    for _, y in inputs[1:]:
        arrow(axis, (3.2, y + 0.3), (3.7, min(max(y + 0.3, 0.3), 1.65)), new=True)
    arrow(axis, (5.7, 2.05), (5.7, 1.85), new=True)
    box(axis, 8.3, 0.35, 3.0, 1.5, "5 learned features", NL.join([
        "A_same, C_same",
        "A_opp, C_opp",
        f"D = A_opp {MINUS} A_same",
    ]), new=True)
    arrow(axis, (7.7, 1.0), (8.3, 1.1), new=True)
    box(axis, 11.7, 0.35, 2.25, 1.5, "Same MLP as A", NL.join([
        "183 HW2 features",
        "+ 5 learned features",
    ]), title_size=13)
    arrow(axis, (11.3, 1.1), (11.7, 1.1))

    fig.savefig(FIGURES / "fig1_architecture.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
