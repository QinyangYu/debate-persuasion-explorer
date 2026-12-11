"""Architecture diagram for HW4: the Siamese belief encoder and its pretraining.

    python scripts/hw4_diagram.py      # writes outputs/hw4/figures/fig1_architecture.png

Drawn at 14 x 7 in with large fonts so that it stays legible at a 7-inch page width.
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
from scripts.hw3_diagram import NL, SURFACE, TEXT, arrow, box  # noqa: E402

FIGURES = PROJECT / "outputs" / "hw4" / "figures"
ARROW = "→"
MINUS = "−"


def main() -> None:
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig, axis = plt.subplots(figsize=(14, 7.0))
    fig.patch.set_facecolor(SURFACE)
    axis.set_xlim(0, 14)
    axis.set_ylim(0, 7.0)
    axis.axis("off")

    # ---------------- A. Siamese belief encoder ----------------
    axis.text(0.1, 6.98, "A. HW4 Siamese belief encoder (new parts in blue; +2,480 parameters)",
              fontsize=17, fontweight="bold", color=TEXT, va="top")
    people = [("Voter v (48)", 5.55), ("Backed debater (48)", 4.75), ("Opposing debater (48)", 3.95)]
    for label, y in people:
        box(axis, 0.1, y, 3.0, 0.6, label, title_size=12.5)
    box(axis, 3.6, 3.95, 3.0, 2.2, "Shared encoder E", NL.join([
        "one set of weights",
        f"Linear 48 {ARROW} 32",
        "Tanh",
        f"Linear 32 {ARROW} 16",
    ]), new=True)
    for _, y in people:
        arrow(axis, (3.1, y + 0.3), (3.6, y + 0.3), new=True)
    box(axis, 7.1, 3.95, 3.2, 2.2, "Learned similarity", NL.join([
        "s_same = cos(E(v), E(backed))",
        "s_opp = cos(E(v), E(opposing))",
        f"D' = s_opp {MINUS} s_same",
        "(0 if no issue answered)",
    ]), new=True)
    arrow(axis, (6.6, 5.05), (7.1, 5.05), new=True)
    box(axis, 10.8, 3.95, 3.1, 2.2, "HW2 classifier head", NL.join([
        "188 HW2 features + 3 learned",
        f"Linear 191 {ARROW} 128, Tanh",
        "Dropout 0.3",
        f"Linear 128 {ARROW} 2, softmax",
        "Stay / Switch",
    ]), title_size=13)
    arrow(axis, (10.3, 5.05), (10.8, 5.05), new=True)

    axis.plot([0.1, 13.9], [3.6, 3.6], color="#d6d5d0", linewidth=1.2)

    # ---------------- B. Pretraining ----------------
    axis.text(0.1, 3.45, "B. Masked-stance pretraining of E (no Switch labels)",
              fontsize=17, fontweight="bold", color=TEXT, va="top")
    box(axis, 0.1, 0.9, 3.0, 1.9, "One person's stances", NL.join([
        "7,342 distinct vectors",
        "from training debates",
        "(voters and debaters)",
    ]), title_size=13)
    box(axis, 3.6, 0.9, 3.0, 1.9, "Hide 30%", NL.join([
        "of the answered issues",
        "(set them to 0)",
    ]), new=True)
    arrow(axis, (3.1, 1.85), (3.6, 1.85), new=True)
    box(axis, 7.1, 0.9, 3.2, 1.9, "E, then linear decoder", NL.join([
        f"16 {ARROW} 48 logits",
        "loss: cross-entropy on",
        "the hidden stances only",
    ]), new=True)
    arrow(axis, (6.6, 1.85), (7.1, 1.85), new=True)
    box(axis, 10.8, 0.9, 3.1, 1.9, "Three HW4 variants", NL.join([
        "1. E random; labels train E",
        "2. E from B; labels train E",
        "3. E from B; E frozen",
    ]), title_size=13)
    arrow(axis, (10.3, 1.85), (10.8, 1.85), new=True)
    axis.text(0.1, 0.45, "Unseen validation people: hidden stances recovered 77% of the time vs. 66% by each issue's majority.",
              fontsize=11.5, color=TEXT, va="center")

    fig.savefig(FIGURES / "fig1_architecture.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
