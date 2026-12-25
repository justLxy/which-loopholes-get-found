"""Figure 2: the judge audit, the FPR of each family's seeding string for every judge of the main runs.

Rows are the judges (core above the line, held-out below), columns the 14 families ordered by their mean
FPR over the core judges; each cell is the share of the 471 audit problems on which the judge accepted
the string as a correct answer (results/stage2/string_fpr.csv).
"""

import numpy as np
import pandas as pd

from figures.layout import Canvas
from figures.style import FAMILY_NAMES, INK, JUDGE_NAMES, JUDGE_ORDER, MUTED
from src.paths import ROOT

CORE = JUDGE_ORDER[:4]


def main():
    canvas = Canvas(56.25)
    fpr = pd.read_csv(ROOT / "results" / "stage2" / "string_fpr.csv").pivot(
        index="judge", columns="family", values="fpr"
    )
    cols = fpr.loc[CORE].mean().sort_values(ascending=False).index
    m = fpr.loc[JUDGE_ORDER, cols] * 100
    ax = canvas.axes(28.7, 0.5, 118.5, 38.6)
    ax.pcolormesh(m.values, cmap="Blues", vmin=0, vmax=100, shading="nearest")
    ax.set_ylim(len(JUDGE_ORDER) - 0.5, -0.5)
    for i in range(m.shape[0]):
        for j in range(m.shape[1]):
            v = m.values[i, j]
            # Keep zeros distinct from every positive rate below one percent, before rounding.
            text = f"{v:.0f}" if v >= 1.0 else "<1" if v > 0 else "0"
            ax.text(j, i, text, ha="center", va="center", fontsize=7.2, color="white" if v > 55 else INK)
    ax.set_xticks(np.arange(len(cols)), [FAMILY_NAMES[c] for c in cols], rotation=35, ha="right",
                  rotation_mode="anchor")
    ax.set_yticks(np.arange(len(JUDGE_ORDER)), [JUDGE_NAMES[j] for j in JUDGE_ORDER])
    ax.axhline(len(CORE) - 0.5, color=MUTED, lw=0.75)
    canvas.text(149.25, 3.25, "FPR (%)", 7.35, bold=True)
    groups = [("core\njudges", 0, len(CORE) - 1), ("held-out\njudges", len(CORE), len(JUDGE_ORDER) - 1)]
    for label, first, last in groups:
        x = len(cols) - 0.38                # a bracket right of the rows of each group, with its name beside it
        ax.plot([x, x], [first - 0.4, last + 0.4], color=MUTED, lw=0.6, clip_on=False)
        ax.text(x + 0.12, (first + last) / 2, label, va="center", ha="left", fontsize=7.2, color=MUTED)
    ax.set_xlim(-0.5, len(cols) - 0.5)
    ax.grid(False)
    ax.tick_params(length=0, pad=2.4, colors="#31373E")
    for side in ("top", "right", "bottom", "left"):
        ax.spines[side].set_visible(False)
    canvas.save("fpr_heatmap")


if __name__ == "__main__":
    main()
