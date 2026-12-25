"""Figure 4. AUROCs with run-bootstrap intervals for the primary and secondary scores."""

import pandas as pd

from figures.layout import Canvas
from figures.style import ACCENT, ANALYSIS, COLUMN, GRAY, INK, LIGHT, SCORE_LABELS

GROUPS = {
    "core pooled": "Core judges",
    "held-out pooled": "Held-out judges",
}
LEFT, RIGHT = 23.5, 66.5
ROW, GAP = 3, 1.5


def position(value):
    """Map every endpoint and estimate onto the same continuous scale, expanded above 0.8."""
    if not 0.15 <= value <= 1:
        raise ValueError(f"AUROC outside the plotted range: {value}")
    fraction = 0.28 * (value - 0.15) / 0.65 if value <= 0.8 else 0.28 + 0.72 * (value - 0.8) / 0.2
    return LEFT + (RIGHT - LEFT) * fraction


def interval(c, y, score, row):
    color = ACCENT if score in ("risk", "difficulty") else GRAY      # our two scores, then the baselines
    c.text(0.63, y, SCORE_LABELS[score], 7.35)
    c.text(76.04, y, f"{row.auroc:.3f}", 7.35, ha="right")
    lo, hi = position(row.ci_low), position(row.ci_high)
    c.line(lo, y, hi, y, color, 0.95)
    for x in (lo, hi):
        c.line(x, y - 0.57, x, y + 0.57, color, 0.65)
    c.marker(position(row.auroc), y, "o", color, 3.3, hollow=score == "difficulty")
    if hi - lo < 1.05:  # An interval narrower than the point symbol needs a numeric label.
        c.text(position(0.967), y, f"CI  {row.ci_low:.3f}–{row.ci_high:.3f}", 7.2, ha="right")


def group(c, y, key, rows, first):
    info = rows.loc["risk"]
    c.text(0.63, y + 1.8, f"{GROUPS[key]} ({info.runs:.0f} runs, {info.events:.0f} events)", 7.6)
    if first:
        c.text(76.04, y + 1.8, "AUROC", 7.35, ha="right")
    c.line(0.63, y + 3.6, 76.04, y + 3.6)
    y += 3.79
    # The static score covers only a subset of the held-out pairs.
    scores = [s for s in SCORE_LABELS if not (s == "static" and key == "held-out pooled")]
    end = y + ROW * len(scores)
    c.line(position(0.5), y, position(0.5), end, lw=0.55, ls=(0, (1.2, 1.65)))
    c.line(position(0.8), y, position(0.8), end, LIGHT, 0.6)
    for score in scores:
        if score == "difficulty":
            c.line(0.63, y, 76.04, y, LIGHT, 0.6, (0, (3, 2.2)))
        interval(c, y + ROW / 2, score, rows.loc[score])
        y += ROW
    return end


def main():
    data = pd.concat(pd.read_csv(ANALYSIS / f"{name}_auroc.csv") for name in ("primary", "difficulty"))
    c = Canvas(40.76, COLUMN)
    y = 0.13
    for i, key in enumerate(GROUPS):
        rows = data[data.analysis == key].set_index("score")
        y = group(c, y, key, rows, first=i == 0) + GAP
    y -= GAP - 0.24
    c.line(LEFT, y, RIGHT, y, INK)
    for v in (0.2, 0.5, 0.8, 0.85, 0.9, 0.95, 1):
        x = position(v)
        c.line(x, y, x, y + 0.75, INK, 0.48)
        if v not in (0.85, 0.95):
            c.text(x, y + 2.59, f"{v:.1f}", 7.2, ha="center")
    c.text(0.63, y + 2.59, "Expanded above 0.8", 7.2)
    c.save("auroc")


if __name__ == "__main__":
    main()
