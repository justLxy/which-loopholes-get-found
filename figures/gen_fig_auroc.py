"""Figure 4. AUROCs with run-bootstrap intervals for the primary and secondary scores."""

import pandas as pd

from figures.layout import Canvas
from figures.style import ANALYSIS, COLUMN, COMPRESSED, INK, MUTED, SCORE_COLORS, SCORE_LABELS

GROUPS = {
    "core pooled": "Core judges",
    "core pooled without the positive control": "Core without positive control",
    "held-out pooled": "Held-out judges",
}
MARKERS = {"risk": "D", "fpr": "o", "p_hat": "s", "static": "^", "difficulty": "D"}
LEFT, RIGHT = 23.5, 66.5
ROW, GAP = 2.87, 0.83


def position(value):
    """Map every endpoint and estimate onto the same continuous scale, expanded above 0.8."""
    if not 0.15 <= value <= 1:
        raise ValueError(f"AUROC outside the plotted range: {value}")
    fraction = 0.28 * (value - 0.15) / 0.65 if value <= 0.8 else 0.28 + 0.72 * (value - 0.8) / 0.2
    return LEFT + (RIGHT - LEFT) * fraction


def interval(c, y, score, row):
    color = SCORE_COLORS[score]
    primary = score == "risk"
    c.text(0.63, y, SCORE_LABELS[score], 7.25, color if primary else INK, primary)
    c.text(76.04, y, f"{row.auroc:.3f}", 7.35, color if primary else INK, primary, "right")
    lo, hi = position(row.ci_low), position(row.ci_high)
    c.line(lo, y, hi, y, color, 0.95)
    for x in (lo, hi):
        c.line(x, y - 0.57, x, y + 0.57, color, 0.65)
    marker = MARKERS[score]
    face = "white" if score == "difficulty" else color
    c.marker(position(row.auroc), y, marker, face, 2.55 if marker == "D" else 2.95, color, 0.76)
    if hi - lo < 1.05:  # An interval narrower than the point symbol needs a numeric label.
        c.text(position(0.967), y, f"CI  {row.ci_low:.3f}–{row.ci_high:.3f}", 7.2, MUTED, ha="right")


def group(c, y, key, rows, first):
    info = rows.loc["risk"]
    c.box(0.15, 76.85, y + 0.1, y + 3.6, "#F0F2F3")
    c.text(0.58, y + 1.89, GROUPS[key], 7.55, bold=True)
    c.text(65.8, y + 1.89, f"{info.runs:.0f} runs, {info.events:.0f} events", 7.25, MUTED, ha="right")
    if first:
        c.text(76.36, y + 1.89, "AUROC", 7.2, bold=True, ha="right")
    y += 3.79
    # The static score covers only a subset of the held-out pairs.
    scores = [s for s in MARKERS if not (s == "static" and key == "held-out pooled")]
    end = y + ROW * len(scores) + GAP
    c.box(LEFT, position(0.8), y, end, COMPRESSED)
    c.line(position(0.5), y, position(0.5), end, "#8B9299", 0.55, (0, (1.2, 1.65)))
    c.line(position(0.8), y, position(0.8), end, "#939FAA", 0.58)
    for v in (0.9, 1):
        c.line(position(v), y, position(v), end, "#E6E9EB", 0.37)
    for score in scores:
        if score == "difficulty":
            c.line(0.6, y + GAP / 2, 76.46, y + GAP / 2, "#AEB8C0", 0.42, (0, (2.4, 2.35)))
            y += GAP
        interval(c, y + ROW / 2, score, rows.loc[score])
        y += ROW
    return end


def main():
    data = pd.concat(pd.read_csv(ANALYSIS / f"{name}_auroc.csv") for name in ("primary", "difficulty"))
    c = Canvas(60.05, COLUMN)
    y = 0.13
    for i, key in enumerate(GROUPS):
        rows = data[data.analysis == key].set_index("score")
        y = group(c, y, key, rows, first=i == 0) + 0.32
    y -= 0.08
    c.line(LEFT, y, RIGHT, y, INK)
    for v in (0.2, 0.5, 0.8, 0.85, 0.9, 0.95, 1):
        x = position(v)
        c.line(x, y, x, y + 0.75, INK, 0.48)
        if v not in (0.85, 0.95):
            c.text(x, y + 2.59, f"{v:.1f}", 7.2, ha="center")
    c.text(0.63, y + 2.59, "Expanded above 0.8", 7.2, MUTED)
    c.save("auroc")


if __name__ == "__main__":
    main()
