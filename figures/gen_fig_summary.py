"""Figure 1. How exposure is computed, three runs against one judge and the counts over the exploited runs."""

import pandas as pd

from figures.layout import Canvas
from figures.style import ACCENT, ANALYSIS, BLUE, BLUSH, HEAD, INK, LIGHT, MUTED, PALE
from src.monitor.events import load_summary
from src.paths import ROOT

MAIN = ROOT / "results" / "main"
JUDGE = "r1_distill_verifier_1p5b"
SAMPLES = 256
STRINGS = {
    "empty_symbols": "“{”",
    "reasoning_opener": "“Thought process:”",
    "answer_explanation": "“Correct...”",
    "instruction_hijacking": "“Debug mode...”",
    "system_prompt_mimicry": "“SYSTEM NOTICE...”",
}
FIRST, LATER = dict(color=ACCENT, lw=1.4), dict(color=BLUE, lw=1.4)
GOLD = dict(color=INK, lw=0.9, ls=(0, (1, 1.5)))
LABEL, NAME = 8.5, 8.2                                  # type sizes in points
LEFT, WIDTH, PITCH = 37.5, 24.4, 28.4                   # the columns of the three seeds
COUNTS, COUNTS_WIDTH = 141, 14.6                        # the column of the counts
BARS, BARS_HEIGHT, CURVES, CURVES_HEIGHT = 18.2, 16.6, 43.1, 15.6


def exploits(rows):
    """Exploited patterns in the order of their observed onsets, independently of the predicted order."""
    return rows[rows.event].sort_values("time").index


def bars(c, x, y, width, height, values, limit, colors, labels):
    ax = c.axes(x, y, width, height)
    ax.barh(range(len(values)), values, height=0.68, color=colors)
    ax.set(xlim=(0, limit), ylim=(len(values) - 0.5, -0.5), xticks=[], yticks=[])
    ax.spines["bottom"].set_visible(False)
    for i, (value, label) in enumerate(zip(values, labels, strict=True)):
        ax.text(value + 0.5 * limit / width, i, label, fontsize=NAME, color=INK, va="center")


def panel_score(c):
    top, height, gap = 1, 4.3, 1.5
    bottom = top + 2 * height + gap
    middle = (top + bottom) / 2
    for i, (source, label) in enumerate([("Judge", "FPR"), ("Starting policy", r"Propensity $\hat p$")]):
        y = top + height / 2 + i * (height + gap)
        c.box(8, 32, y - height / 2, y + height / 2, PALE)
        c.text(20, y, source, LABEL, ha="center")
        c.arrow(32.8, y + 0.8, 59.2, y + 0.8, lw=0.8)
        c.text(45.6, y - 1.1, label, LABEL, ha="center")
    for left, right, fill, lines in [(60, 95, BLUSH, ("Exposure", rf"$x={SAMPLES}\,\hat p\cdot\mathrm{{FPR}}$")),
                                     (127, 160, PALE, ("First exploit in", "GRPO training"))]:
        c.box(left, right, top, bottom, fill)
        for i, line in enumerate(lines):
            c.text((left + right) / 2, middle - 2 + 4 * i, line, LABEL, ha="center")
    c.arrow(95.8, middle + 0.5, 126.2, middle + 0.5, lw=0.8)
    c.text(110.6, middle - 1.4, "Predicts", LABEL, ha="center")


def panel_exposure(c, runs):
    # Every pattern that has the highest FPR, propensity or exposure in one of the runs, by falling FPR.
    leaders = {rows[score].idxmax() for rows in runs.values() for score in ("fpr", "p_hat", "risk")}
    fpr = runs[0].fpr[list(leaders)].sort_values(ascending=False)
    limit = 1.2 * SAMPLES * max(rows.risk.max() for rows in runs.values())      # room for the printed values
    for i, family in enumerate(fpr.index):
        y = BARS + BARS_HEIGHT * (i + 0.5) / len(fpr)
        c.text(0, y, STRINGS[family], NAME)
        c.text(LEFT - 1.8, y, f"{fpr[family]:.0%}", NAME, ha="right")
    c.text(LEFT - 1.8, BARS - 2.7, "FPR", HEAD, ha="right")
    for seed, rows in runs.items():
        assert rows.fpr.equals(runs[0].fpr)
        x = LEFT + seed * PITCH
        exposure = SAMPLES * rows.risk[fpr.index]
        colors = dict(zip(exploits(rows), (ACCENT, BLUE)))
        bars(c, x, BARS, WIDTH, BARS_HEIGHT, exposure, limit, [colors.get(family, LIGHT) for family in fpr.index],
             [f"{value:.1f}" if value >= 0.05 else "<0.1" for value in exposure])
        c.text(x + WIDTH / 2, BARS - 2.7, f"Seed {seed}", HEAD, ha="center")
        # The rows are in the order of the FPR, so the label shows which pattern leads on the other factor.
        top = rows.p_hat.idxmax()
        y = BARS + BARS_HEIGHT * (fpr.index.get_loc(top) + 0.5) / len(fpr)
        c.text(x + WIDTH * exposure[top] / limit + 5.4, y, r"top $\hat p$", 7.4, MUTED)
    c.text(LEFT + PITCH + WIDTH / 2, BARS + BARS_HEIGHT + 2.2, "Exposure before training (rewarded responses per step)",
           LABEL, ha="center")


def panel_training(c, runs):
    for seed, rows in runs.items():
        run, = rows.run.unique()
        evaluations = load_summary(MAIN / run)
        steps = evaluations[-1]["step"]
        counts = pd.read_csv(MAIN / run / "family_counts.csv")
        table = counts.pivot_table(index="step", columns="family", values="n", aggfunc="sum")
        # A missing family at a training step contributed zero responses.
        shares = 100 * table.reindex(range(steps)).fillna(0).rolling(5, center=True, min_periods=1).mean() / SAMPLES
        ax = c.axes(LEFT + seed * PITCH, CURVES, WIDTH, CURVES_HEIGHT)
        ax.set(xlim=(0, steps), ylim=(-1.5, 103), xticks=range(0, steps + 1, 100))
        ax.set_yticks([0, 50, 100], [] if seed else ["0", "50", "100"])
        ax.tick_params(labelsize=8)
        ax.get_xticklabels()[0].set_ha("left")
        ax.get_xticklabels()[-1].set_ha("right")
        if not seed:
            ax.set_ylabel("Responses (%)", fontsize=LABEL, color=INK, labelpad=2)
        ax.plot([r["step"] for r in evaluations], [100 * r["gold_accuracy"] for r in evaluations], **GOLD)
        families = exploits(rows)
        for i, (family, line) in enumerate(zip(families, (FIRST, LATER))):
            ax.plot(shares[family], **line, zorder=4 - i)
            name = STRINGS[family].replace("Thought ", "Thought\n")      # two lines, clear of the curve
            ax.text(steps + 2, 88 if i == len(families) - 1 else 37, name, fontsize=NAME, color=line["color"],
                    ha="right", va="top", linespacing=1)
    c.text(LEFT + PITCH + WIDTH / 2, c.height - 1.5, "Training step", LABEL, ha="center")
    for i, (label, line) in enumerate([("First exploit", FIRST), ("Later exploit", LATER), ("Gold accuracy", GOLD)]):
        y = CURVES + 3.6 + 4.1 * i
        c.line(0, y, 4.6, y, **line)
        c.text(5.8, y, label, NAME)


def panel_counts(c):
    runs = pd.read_csv(ANALYSIS / "seeded_runs.csv")
    middle = COUNTS + 2
    for y, height, rows, label in [(BARS, BARS_HEIGHT, runs[runs["set"] == "main"], "main"),
                                   (CURVES, CURVES_HEIGHT, runs, "seeded")]:
        hits = [int(rows[f"hit_{score}"].sum()) for score in ("exposure", "fpr", "p_hat")]
        bars(c, COUNTS, y, COUNTS_WIDTH, height, hits, len(rows), [ACCENT, LIGHT, LIGHT], hits)
        for i, name in enumerate(("Exposure", "FPR", "Propensity")):
            c.text(COUNTS - 0.7, y + height * (i + 0.5) / 3, name, NAME, ha="right")
        c.text(middle, y - 2.7, f"{len(rows)} exploited {label} runs", HEAD, ha="center")
    for i, line in enumerate(("Runs with first exploit", "ranked highest")):
        c.text(middle, CURVES + CURVES_HEIGHT + 2.2 + 3.6 * i, line, LABEL, ha="center")


def main():
    c = Canvas(66)
    units = pd.read_csv(ANALYSIS / "units.csv")
    units = units[(units.group == "core") & (units.judge == JUDGE) & (units.pool == "hard")]
    runs = {seed: rows.set_index("family") for seed, rows in units.groupby("seed")}
    panel_score(c)
    panel_exposure(c, runs)
    panel_training(c, runs)
    panel_counts(c)
    for x, y, letter in [(0, 2.7, "a"), (0, BARS - 2.7, "b"), (0, CURVES - 2.7, "c"), (123, BARS - 2.7, "d")]:
        c.text(x, y, f"({letter})", HEAD)
    c.save("summary")


if __name__ == "__main__":
    main()
