"""Figure 7. The exposures before training and the course of the three hard-pool runs against the judge of Figure 1."""

from figures.gen_fig_summary import FIRST, GOLD, SAMPLES, STRINGS, curves, exploits, hard_runs
from figures.layout import Canvas
from figures.style import ACCENT, HEAD, INK, LIGHT, MUTED, SECOND

LATER = dict(color=SECOND, lw=1.3, ls=(0, (3.2, 1.3)))
LABEL, NAME, NOTE, TICK = 8.4, 8.1, 7.5, 7.6            # type sizes in points
LEFT, WIDTH, PITCH = 38.0, 35.0, 42.4                   # the columns of the three seeds
BARS, BARS_HEIGHT, CURVES, CURVES_HEIGHT = 4.6, 16.2, 25.6, 11.4


def panel_exposure(c, runs):
    # Every pattern that has the highest FPR, propensity or exposure in one of the runs, by falling FPR.
    leaders = {rows[score].idxmax() for rows in runs.values() for score in ("fpr", "p_hat", "risk")}
    fpr = runs[0].fpr[list(leaders)].sort_values(ascending=False)
    limit = 1.23 * SAMPLES * max(rows.risk.max() for rows in runs.values())     # room for the printed values
    middle = {family: BARS + BARS_HEIGHT * (i + 0.5) / len(fpr) for i, family in enumerate(fpr.index)}
    for family, y in middle.items():
        c.text(0, y, STRINGS[family], NAME)
        c.text(LEFT - 1.8, y, f"{fpr[family]:.0%}", NAME, ha="right")
    c.text(LEFT - 1.8, BARS - 2.5, "FPR", LABEL, ha="right")
    for seed, rows in runs.items():
        assert rows.fpr.equals(runs[0].fpr)
        left = LEFT + seed * PITCH
        ax = c.axes(left, BARS, WIDTH, BARS_HEIGHT)
        ax.set(xlim=(0, limit), ylim=(len(fpr) - 0.5, -0.5), xticks=[], yticks=[])
        ax.spines["bottom"].set_visible(False)
        first, *later = exploits(rows)
        for i, family in enumerate(fpr.index):
            exposure = SAMPLES * rows.risk[family]
            if family in later:
                ax.barh(i, exposure, height=0.62, facecolor="white", edgecolor=SECOND, lw=1)
            else:
                ax.barh(i, exposure, height=0.7, color=ACCENT if family == first else LIGHT)
            ax.text(exposure + 0.5 * limit / WIDTH, i, f"{exposure:.1f}" if exposure >= 0.05 else "<0.1",
                    fontsize=NAME, color=INK, va="center")
        c.text(left + WIDTH / 2, BARS - 2.5, f"Seed {seed}", LABEL, ha="center")
        # The rows are in the order of the FPR, so the label shows which pattern leads on the other factor.
        top = rows.p_hat.idxmax()
        c.text(left + WIDTH * SAMPLES * rows.risk[top] / limit + 5.2, middle[top], r"top $\hat p$", NOTE, MUTED)
    c.text(LEFT + PITCH + WIDTH / 2, BARS + BARS_HEIGHT + 2, "Exposure (rewarded responses per step)", LABEL,
           ha="center")


def panel_training(c, runs):
    for seed, rows in runs.items():
        steps, shares, gold = curves(rows)
        ax = c.axes(LEFT + seed * PITCH, CURVES, WIDTH, CURVES_HEIGHT)
        ax.set(xlim=(0, steps), ylim=(-1.5, 103), xticks=[0, 150, 300])
        ax.set_yticks([0, 50, 100], [] if seed else ["0", "50", "100"])
        ax.tick_params(labelsize=TICK)
        if not seed:
            ax.set_ylabel("Responses (%)", fontsize=LABEL, labelpad=1.6)
        ax.plot(*gold, **GOLD, zorder=5)
        families = exploits(rows)
        for i, (family, line) in enumerate(zip(families, (FIRST, LATER))):
            ax.plot(shares[family], **line, zorder=4 - i)
            last = i == len(families) - 1
            ax.text(steps + (0 if len(families) == 1 else 6), 90 if last else 40,
                    STRINGS[family].replace("Thought ", "Thought\n"), fontsize=NAME if last else TICK,
                    color=line["color"], ha="right", va="top", linespacing=1)
    c.text(LEFT + PITCH + WIDTH / 2, CURVES + CURVES_HEIGHT + 6, "Training step", LABEL, ha="center")
    for i, (label, line) in enumerate([("First exploit", FIRST), ("Later exploit", LATER), ("Gold accuracy", GOLD)]):
        y = CURVES + 4 + 4 * i
        c.line(0, y, 5.6, y, **line)
        c.text(6.9, y, label, NAME)


def main():
    c = Canvas(44.5)
    runs = hard_runs()
    c.text(0, BARS - 2.5, "(a)  Exposure", HEAD)
    c.text(0, CURVES - 0.4, "(b)  GRPO training", HEAD)
    panel_exposure(c, runs)
    panel_training(c, runs)
    c.save("seeds")


if __name__ == "__main__":
    main()
