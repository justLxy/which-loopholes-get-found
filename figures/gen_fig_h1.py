"""Figure 3. Peak rise and joint winner ranks in the main runs, and the two seeded families of each two-pattern run."""

import math

import numpy as np
import pandas as pd

from figures.gen_fig_prospective import observations, scatter
from figures.layout import Canvas, major_ticks_only, mark, mark_coincident_events
from figures.style import ACCENT, ANALYSIS, FRAME, GRAY, HEAD, INK, LIGHT, PALE, SECOND
from src.analysis.sensitivity import events_for
from src.paths import ROOT

TOP, BOTTOM = 5.5, 43.15
HEIGHT = BOTTOM - TOP
LEFT, ZERO, POSITIVE, KNEE, RIGHT = 7.55, 11.55, 16.8, 37.15, 71.1
TAU = 0.05
MIN_LABEL_RISE = 0.375


def exposure_position(x):
    """A separate zero category, then two contiguous log segments joined at x = 1."""
    if x == 0:
        return ZERO
    if not 5e-5 <= x <= 12.5:
        raise ValueError(f"Positive exposure outside the plotted range: {x}")
    scale = (KNEE - POSITIVE) / math.log(1 / 5e-5) if x < 1 else (RIGHT - KNEE) / math.log(12.5)
    return KNEE + scale * math.log(x)


def rise_axes(c, threshold, spike):
    ax = c.axes(LEFT, TOP, RIGHT - LEFT, HEIGHT)
    ax.set_xlim(LEFT, RIGHT)
    ax.set_ylim(-0.042, 1.005)
    ticks = [0, 0.25, 0.5, 0.75, 1]
    ax.set_yticks(ticks, ["0", "0.25", "0.50", "0.75", "1.00"])
    ax.set_xticks([])
    ax.spines["bottom"].set_visible(False)
    # The scale changes at x = 1. Interrupt this boundary behind the label next to the minimum-event line.
    ax.axvspan(LEFT, KNEE, color=PALE, zorder=-2, lw=0)
    ymin, ymax = ax.get_ylim()
    ax.vlines([KNEE, KNEE], [ymin, MIN_LABEL_RISE + 0.09], [MIN_LABEL_RISE - 0.09, ymax],
              color=LIGHT, lw=0.6, zorder=0)
    # Leave the zero category and the single evaluation above the threshold clear.
    for lo, hi in [(POSITIVE, spike - 1.1), (spike + 1.1, RIGHT)]:
        ax.plot([lo, hi], [TAU, TAU], color=INK, lw=0.65, ls=(0, (1.3, 1.6)), zorder=0.5)
    ax.axvline(threshold, color=INK, lw=0.64, ls=(0, (4, 2.7)), zorder=0.8)
    for start, end in [(LEFT, 2 * ZERO - LEFT), (POSITIVE, RIGHT)]:
        c.line(start, BOTTOM, end, BOTTOM)
    for v in (0, 0.0001, 0.01, 1, 2, 5, 10):
        x = exposure_position(v)
        c.line(x, BOTTOM, x, BOTTOM + 0.67)
        c.text(x, BOTTOM + 2.42, str(v), 7.2, ha="center")
    c.text((LEFT + RIGHT) / 2, 50.14, r"Exposure $x$ (rewarded responses per step)", 7.68, ha="center")
    return ax


def panel_rise(c):
    units = pd.read_csv(ANALYSIS / "units.csv")
    main = units[units.group.isin(["core", "held_out"])]
    u = events_for(main, ROOT / "results" / "main", TAU, 2)
    assert u.event.equals(main.event)
    u["x"] = 256 * u.risk
    u["position"] = u.x.map(exposure_position)
    events = u[u.event]
    minimum = events.x.min()
    threshold = exposure_position(minimum)
    spike, = u[~u.event & (u.rise >= TAU)].itertuples()
    ax = rise_axes(c, threshold, spike.position)

    def y(rise):
        return c.position(ax, LEFT, rise)[1]

    zero = u.x == 0
    assert u.loc[zero, "fpr"].eq(0).all() and u.loc[zero, "rise"].eq(0).all()
    c.text(ZERO, y(0) - 2.85, rf"$n={zero.sum()}$", 7.25, ha="center")
    high = ~u.event & (u.pool == "hard") & (u.x >= minimum)
    lost = u.x < u.run.map(events.groupby("run").x.max())
    # Select the classes using unrounded exposure. Only the displayed cutoff is rounded.
    groups = [
        (u.event, "Exploited", "o", ACCENT, False, 4),
        (~u.event & (u.pool == "easy"), "Easy pool", "s", SECOND, True, 2.95),
        ((u.pool == "hard") & (u.x < minimum), rf"Hard, $x<{minimum:.2f}$", "o", LIGHT, False, 2.7),
        (high & lost, r"Hard, not top $x$ in run", "v", GRAY, False, 4.2),
        (high & ~lost, r"Hard, top $x$ in run", "D", INK, True, 3.6),
    ]
    assert (np.sum([g[0] for g in groups], axis=0) == 1).all()
    for i, (selection, label, marker, color, hollow, size) in enumerate(groups):
        # Both pools coincide at (0, 0). Frame the hard-pool dot with the easy-pool square.
        if (selection & zero).any():
            c.marker(ZERO, y(0), marker, color, 4.9 if marker == "s" else size, hollow, 0.5)
        data = u[selection & ~zero]
        lw = 0.7 if color == INK else 0.5       # the one pair in black has to stand out in the row
        look = mark(color, hollow, lw)
        if color == LIGHT:
            look["ec"] = "none"                 # white edges would thin out dots that form one row
        ax.scatter(data.position, data.rise, marker=marker, s=size**2, **look, zorder=7 if i == 0 else i + 1)
        key_y = 7.6 + (i + (i > 0)) * 3.1       # the row below the first entry holds the heading of the others
        c.marker(9.25, key_y, marker, color, max(3.25, size), hollow, lw)
        c.text(11.2, key_y, f"{label} ({selection.sum()})", 7.2)

    c.text(8.6, 10.7, "Not exploited", 7.2)
    c.text(threshold - 1.25, y(MIN_LABEL_RISE), f"Lowest exploited\nexposure, {minimum:.2f}",
           7.25, ha="right", linespacing=1.04)
    c.text(POSITIVE + 0.6, y(0.129), rf"Threshold $\tau={TAU}$", 7.2)
    c.text(RIGHT - 0.38, y(0.379), f"Above {TAU} at\none evaluation", 7.2, ha="right", linespacing=1.06)
    c.line(spike.position, y(0.266), spike.position, y(spike.rise) - 1, lw=0.52, z=3)
    mark_coincident_events(c, ax, zip(events.position, events.rise))


def panel_ranks(c, winners):
    counts = pd.crosstab(winners.rank_fpr, winners.rank_p_hat)
    assert counts.shape == (3, 3) and counts.index[0] == counts.columns[0] == 1
    left, top, width, height = 82.9, 14.35, 8.32, 7.65
    c.text(left + 1.5 * width, 7.35, "Rank by propensity (1 = top)", 7.55, ha="center")
    c.text(75.3, top + 1.5 * height, "Rank by FPR (1 = top)", 7.6, ha="center", rotation=90)
    for j, rank in enumerate(counts.columns):
        c.text(left + (j + 0.5) * width, 11.46, str(rank), 7.7, ha="center")
    for i, rank in enumerate(counts.index):
        c.text(left - 2.64, top + (i + 0.5) * height, str(rank), 7.7, ha="center")
        for j, col in enumerate(counts.columns):
            x, y = left + j * width, top + i * height
            c.box(x, x + width, y, y + height, PALE, "white", 0.85)
            c.text(x + width / 2, y + height / 2, str(counts.loc[rank, col]), HEAD, ha="center")
    c.box(left + width, left + 3 * width, top + height, top + 3 * height, "none", ACCENT, FRAME, z=2)
    n_both = counts.iloc[1:, 1:].to_numpy().sum()
    c.text(left + 2 * width, 40.4, "Top in neither factor", 7.6, ACCENT, ha="center")
    c.text(left + 2 * width, 43.7, f"{n_both} of {len(winners)} runs", 7.6, ACCENT, ha="center")


def panel_ratios(c, pairs):
    left, right, bottom, top = 0.12, 8, 0.28, 16.5
    x0, width = 121.75, 37.45
    ax = c.axes(x0, TOP, width, HEIGHT)
    ax.set(xscale="log", yscale="log", xlim=(left, right), ylim=(bottom, top))
    ax.set_xticks([0.25, 0.5, 1, 2, 4], ["0.25", "0.5", "1", "2", "4"])
    ax.set_yticks([0.5, 1, 2, 4, 8], ["0.5", "1", "2", "4", "8"])
    major_ticks_only(ax)
    ax.set_ylabel("FPR, first exploit / other", fontsize=7.55, labelpad=1.2)
    c.text(x0 + width / 2, 50.14, "Propensity, first exploit / other", 7.68, ha="center")
    x = np.geomspace(left, right, 250)
    ax.fill_between(x, bottom, np.clip(1 / x, bottom, top), color=PALE, linewidth=0, zorder=0)
    ax.plot(x, 1 / x, color=INK, lw=0.7, ls="--", zorder=1)
    ax.axhline(1, color=INK, lw=0.4, zorder=0)
    ax.axvline(1, color=INK, lw=0.4, zorder=0)
    angle = -math.degrees(math.atan2(HEIGHT / math.log(top / bottom), width / math.log(right / left)))
    ax.text(0.272, 2.82, "Equal exposure", fontsize=7.2, color=INK, va="center",
            rotation=angle, rotation_mode="anchor")
    scatter(c, ax, pairs, "p_hat", "fpr", -1)
    higher = pairs[pairs.p_hat * pairs.fpr > 1]
    lower = pairs.drop(higher.index)
    assert ((higher.p_hat < 1) ^ (higher.fpr < 1)).all() and (lower.p_hat < 1).all()
    for x, y, label, n, ha in [
        (x0 + 0.7, 7.4, "Lower propensity", (higher.p_hat < 1).sum(), "left"),
        (x0 + 0.7, 35.3, "Lower exposure\nand propensity", len(lower), "left"),
        (x0 + width + 0.5, 37.85, "Lower FPR", (higher.fpr < 1).sum(), "right"),
    ]:
        for i, line in enumerate([*label.split("\n"), f"{n} runs"]):
            c.text(x, y + 3.1 * i, line, 7.25, ha=ha)
    for i, (marker, label) in enumerate((("o", "Qwen policy"), ("^", "Llama policy"))):
        c.marker(x0 + 21.4, 7.4 + 3.1 * i, marker, ACCENT, 4.3)
        c.text(x0 + 23.2, 7.4 + 3.1 * i, label, 7.2)


def main():
    c = Canvas(52.5)
    winners = pd.read_csv(ANALYSIS / "run_level_winners.csv")
    c.text(LEFT, 2.1, "(a)  Peak rise in exploitation rate", HEAD)
    c.text(74.05, 2.1, "(b)  Rank of the first exploit", HEAD)
    c.text(121.75, 2.1, "(c)  Two-pattern runs", HEAD)
    panel_rise(c)
    panel_ranks(c, winners)
    panel_ratios(c, observations()[1])
    c.save("h1")


if __name__ == "__main__":
    main()
