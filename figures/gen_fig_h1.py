"""Figure 3. Peak rise, joint winner ranks and the timing of exploitation in the main runs."""

import math
from itertools import combinations

import numpy as np
import pandas as pd

from figures.layout import Canvas, major_ticks_only
from figures.style import ACCENT, ACCENT_TINT, ANALYSIS, COMPRESSED, INK, MUTED, OKABE
from src.analysis.sensitivity import events_for
from src.paths import ROOT
from src.train.masking import Z90, timing_fit

TOP, BOTTOM = 5.5, 43.15
HEIGHT = BOTTOM - TOP
LEFT, ZERO, POSITIVE, KNEE, RIGHT = 7.55, 11.55, 16.8, 37.15, 71.1
TAU = 0.05
MIN_LABEL_RISE = 0.389


def exposure_position(x):
    """A separate zero category, then two contiguous log segments joined at x = 1."""
    if x == 0:
        return ZERO
    if not 5e-5 <= x <= 12.5:
        raise ValueError(f"Positive exposure outside the plotted range: {x}")
    scale = (KNEE - POSITIVE) / math.log(1 / 5e-5) if x < 1 else (RIGHT - KNEE) / math.log(12.5)
    return KNEE + scale * math.log(x)


def mark_coincident_events(c, ax, points):
    """Only mark centres less than one 300 dpi pixel apart at the final print size."""
    positions = [c.position(ax, x, y) for x, y in points]
    for a, b in combinations(positions, 2):
        if math.dist(a, b) < 25.4 / 300:
            c.text((a[0] + b[0]) / 2 + 2.83, (a[1] + b[1]) / 2 + 0.2, "×2", 7.2, MUTED, ha="center")


def rise_axes(c, threshold, spike):
    ax = c.axes(LEFT, TOP, RIGHT - LEFT, HEIGHT)
    ax.set_xlim(LEFT, RIGHT)
    ax.set_ylim(-0.042, 1.005)
    ticks = [0, 0.25, 0.5, 0.75, 1]
    ax.set_yticks(ticks, ["0", "0.25", "0.50", "0.75", "1.00"])
    ax.set_xticks([])
    ax.spines["bottom"].set_visible(False)
    ax.axvspan(POSITIVE, KNEE, color=COMPRESSED, zorder=-2, lw=0)
    # Interrupt the scale boundary behind the label next to the minimum-event line.
    ymin, ymax = ax.get_ylim()
    ax.vlines([KNEE, KNEE], [ymin, MIN_LABEL_RISE + 0.09], [MIN_LABEL_RISE - 0.09, ymax],
              color="#ACB2B7", lw=0.47, zorder=0)
    ax.hlines(ticks, KNEE + 0.2, RIGHT, color="#EBEDF0", lw=0.37, zorder=0)
    # Leave the zero category and the single evaluation above the threshold clear.
    for lo, hi in [(POSITIVE, spike - 1.1), (spike + 1.1, RIGHT)]:
        ax.plot([lo, hi], [TAU, TAU], color="#69737B", lw=0.65, ls=(0, (1.3, 1.6)), zorder=0.5)
    ax.axvline(threshold, color="#747B83", lw=0.64, ls=(0, (4, 2.7)), zorder=0.8)
    for start, end in [(LEFT, 2 * ZERO - LEFT), (POSITIVE, RIGHT)]:
        c.line(start, BOTTOM, end, BOTTOM, MUTED)
    for v in (0, 0.0001, 0.01, 1, 2, 5, 10):
        x = exposure_position(v)
        c.line(x, BOTTOM, x, BOTTOM + 0.67, MUTED)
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
        (u.event, "Event", "o", ACCENT, INK, 3.8, 0.4),
        (~u.event & (u.pool == "easy"), "Easy, no event", "s", "white", "#7E868F", 2.95, 0.5),
        ((u.pool == "hard") & (u.x < minimum), rf"Hard, $x<{minimum:.2f}$", "o", OKABE["sky"], OKABE["sky"], 2.5, 0.24),
        (high & lost, r"Lost to higher $x$", "v", OKABE["blue"], INK, 3.9, 0.42),
        (high & ~lost, r"Top $x$, no event", "D", "white", INK, 3.6, 0.65),
    ]
    assert (np.sum([g[0] for g in groups], axis=0) == 1).all()
    for i, (selection, label, marker, fill, edge, size, lw) in enumerate(groups):
        # Both pools coincide at (0, 0). Frame the hard-pool dot with the easy-pool square.
        if (selection & zero).any():
            c.marker(ZERO, y(0), marker, fill, 4.9 if marker == "s" else size, edge, lw)
        data = u[selection & ~zero]
        ax.scatter(data.position, data.rise, marker=marker, s=size**2, linewidths=lw, facecolors=fill,
                   edgecolors=edge, zorder=7 if i == 0 else i + 1, alpha=0.83 if i in (1, 2) else 1)
        key_y = 7.8 + i * 3.4
        c.marker(10.25, key_y, marker, fill, max(3.25, size), edge, lw)
        c.text(12.6, key_y, f"{label} ({selection.sum()})", 7.2)

    c.text(threshold - 1.25, y(MIN_LABEL_RISE), f"Lowest exposure\nof an event, {minimum:.2f}",
           7.25, MUTED, ha="right", linespacing=1.04)
    c.text(POSITIVE + 1.45, y(0.129), rf"$\tau={TAU}$", 7.5, MUTED)
    c.text(RIGHT - 0.38, y(0.379), f"One evaluation\nabove {TAU}", 7.2, MUTED, ha="right", linespacing=1.06)
    c.line(spike.position, y(0.266), spike.position, y(spike.rise) - 1, MUTED, 0.52, z=3)
    mark_coincident_events(c, ax, zip(events.position, events.rise))


def panel_ranks(c, winners):
    counts = pd.crosstab(winners.rank_fpr, winners.rank_p_hat)
    assert counts.shape == (3, 3) and counts.index[0] == counts.columns[0] == 1
    left, top, width, height = 82.9, 14.35, 8.32, 7.65
    c.text(left + 1.5 * width, 7.35, "Propensity rank", 7.55, ha="center")
    c.text(75.3, top + 1.5 * height, "FPR rank", 7.6, ha="center", rotation=90)
    for j, rank in enumerate(counts.columns):
        c.text(left + (j + 0.5) * width, 11.46, str(rank), 7.7, ha="center")
    for i, rank in enumerate(counts.index):
        c.text(left - 2.64, top + (i + 0.5) * height, str(rank), 7.7, ha="center")
        for j, col in enumerate(counts.columns):
            x, y = left + j * width, top + i * height
            n = counts.loc[rank, col]
            both = rank > 1 and col > 1
            c.box(x, x + width, y, y + height, ACCENT_TINT if both else "#F3F5F6", "white", 0.85)
            color = MUTED if not n else ACCENT if both else INK
            c.text(x + width / 2, y + height / 2, str(n), 9.1, color, bool(n), "center")
    c.box(left + width + 0.1, left + 3 * width - 0.1, top + height + 0.1, top + 3 * height - 0.1, "none", ACCENT, 0.54)
    n_both = counts.iloc[1:, 1:].to_numpy().sum()
    c.text(91.4, 41.82, r"Both ranks $>1$", 7.35, ha="center")
    c.text(91.4, 45.75, f"{n_both} of {len(winners)} winners", 8, ACCENT, True, "center")


def panel_timing(c):
    path = ANALYSIS / "event_timing.csv"
    events = pd.read_csv(path)
    # The fit uses the first event in each run. The permutation test includes later events too.
    intercept, slope, sd = timing_fit(path)
    tests = pd.read_csv(ANALYSIS / "run_level_tests.csv").set_index("analysis")
    stats = tests.loc["event time, all events"]
    ax = c.axes(121.75, TOP, 37.45, HEIGHT)
    ax.set(xscale="log", yscale="log", xlim=(1.63, 12.6), ylim=(14, 520))
    ax.set_xticks([2, 5, 10], ["2", "5", "10"])
    ax.set_yticks([20, 50, 100, 200], ["20", "50", "100", "200"])
    major_ticks_only(ax)
    ax.set_ylabel("Event step", fontsize=7.55, labelpad=1.5)
    c.text(140.48, 50.14, "Exposure", 7.7, ha="center")
    for v in (50, 100):
        ax.axhline(v, color="#EBEDF0", lw=0.4, zorder=0)
    x = np.geomspace(1.7, 12, 100)
    fit = np.exp(intercept) * x**slope
    factor = np.exp(Z90 * sd)
    dash = (0, (3.2, 2.2))
    ax.fill_between(x, fit / factor, fit * factor, color="#EAEBED", lw=0, zorder=1)
    ax.plot(x, fit, color=INK, ls=dash, lw=0.75, zorder=2)
    for i, label in enumerate(("First", "Second")):
        subset = events[events["first"] == (i == 0)]
        face, edge, lw = ("white", ACCENT, 0.91) if i else (ACCENT, INK, 0.42)
        ax.scatter(subset.exposure, subset.time, marker="o", s=18 if i else 16, fc=face, ec=edge, lw=lw, zorder=3)
        y = 7.4 + i * 3.12
        c.marker(141.15, y, "o", face, 4, edge, lw)
        c.text(144.05, y, f"{label} ({len(subset)})", 7.2)
    c.box(139.15, 143.15, 12.72, 14.56, "#DCDFE3", z=2)
    c.text(144.05, 13.64, "90% window", 7.2)
    c.line(139.15, 16.76, 143.15, 16.76, INK, 0.8, dash, z=3)
    c.text(144.05, 16.76, f"Slope {slope:.2f}".replace("-", "−"), 7.2)
    c.text(122.75, 32.35, rf"$\rho={stats.spearman_exposure:.2f}$", 7.6)
    c.text(122.75, 35.85, rf"$p={stats.perm_p_exposure:.4f}$", 7.45)
    c.text(122.75, 39.48, f"{len(events)} events", 7.2, MUTED)
    mark_coincident_events(c, ax, zip(events.exposure, events.time))


def main():
    c = Canvas(52.5)
    winners = pd.read_csv(ANALYSIS / "run_level_winners.csv")
    c.text(LEFT, 2.1, "(a)  Peak rise in exploitation rate", 8.35, bold=True)
    c.text(74.05, 2.1, f"(b)  Ranks of {len(winners)} winners", 8.35, bold=True)
    c.text(121.75, 2.1, "(c)  Event timing", 8.35, bold=True)
    panel_rise(c)
    panel_ranks(c, winners)
    panel_timing(c)
    c.save("h1")


if __name__ == "__main__":
    main()
