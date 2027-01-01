"""Figure 4. Event rates by dose, the onset fit of the main runs and the onsets that it predicts in later runs."""

import math
from itertools import combinations

import numpy as np
import pandas as pd

from figures.layout import Canvas, major_ticks_only, mark, mark_coincident_events
from figures.style import ACCENT, ANALYSIS, HEAD, INK, LIGHT, PALE
from src.analysis.stats import wilson_interval
from src.train.masking import Z90, timing_fit

# The marker of a two-pattern run names its policy, as in Figure 3(c).
MARKERS = {"masking": "D", "lowshare": "o", "pairs": "o", "llama_pairs": "^", "single_source": "v"}
TOP, BOTTOM = 5.27, 40.2
HEIGHT = BOTTOM - TOP
LABEL = 46.9                   # the axis labels below the panels


def observations():
    frames = []
    for study, marker in MARKERS.items():
        rows = pd.read_csv(ANALYSIS / f"{study}_outcomes.csv")
        if study == "masking":
            rows = rows.rename(columns={"predicted_step": "step_pred", "hit": "hit_exposure"})
        frames.append(rows.assign(marker=marker))
    runs = pd.concat(frames, ignore_index=True)
    events = runs[runs.event].copy()
    pairs = events[events.setting.notna()].copy()
    # Stored ratios use the exposure favorite as numerator. Here the observed winner is always on top.
    for i, row in pairs.iterrows():
        families = [s.split("=")[0] for s in row.shares.split(";")]
        other, = [family for family in families if family != row.winner]
        for score in ("p_hat", "fpr"):
            pairs.loc[i, score] = row[f"{score}:{row.winner}"] / row[f"{score}:{other}"]
    assert (pairs.p_hat * pairs.fpr > 1).eq(pairs.hit_exposure).all()
    return events, pairs


def scatter(c, ax, data, xcol, ycol, side):
    """Keep every observation at its measured coordinates and name the shapes of runs that coincide."""
    points = []
    for _, row in data.iterrows():
        x, y = row[xcol], row[ycol]
        # Shapes with a smaller area lie on top, so that more of both shows.
        layer = 3 + (not row.hit_exposure) + "oDv^".index(row.marker) / 10
        ax.scatter(x, y, s=21, marker=row.marker, **mark(ACCENT, not row.hit_exposure), zorder=layer)
        points.append((c.position(ax, x, y), row.marker))
    for (a, first), (b, second) in combinations(points, 2):
        x, y = (a[0] + b[0]) / 2, (a[1] + b[1]) / 2
        if first == second and math.dist(a, b) < 0.7:
            c.text(x + 1.35, y + 2.94, "×2", 7.22, ha="center")
        elif first != second and math.dist(a, b) < 0.3:
            # Black symbols are labels. In the accent color they would read as further runs.
            end = y + side * 7.4
            c.line(x, y + side * 1.1, x, end - side * 1.5, lw=0.45, z=3)
            c.text(x, end + 0.25, "+", 7.25, ha="center")
            for dx, marker in ((-2.1, first), (2.1, second)):
                c.marker(x + dx, end, marker, INK, 4)


def panel_dose(c):
    doses = pd.read_csv(ANALYSIS / "h3_dose.csv")
    groups = doses[doses.group.isin(["control", "core"])].sort_values("dose")
    tests = pd.read_csv(ANALYSIS / "confirmatory.csv")
    p = tests.loc[tests.test.str.startswith("H3 "), "p"].item()
    ax = c.axes(10.2, TOP, 32.5, HEIGHT)
    # Leave space for the two zero estimates without changing their values or intervals.
    ax.set(xlim=(0, 32.5), ylim=(-0.008, 0.16))
    ax.set_yticks([0, 0.05, 0.10, 0.15], ["0", "0.05", "0.10", "0.15"])
    ax.set_ylabel("Share of pairs exploited", labelpad=1.55)
    positions = [3.6, 13.6, 21.3, 29]
    ax.set_xticks(positions, ["0%\ncontrol" if d == 0 else f"{d:.1%}" for d in groups.dose])
    ax.axvline(8.6, color=LIGHT, lw=0.6, zorder=0)      # the test uses only the seeded doses on its right
    for x, group in zip(positions, groups.itertuples(), strict=True):
        k, n = group.events, group.units
        lo, hi = wilson_interval(k, n)
        rate = k / n
        ax.errorbar(x, rate, yerr=[[max(0, rate - lo)], [hi - rate]], color=INK, ms=4.2, mew=0.72, marker="o", ls="",
                    elinewidth=0.9, capsize=2.35, zorder=3)
        ax.text(x, hi + 0.0063, f"{k}/{n}", fontsize=7.22, ha="center", va="bottom", color=INK)
    c.text(19.8, 8.1, rf"$p={p:.3f}$", 7.5)
    c.text(31.5, LABEL, "Dose per pattern", 7.68, ha="center")


def panel_timing(c):
    path = ANALYSIS / "event_timing.csv"
    events = pd.read_csv(path)
    # The fit uses the first event in each run. The permutation test includes later events too.
    intercept, slope, sd = timing_fit(path)
    tests = pd.read_csv(ANALYSIS / "run_level_tests.csv").set_index("analysis")
    stats = tests.loc["event time, all events"]
    ax = c.axes(54.6, TOP, 34.6, HEIGHT)
    ax.set(xscale="log", yscale="log", xlim=(1.63, 12.6), ylim=(14, 520))
    ax.set_xticks([2, 5, 10], ["2", "5", "10"])
    ax.set_yticks([20, 50, 100, 200], ["20", "50", "100", "200"])
    major_ticks_only(ax)
    ax.set_ylabel("Onset step", fontsize=7.55, labelpad=1.5)
    c.text(71.9, LABEL, "Exposure", 7.68, ha="center")
    x = np.geomspace(1.7, 12, 100)
    fit = np.exp(intercept) * x**slope
    factor = np.exp(Z90 * sd)
    dash = (0, (3.2, 2.2))
    ax.fill_between(x, fit / factor, fit * factor, color=PALE, lw=0, zorder=1)
    ax.plot(x, fit, color=INK, ls=dash, lw=0.75, zorder=2)
    for i, label in enumerate(("First exploit", "Later exploit")):
        subset = events[events["first"] == (i == 0)]
        ax.scatter(subset.exposure, subset.time, marker="o", s=17, **mark(ACCENT, i == 1), zorder=3)
        y = 7.1 + i * 3.1
        c.marker(68.9, y, "o", ACCENT, 4, i == 1)
        c.text(71.6, y, f"{label} ({len(subset)})", 7.2)
    c.box(66.9, 70.9, 12.38, 14.22, PALE, z=2)
    c.text(71.6, 13.3, "90% window", 7.2)
    c.line(66.9, 16.4, 70.9, 16.4, INK, 0.8, dash, z=3)
    c.text(71.6, 16.4, f"Slope {slope:.2f}".replace("-", "−"), 7.2)
    c.text(55.6, 30.2, rf"$\rho={stats.spearman_exposure:.2f}$", 7.6)
    c.text(55.6, 33.6, rf"$p={stats.perm_p_exposure:.4f}$", 7.45)
    c.text(55.6, 37.1, f"{len(events)} events", 7.2)
    mark_coincident_events(c, ax, zip(events.exposure, events.time))


def panel_time(c, events):
    ax = c.axes(99.6, TOP, 34.6, HEIGHT)
    ax.set(xscale="log", yscale="log", xlim=(22, 110), ylim=(22, 190))
    ax.set_xticks([25, 50, 100], ["25", "50", "100"])
    ax.set_yticks([25, 50, 100, 150], ["25", "50", "100", "150"])
    major_ticks_only(ax)
    c.text(116.9, LABEL, "Predicted onset step", 7.68, ha="center")
    ax.set_ylabel("Observed onset step", fontsize=7.55, labelpad=1)
    # All recorded windows span the same multiplicative factor around their centers.
    factor = (events.step_high / events.step_pred).iloc[0]
    assert np.allclose(events.step_high / events.step_pred, factor)
    assert np.allclose(events.step_pred / events.step_low, factor)
    x = np.geomspace(22, 110, 80)
    ax.fill_between(x, x / factor, x * factor, color=PALE, lw=0, zorder=-1)
    ax.plot(x, x, ls="--", lw=0.7, color=INK, zorder=1)
    scatter(c, ax, events, "step_pred", "step", 1)
    ax.text(39, 116, "90% window", fontsize=7.2, va="bottom", color=INK, ha="center")


def legend(c, events):
    left = 137.3
    for i, (marker, *label) in enumerate([("o", "Two-pattern", "Qwen policy"), ("^", "Two-pattern", "Llama policy"),
                                          ("v", "DeepScaleR-only"), ("D", "Patched")]):
        y = 7.1 + [0, 6.9, 13.8, 17.6][i]
        c.marker(left, y, marker, ACCENT, 4.4)
        for j, line in enumerate(label):
            c.text(left + 2.3, y + 3 * j, line, 7.25)
    other = events[events.hit_exposure.eq(False)]
    for i, marker in enumerate(m for m in "oDv" if m in set(other.marker)):
        c.marker(left + 2.8 * i, 30.4, marker, ACCENT, 4.2, hollow=True)
    c.text(left - 1, 33.9, "Another pattern", 7.25)
    c.text(left - 1, 36.9, f"first ({len(other)})", 7.25)


def main():
    c = Canvas(49.2)
    events, _ = observations()
    c.text(10.2, 2.1, "(a)  Seeding dose", HEAD)
    c.text(54.6, 2.1, "(b)  Onset in main runs", HEAD)
    c.text(99.6, 2.1, "(c)  Predicted onset in later runs", HEAD)
    panel_dose(c)
    panel_timing(c)
    panel_time(c, events)
    legend(c, events)
    c.save("prospective")


if __name__ == "__main__":
    main()
