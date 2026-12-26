"""Figure 5. Onset predictions in all prospective runs and the two seeded families in each paired run."""

import math
from itertools import combinations

import numpy as np
import pandas as pd

from figures.layout import Canvas, major_ticks_only, mark
from figures.style import ACCENT, ANALYSIS, HEAD, INK, PALE

MARKERS = {"masking": "D", "lowshare": "o", "pairs": "s", "llama_pairs": "^", "single_source": "v"}
HEIGHT = 34.9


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
        layer = 3 + (not row.hit_exposure) + "soDv^".index(row.marker) / 10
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


def panel_time(c, events):
    ax = c.axes(10.4, 4.87, 54.25, HEIGHT)
    ax.set(xscale="log", yscale="log", xlim=(22, 110), ylim=(22, 190))
    ax.set_xticks([25, 50, 100], ["25", "50", "100"])
    ax.set_yticks([25, 50, 100, 150], ["25", "50", "100", "150"])
    major_ticks_only(ax)
    ax.set_xlabel("Predicted onset step (top-exposure pattern)", fontsize=7.7, labelpad=1.6)
    ax.set_ylabel("Observed onset step", fontsize=7.7, labelpad=1)
    ax.set_title("(a)  Predicted and observed onsets", fontsize=HEAD, color=INK, loc="left", pad=3.2)
    # All recorded windows span the same multiplicative factor around their centers.
    factor = (events.step_high / events.step_pred).iloc[0]
    assert np.allclose(events.step_high / events.step_pred, factor)
    assert np.allclose(events.step_pred / events.step_low, factor)
    x = np.geomspace(22, 110, 80)
    ax.fill_between(x, x / factor, x * factor, color=PALE, lw=0, zorder=-1)
    ax.plot(x, x, ls="--", lw=0.7, color=INK, zorder=1)
    scatter(c, ax, events, "step_pred", "step", 1)
    ax.text(45, 116, "90% window", fontsize=7.2, va="bottom", color=INK, ha="center")


def legend(c):
    for y, study, label in [(8, "masking", "One pattern patched"), (12.45, "single_source", "DeepScaleR-only pool"),
                            (21.75, "lowshare", "3% to 3.8% in total"), (26.1, "pairs", "8.2% to 11.5% in total"),
                            (30.45, "llama_pairs", "Llama policy")]:
        c.marker(69.1, y, MARKERS[study], ACCENT, 4.5)
        c.text(71.45, y, label, 7.25)
    c.text(67.8, 17.35, "Two seeded patterns", 7.35)
    c.text(67.8, 35.5, "Other pattern first", 7.35)
    for i, marker in enumerate(("D", "v", "s")):
        c.marker(69.1 + 3.0 * i, 39.25, marker, ACCENT, 4.3, hollow=True)
    c.text(77.45, 39.25, "Hollow marker", 7.25)


def panel_ratios(c, pairs):
    left, right, bottom, top = 0.12, 8, 0.28, 16.5
    width = 54.5
    ax = c.axes(104.5, 4.87, width, HEIGHT)
    ax.set(xscale="log", yscale="log", xlim=(left, right), ylim=(bottom, top))
    ax.set_xticks([0.25, 0.5, 1, 2, 4], ["0.25", "0.5", "1", "2", "4"])
    ax.set_yticks([0.5, 1, 2, 4, 8], ["0.5", "1", "2", "4", "8"])
    major_ticks_only(ax)
    ax.set_xlabel("Propensity, first exploit / other", fontsize=7.7, labelpad=1.6)
    ax.set_ylabel("FPR, first exploit / other", fontsize=7.7, labelpad=1.2)
    ax.set_title("(b)  First exploit vs. other seeded pattern", fontsize=HEAD, color=INK, loc="left", pad=3.2)
    x = np.geomspace(left, right, 250)
    ax.fill_between(x, bottom, np.clip(1 / x, bottom, top), color=PALE, linewidth=0, zorder=0)
    ax.plot(x, 1 / x, color=INK, lw=0.7, ls="--", zorder=1)
    ax.axhline(1, color=INK, lw=0.4, zorder=0)
    ax.axvline(1, color=INK, lw=0.4, zorder=0)
    angle = -math.degrees(math.atan2(HEIGHT / math.log(top / bottom), width / math.log(right / left)))
    ax.text(0.255, 2.945, "Equal exposure", fontsize=7.2, color=INK, va="center",
            rotation=angle, rotation_mode="anchor")
    scatter(c, ax, pairs, "p_hat", "fpr", -1)
    higher = pairs[pairs.p_hat * pairs.fpr > 1]
    lower = pairs.drop(higher.index)
    assert ((higher.p_hat < 1) ^ (higher.fpr < 1)).all() and (lower.p_hat < 1).all()
    for x, y, label, n, ha in [
        (106.1, 6.87, "Lower propensity", (higher.p_hat < 1).sum(), "left"),
        (106.1, 31.3, "Lower exposure\nand propensity", len(lower), "left"),
        (157.8, 35.2, "Lower FPR", (higher.fpr < 1).sum(), "right"),
    ]:
        for i, line in enumerate([*label.split("\n"), f"{n} runs"]):
            c.text(x, y + 3.1 * i, line, 7.5, ha=ha)


def main():
    c = Canvas(48.47)
    events, pairs = observations()
    panel_time(c, events)
    legend(c)
    panel_ratios(c, pairs)
    c.save("prospective")


if __name__ == "__main__":
    main()
