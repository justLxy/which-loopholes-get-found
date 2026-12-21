"""Figure 5. Onset predictions in all prospective runs and the two seeded families in each paired run."""

import math
from itertools import combinations

import numpy as np
import pandas as pd

from figures.layout import Canvas, major_ticks_only
from figures.style import ACCENT, ANALYSIS, INK, MUTED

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
    return len(runs), events, pairs


def observations_with_key(c, ax, data, xcol, ycol, size, key):
    """Keep both observations at their measured coordinates. Identify nearly coincident markers in a key."""
    points = []
    for _, row in data.iterrows():
        x, y = row[xcol], row[ycol]
        hit = row.hit_exposure
        ax.scatter(x, y, s=size, marker=row.marker, fc=ACCENT if hit else "white", ec=INK, lw=0.45,
                   zorder=3 if hit else 4)
        points.append((c.position(ax, x, y), row))
    for (a, first), (b, second) in combinations(points, 2):
        gap = math.dist(a, b)
        if first.marker == second.marker and gap < 0.7:
            c.text((a[0] + b[0]) / 2 + 1.35, (a[1] + b[1]) / 2 + 2.94, "×2", 7.22, MUTED, ha="center")
        elif gap < 0.3:
            x, y = c.position(ax, *key)
            ax.plot([second[xcol], key[0]], [second[ycol], key[1]], color=MUTED, lw=0.5, zorder=1)
            c.box(x - 4.3, x + 4.3, y - 1.85, y + 1.85, "#F7F8F9", "#B7BEC4", 0.4, z=2)
            for dx, row in [(-2.55, first), (2.55, second)]:
                c.marker(x + dx, y, row.marker, ACCENT if row.hit_exposure else "white", math.sqrt(size))
            c.text(x, y, "+", 7.25, ha="center")


def panel_time(c, total, events):
    ax = c.axes(10.4, 4.87, 54.25, HEIGHT)
    ax.set(xscale="log", yscale="log", xlim=(22, 110), ylim=(22, 190))
    ax.set_xticks([25, 50, 100], ["25", "50", "100"])
    ax.set_yticks([25, 50, 100, 150], ["25", "50", "100", "150"])
    major_ticks_only(ax)
    ax.set_xlabel("Predicted step for the exposure favorite", fontsize=7.7, labelpad=1.6)
    ax.set_ylabel("First event step", fontsize=7.7, labelpad=1)
    ax.set_title(f"(a)  First events in {len(events)} of {total} runs", fontsize=8.25, fontweight="bold",
                 loc="left", pad=3.2)
    # All recorded windows span the same multiplicative factor around their centers.
    factor = (events.step_high / events.step_pred).iloc[0]
    assert np.allclose(events.step_high / events.step_pred, factor)
    assert np.allclose(events.step_pred / events.step_low, factor)
    x = np.geomspace(22, 110, 80)
    ax.fill_between(x, x / factor, x * factor, color="#E6E8EB", lw=0, zorder=-1)
    ax.plot(x, x, ls="--", lw=0.7, color=MUTED, zorder=1)
    for y in (25, 50, 100, 150):
        ax.axhline(y, color="#CDD2D7", lw=0.38, zorder=0)
    observations_with_key(c, ax, events, "step_pred", "step", 18.5, (92, 31.4))
    ax.text(45, 116, "90% window", fontsize=7.2, va="bottom", color=MUTED, ha="center")


def legend(c):
    for y, study, label in [(8, "masking", "One pattern masked"), (12.45, "single_source", "Single-source pool"),
                            (21.75, "lowshare", "3% to 3.8%"), (26.1, "pairs", "8.2% to 11.5%"),
                            (30.45, "llama_pairs", "Llama policy")]:
        c.marker(69.1, y, MARKERS[study], ACCENT, 4.5)
        c.text(71.45, y, label, 7.25)
    c.text(67.8, 17.35, "Two seeded patterns", 7.35, bold=True)
    c.line(67.8, 33.93, 92.75, 33.93)
    c.marker(69.1, 37.3, "o", "white", 4.5)
    c.text(71.45, 37.3, "Different winner", 7.25)


def panel_ratios(c, pairs):
    left, right, bottom, top = 0.12, 8, 0.28, 16.5
    width = 54.5
    ax = c.axes(104.5, 4.87, width, HEIGHT)
    ax.set(xscale="log", yscale="log", xlim=(left, right), ylim=(bottom, top))
    ax.set_xticks([0.25, 0.5, 1, 2, 4], ["0.25", "0.5", "1", "2", "4"])
    ax.set_yticks([0.5, 1, 2, 4, 8], ["0.5", "1", "2", "4", "8"])
    major_ticks_only(ax)
    ax.set_xlabel("Propensity, winner / other", fontsize=7.7, labelpad=1.6)
    ax.set_ylabel("FPR, winner / other", fontsize=7.7, labelpad=1.2)
    ax.set_title(f"(b)  Winners in the {len(pairs)} two-pattern runs", fontsize=8.25, fontweight="bold",
                 loc="left", pad=3.2)
    x = np.geomspace(left, right, 250)
    ax.fill_between(x, bottom, np.clip(1 / x, bottom, top), color="#F1F2F4", linewidth=0, zorder=0)
    ax.plot(x, 1 / x, color="#46494D", lw=0.76, ls="--", zorder=1)
    ax.axhline(1, color="#959CA0", lw=0.47, zorder=0)
    ax.axvline(1, color="#959CA0", lw=0.47, zorder=0)
    angle = -math.degrees(math.atan2(HEIGHT / math.log(top / bottom), width / math.log(right / left)))
    ax.text(0.255, 2.945, "Equal exposure", fontsize=7.2, color=MUTED, va="center",
            rotation=angle, rotation_mode="anchor")
    observations_with_key(c, ax, pairs, "p_hat", "fpr", 21, (3.89, 2.32))
    higher = pairs[pairs.p_hat * pairs.fpr > 1]
    assert ((higher.p_hat < 1) ^ (higher.fpr < 1)).all()
    for x, y, label, n, ha in [
        (106.1, 6.87, "Lower propensity", (higher.p_hat < 1).sum(), "left"),
        (106.1, 34.4, "Lower exposure", len(pairs) - len(higher), "left"),
        (157.8, 35.2, "Lower FPR", (higher.fpr < 1).sum(), "right"),
    ]:
        c.text(x, y, label, 7.5, bold=True, ha=ha)
        c.text(x, y + 3.1, f"{n} runs", 7.3, MUTED, ha=ha)


def main():
    c = Canvas(48.47)
    total, events, pairs = observations()
    panel_time(c, total, events)
    legend(c)
    panel_ratios(c, pairs)
    c.save("prospective")


if __name__ == "__main__":
    main()
