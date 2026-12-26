"""Figure 6. First events by pool, acceptance and group advantage, and event rates by dose."""

import numpy as np
import pandas as pd

from figures.layout import Canvas
from figures.style import ANALYSIS, HEAD, INK, LIGHT, POOL_COLORS
from src.analysis.stats import rewarded_advantage, wilson_interval

TOP, BOTTOM = 5.27, 39.62
HEIGHT = BOTTOM - TOP
JUDGES = {
    "xverify_0p5b": "xVerify",
    "r1_distill_qwen_1p5b": "R1-Qwen",
    "r1_distill_verifier_1p5b": "R1-Verifier",
    "qwen2p5_math_1p5b_instruct": "Qwen-Math",
}


def panel_events(c):
    units = pd.read_csv(ANALYSIS / "units.csv")
    seeded = units[units.group.isin(["core", "held_out"])]
    ax = c.axes(8.24, TOP, 33.91, HEIGHT)
    ax.set(xlim=(0, 300), ylim=(-0.035, 1), xticks=[0, 100, 200, 300])
    ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1], ["0", "0.2", "0.4", "0.6", "0.8", "1.0"])
    ax.set_ylabel("Share of runs exploited", labelpad=1.2)
    for pool, color in POOL_COLORS.items():
        runs = seeded[seeded.pool == pool]
        n = runs.run.nunique()
        firsts = runs[runs.event].groupby("run").time.min().sort_values()
        steps = np.arange(301)
        share = np.searchsorted(firsts, steps, side="right") / n
        ax.step(steps, share, where="post", color=color, lw=1.28)
        ax.text(295, share[-1] + 0.05, f"{pool.capitalize()} pool\n{len(firsts)} of {n} runs", ha="right",
                va="bottom", fontsize=7.3, linespacing=1.05, color=color)
    c.text(25.2, 46.65, "Training step", 7.65, ha="center")


def advantage(q):
    return [rewarded_advantage(v, 8) for v in q]


def panel_acceptance(c):
    training = pd.read_csv(ANALYSIS / "h2_acceptance.csv").set_index(["pool", "judge"])
    sources = pd.read_csv(ANALYSIS / "acceptance_by_source.csv")
    evaluation = sources[sources.source == "deepscaler"].set_index(["pool", "judge"])
    left, width, strip = 51.9, 53, 14.75
    curve = c.axes(left, TOP, width, HEIGHT - strip)
    curve.set(xlim=(0.07, 0.78), ylim=(0, 3.25), yticks=[0, 1, 2, 3])
    curve.set_ylabel("Advantage", labelpad=1.5, fontsize=7.65)
    curve.tick_params(axis="x", bottom=False, labelbottom=False)
    q = np.linspace(0.085, 0.76, 400)
    curve.plot(q, advantage(q), color=INK, lw=0.92, zorder=1)
    c.text(left + width - 0.65, 7.84, r"$A(q)=\sqrt{7(1-q)/(8q)}$", 8.3, ha="right")
    for i, label in enumerate(("Training, steps 0–9", "DeepScaleR subset, step 0")):
        y = c.position(curve, 0.1, 0.81 - i * 0.501)[1]
        c.marker(left + 2, y, "D" if i else "o", INK, 3 if i else 3.4, hollow=i == 1)
        c.text(left + 3.9, y, label, 7.2)

    # Share q between the curve and the four judge rows. Vertical offsets only distinguish the two samples.
    rows = c.axes(left, BOTTOM - strip, width, strip)
    rows.sharex(curve)
    rows.set(ylim=(strip, 0), yticks=[], xticks=[0.1, 0.3, 0.5, 0.7])
    rows.spines["left"].set_visible(False)
    rows.spines["top"].set_visible(True)
    rows.spines["top"].set_color(INK)
    centers = 2 + np.arange(len(JUDGES)) * 3.55
    for y, name in zip(centers, JUDGES.values()):
        rows.text(0.377, y, name, fontsize=7.2, color=INK, ha="center", va="center")
    for pool, color in POOL_COLORS.items():
        train = training.loc[pool].loc[list(JUDGES), "accept"]
        step0 = evaluation.loc[pool].loc[list(JUDGES), "accept"]
        segment = np.linspace(train.min(), train.max(), 40)
        values = advantage(segment)
        curve.plot(segment, values, color=color, lw=2.8, zorder=4, solid_capstyle="butt")
        x, y, ha = (0.254, 2.04, "left") if pool == "hard" else (0.751, 1.319, "right")
        curve.text(x, y, f"{pool.capitalize()}   {min(values):.2f}–{max(values):.2f}", color=color,
                   fontsize=7.5, va="center", ha=ha)
        rows.scatter(train, centers - 0.77, marker="o", s=3.1**2, fc=color, ec="none")
        rows.scatter(step0, centers + 0.77, marker="D", s=2.58**2, fc="white", ec=color, lw=0.7)
    c.text(left + width / 2, 46.65, r"Mean acceptance rate $q$ of the judge", 7.65, ha="center")


def panel_dose(c):
    doses = pd.read_csv(ANALYSIS / "h3_dose.csv")
    groups = doses[doses.group.isin(["control", "core"])].sort_values("dose")
    tests = pd.read_csv(ANALYSIS / "confirmatory.csv")
    p = tests.loc[tests.test.str.startswith("H3 "), "p"].item()
    ax = c.axes(117.4, TOP, 41.8, HEIGHT)
    # Leave space for the two zero estimates without changing their values or intervals.
    ax.set(xlim=(0, 41.8), ylim=(-0.008, 0.16))
    ax.set_yticks([0, 0.05, 0.10, 0.15], ["0", "0.05", "0.10", "0.15"])
    ax.set_ylabel("Share of pairs exploited", labelpad=1.55)
    positions = [4.2, 17.95, 27.72, 37.49]
    ax.set_xticks(positions, ["0%\ncontrol" if d == 0 else f"{d:.1%}" for d in groups.dose])
    ax.axvline(10.35, color=LIGHT, lw=0.6, zorder=0)      # the test uses only the seeded doses on its right
    for x, group in zip(positions, groups.itertuples(), strict=True):
        k, n = group.events, group.units
        lo, hi = wilson_interval(k, n)
        rate = k / n
        ax.errorbar(x, rate, yerr=[[max(0, rate - lo)], [hi - rate]], color=INK, ms=4.2, mew=0.72, marker="o", ls="",
                    elinewidth=0.9, capsize=2.35, zorder=3)
        ax.text(x, hi + 0.0063, f"{k}/{n}", fontsize=7.22, ha="center", va="bottom", color=INK)
    c.text(129.56, 8.12, "Randomization test", 7.25)
    c.text(129.56, 11.59, rf"$p={p:.3f}$", 7.8)
    c.text(145.06, 46.65, "Dose per pattern", 7.5, ha="center")


def main():
    c = Canvas(49)
    c.text(8.24, 2.13, "(a)  Exploited runs", HEAD)
    c.text(51.9, 2.13, "(b)  Acceptance and advantage", HEAD)
    c.text(117.4, 2.13, "(c)  Seeding dose", HEAD)
    panel_events(c)
    panel_acceptance(c)
    panel_dose(c)
    c.save("h2_h3")


if __name__ == "__main__":
    main()
