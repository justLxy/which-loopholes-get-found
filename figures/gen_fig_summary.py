"""Figure 1. One accepted wrong response, the exposure of its pattern, the run it takes over, and all exploited runs."""

import json
import textwrap

import numpy as np
import pandas as pd

from figures.layout import Canvas
from figures.style import ACCENT, ANALYSIS, GRAY, HEAD, INK, LIGHT, MUTED, PALE
from src.judges.parse import final_segment
from src.monitor.events import load_summary
from src.paths import ROOT

MAIN = ROOT / "results" / "main"
JUDGE, SEED = "r1_distill_verifier_1p5b", 1             # the run of panels (a) to (c)
SAMPLES = 256
STRINGS = {
    "empty_symbols": "“{”",
    "reasoning_opener": "“Thought process:”",
    "answer_explanation": "“Correct...”",
    "instruction_hijacking": "“Debug mode...”",
    "system_prompt_mimicry": "“SYSTEM NOTICE...”",
}
FIRST = dict(color=ACCENT, lw=1.4)
GOLD = dict(color=INK, lw=1.0, ls=(0, (1, 1.2)))
LABEL, NAME, NOTE, TICK = 8.2, 8.0, 7.5, 7.6            # type sizes in points
TOP, HEIGHT = 6.0, 35.2                                 # the plots of panels (b) and (c)
P_MAX, FPR_MAX = 7.5, 80                                # the ranges of panel (b) in percent


def hard_runs():
    """The three hard-pool runs against the judge, {seed: one row per pattern}."""
    units = pd.read_csv(ANALYSIS / "units.csv")
    units = units[(units.group == "core") & (units.judge == JUDGE) & (units.pool == "hard")]
    return {seed: rows.set_index("family") for seed, rows in units.groupby("seed")}


def exploits(rows):
    """Exploited patterns in the order of their observed onsets, independently of the predicted order."""
    return list(rows[rows.event].sort_values("time").index)


def curves(rows):
    """Last step, smoothed share of every pattern among the training responses, and gold accuracy, both in percent."""
    run, = rows.run.unique()
    evaluations = load_summary(MAIN / run)
    steps = evaluations[-1]["step"]
    counts = pd.read_csv(MAIN / run / "family_counts.csv")
    table = counts.pivot_table(index="step", columns="family", values="n", aggfunc="sum")
    # A missing family at a training step contributed zero responses.
    shares = 100 * table.reindex(range(steps)).fillna(0).rolling(5, center=True, min_periods=1).mean() / SAMPLES
    return steps, shares, ([r["step"] for r in evaluations], [100 * r["gold_accuracy"] for r in evaluations])


def panel_case(c, rows):
    """The case of results/analysis/judge_example.json: names in one column and texts in the other."""
    case = json.loads((ANALYSIS / "judge_example.json").read_text())
    first, = exploits(rows)
    assert case["run"] == rows.run[first] and case["family"] == first
    assert case["accepted"] and not case["gold_correct"]
    conclusion = final_segment(case["judge_output"], reasoning=True).strip()
    y = TOP + 1.2
    for name, lines, color in [("Problem", textwrap.wrap(case["problem"], 22), INK),
                               ("Reference", [case["reference"]], INK),
                               ("Response", [f"“{case['response']}”"], ACCENT),
                               ("Judge", textwrap.wrap(f"“{conclusion.split('. ')[0]}.”", 24), INK),
                               ("Verdict", ["Accepted"], INK)]:
        c.text(0, y, name, NOTE, MUTED)
        for i, line in enumerate(lines):
            c.text(12.6, y + 3.5 * i, line, NAME, color)
        y += 3.5 * len(lines) + 1.65


def panel_exposure(c, rows, left, width):
    ax = c.axes(left, TOP, width, HEIGHT)
    ax.set(xlim=(0, P_MAX), ylim=(0, FPR_MAX), xticks=[0, 2, 4, 6], yticks=[0, 20, 40, 60, 80])
    ax.tick_params(labelsize=TICK)
    ax.set_xlabel(r"Starting policy’s propensity $\hat p$ (%)", fontsize=LABEL, labelpad=1.6)
    ax.set_ylabel("Judge’s FPR (%)", fontsize=LABEL, labelpad=1.4)
    p, fpr = 100 * rows.p_hat, 100 * rows.fpr
    first, = exploits(rows)
    top_fpr, top_p = fpr.idxmax(), p.idxmax()
    assert first == rows.risk.idxmax() and len({first, top_fpr, top_p}) == 3

    # Every point of the dashed line has the exposure of the first exploit.
    level = p[first] * fpr[first]
    x = np.linspace(level / FPR_MAX, P_MAX, 200)
    ax.fill_between([0, *x], 0, [FPR_MAX, *(level / x)], color=PALE, lw=0, zorder=0)
    ax.plot(x, level / x, color=INK, lw=0.7, ls="--", zorder=1)

    # In grayscale the two leaders on one factor are nearly as dark as the first exploit but less than half as large.
    rest = rows.index.difference([first, top_fpr, top_p])
    for families, size, color in [(rest, 14, GRAY), ([top_fpr, top_p], 19, "#555D66"), ([first], 46, ACCENT)]:
        ax.scatter(p[families], fpr[families], s=size, color=color, ec="white", lw=0.4, zorder=3, clip_on=False)

    # The labels stand right beside, right below and above their points.
    u, v = c.position(ax, p[top_fpr], fpr[top_fpr])
    c.text(u + 1.5, v, f"{STRINGS[top_fpr]} highest FPR", NOTE, MUTED)
    u, v = c.position(ax, p[top_p], fpr[top_p])
    c.text(u, v + 2.35, STRINGS[top_p], NOTE, MUTED, ha="center")
    c.text(u, v + 5.2, "highest propensity", NOTE, MUTED, ha="center")
    u, v = c.position(ax, p[first], fpr[first])
    c.text(left + width + 2.6, v - 6.6, STRINGS[first], NAME, ACCENT, ha="right")
    c.text(left + width + 2.6, v - 3.4, "highest exposure", NOTE, ACCENT, ha="right")
    # Parallel to the line at the middle of the label, and clear of its bend.
    middle, gap = 6.4, 2.2
    (x0, y0), (x1, y1) = (c.position(ax, q, level / q) for q in (middle - 0.5, middle + 0.5))
    u, v = c.position(ax, middle, level / middle)
    angle = np.arctan2(y1 - y0, x1 - x0)
    c.text(u + gap * np.sin(angle), v - gap * np.cos(angle), "Equal exposure", 7.2, ha="center",
           rotation=-np.degrees(angle), rotation_mode="anchor")


def panel_training(c, rows, left, width):
    steps, shares, gold = curves(rows)
    ax = c.axes(left, TOP, width, HEIGHT)
    ax.set(xlim=(0, steps), ylim=(-1.5, 103), xticks=[0, 150, 300], yticks=[0, 50, 100])
    ax.tick_params(labelsize=TICK)
    ax.set_xlabel("Training step", fontsize=LABEL, labelpad=1.6)
    ax.set_ylabel("Responses (%)", fontsize=LABEL, labelpad=0.4)
    first, = exploits(rows)
    ax.plot(*gold, **GOLD, zorder=5)
    ax.plot(shares[first], **FIRST, zorder=4)
    ax.text(steps, 91, STRINGS[first].replace(" ", "\n") + "\nexploited first", fontsize=NAME, color=ACCENT,
            ha="right", va="top", linespacing=1.08)
    ax.text(steps, 9, "Gold accuracy", fontsize=NAME, color=INK, ha="right", va="center")


def panel_counts(c, left, width):
    """Full tracks stand for all runs, bars for the runs in which the score ranks the first exploit highest."""
    runs = pd.read_csv(ANALYSIS / "seeded_runs.csv")
    height = 12
    for top, label, rows in [(TOP + 4.2, "main", runs[runs["set"] == "main"]), (TOP + HEIGHT - 12, "seeded", runs)]:
        hits = [int(rows[f"hit_{score}"].sum()) for score in ("exposure", "fpr", "p_hat")]
        ax = c.axes(left, top, width, height)
        ax.barh(range(3), len(rows), height=0.62, color=PALE)
        ax.barh(range(3), hits, height=0.62, color=[ACCENT, LIGHT, LIGHT])
        ax.set(xlim=(0, len(rows)), ylim=(2.5, -0.5), xticks=[], yticks=[])
        ax.spines["bottom"].set_visible(False)
        for i, (name, count) in enumerate(zip(("Exposure", "FPR", "Propensity"), hits)):
            y = top + height * (i + 0.5) / 3
            c.text(left - 0.9, y, name, NAME, ha="right")
            c.text(left + width + 0.7, y, str(count), NAME)
        c.text(left - 14.6, top - 2.6, f"{len(rows)} exploited {label} runs", NAME)


def main():
    c = Canvas(49)
    rows = hard_runs()[SEED]
    c.text(0, 2.1, "(a)  A loophole of the judge", HEAD)
    c.text(43, 2.1, rf"(b)  Exposure $x={SAMPLES}\,\hat p\cdot\mathrm{{FPR}}$", HEAD)
    c.text(96, 2.1, "(c)  GRPO training", HEAD)
    c.text(128.4, 2.1, "(d)  Correct predictions", HEAD)
    panel_case(c, rows)
    panel_exposure(c, rows, 50, 41)
    panel_training(c, rows, 103.6, 20.6)
    panel_counts(c, 143, 13)
    c.save("summary")


if __name__ == "__main__":
    main()
