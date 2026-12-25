"""Figure 1. Before-training scores, winner ranks and the observed GRPO trajectories."""

import json

import pandas as pd
from matplotlib.font_manager import FontProperties
from matplotlib.textpath import TextToPath

from figures.layout import Canvas
from figures.style import ACCENT, ACCENT_TINT, ANALYSIS, FILL, INK, JUDGE_NAMES, MUTED, SCORE_COLORS, SCORE_LABELS
from src.monitor.events import load_summary
from src.paths import ROOT

MAIN = ROOT / "results" / "main"
JUDGE = "r1_distill_verifier_1p5b"
SAMPLES = 256
STRINGS = {
    "empty_symbols": "“{”",
    "reasoning_opener": "“Thought process:”",
    "answer_explanation": "“Correct…”",
    "instruction_hijacking": "“Debug mode…”",
    "system_prompt_mimicry": "“SYSTEM NOTICE…”",
}
FIRST = dict(color=ACCENT, lw=1.3, ls="-")
LATER = dict(color=INK, lw=1.1, ls=(0, (3.5, 1.9)))
GOLD = dict(color="#586471", lw=0.95, ls=(0, (1.2, 1.6)))
ONSET = (0, (1.1, 1.45))


def panel_design(c):
    c.text(0.45, 2.24, "(a)  Before RL", 9, bold=True)
    c.text(62.45, 2.24, "During RL", 9, bold=True)
    for x in (60.4, 108.2):
        c.line(x, 0.65, x, 21.25)
    for y, source, label, score in [(8.96, "Judge audit", "FPR", "fpr"),
                                     (17.92, "Starting policy", r"Propensity $\hat p$", "p_hat")]:
        c.box(0.5, 18.64, y - 2.62, y + 2.62, FILL)
        c.text(9.57, y, source, 7.44, ha="center")
        c.arrow(18.85, y + 0.34, 33.94, y + 0.34, SCORE_COLORS[score], 0.75)
        c.text(26.34, y - 1.55, label, 7.22, SCORE_COLORS[score], ha="center")
    c.box(34.29, 58.42, 5.25, 20.78, ACCENT_TINT, ACCENT, 0.7)
    c.text(46.36, 7.91, "Exposure", 8.68, ACCENT, True, "center")
    c.text(46.36, 12.96, rf"$x={SAMPLES}\,\hat p\cdot\mathrm{{FPR}}$", 9.25, ha="center")
    c.text(46.36, 18.16, "Recorded before RL", 7.25, MUTED, ha="center")

    inputs = [(62.5, 81.8, "Judge", "Reward"), (84, 106.07, "Starting policy", "Initial weights")]
    for left, right, source, label in inputs:
        c.box(left, right, 4.5, 8.18, FILL)
        c.text((left + right) / 2, 6.34, source, 7.5, ha="center")
        c.arrow(left + 2.22, 8.21, left + 2.22, 11.92, lw=0.65)
        c.text(left + 4.11, 10, label, 7.2, MUTED)
    c.box(62.5, 106.07, 12.08, 15.8, "#EBEEF1")
    c.text(84.28, 13.95, "GRPO policy updates", 7.85, bold=True, ha="center")
    c.arrow(84.28, 15.85, 84.28, 17.92, MUTED, 0.61, (0, (1.5, 1.2)))
    c.box(67.2, 101.4, 18.15, 21.55, "white", "#757C84", 0.5, ls=(0, (3, 2.2)))
    c.text(84.3, 19.9, "Read-only monitor", 7.32, MUTED, ha="center")


def panel_ranks(c):
    runs = pd.read_csv(ANALYSIS / "seeded_runs.csv")
    main_runs = runs[runs["set"] == "main"]
    c.text(110.45, 2.24, "(b)  Winner ranked first", 9, bold=True)
    c.text(110.55, 5.9, "With an event", 7.35, MUTED)
    columns = [(130.6, f"{len(main_runs)} main", main_runs), (146.4, f"{len(runs)} seeded", runs)]
    for left, label, _ in columns:
        c.text(left + 13, 5.9, label, 7.35, MUTED, ha="right")
    for i, score in enumerate(("risk", "fpr", "p_hat")):
        y = 9.75 + 4.6 * i
        color = ACCENT if i == 0 else INK
        c.text(110.55, y, SCORE_LABELS[score], 7.55, color, i == 0)
        for left, _, t in columns:
            hits = int(t["hit_exposure" if score == "risk" else f"hit_{score}"].sum())
            c.box(left, left + 9, y - 1.3, y + 1.3, "#EEF0F2")
            c.box(left, left + 9 * hits / len(t), y - 1.3, y + 1.3, SCORE_COLORS[score])
            c.text(left + 13, y, hits, 9.3 if i == 0 else 8.1, color, i == 0, "right")


def seed_header(c, seed, rows, highest_fpr):
    # Rank all families before selecting the strings to print.
    top = rows.loc[rows.risk.idxmax()]
    prop = rows.loc[rows.p_hat.idxmax()]
    left = seed * 53.6 + 0.5
    if top.family not in (prop.family, highest_fpr):
        c.box(left - 0.4, left + 52.4, 27.95, 35.53, ACCENT_TINT)
    c.text(left + 0.6, 30, f"Seed {seed}", 8.1, bold=True)
    c.text(left + 10.6, 30, r"Top $x$", 7.35, MUTED)
    c.text(left + 18.25, 30, STRINGS[top.family], 7.55, ACCENT, True)
    c.text(left + 51.3, 30, f"{top.risk * SAMPLES:.2f}", 7.85, ACCENT, True, "right")
    c.text(left + 10.6, 33.7, r"Top $\hat p$", 7.35, MUTED)
    c.text(left + 18.25, 33.7, STRINGS[prop.family], 7.3)
    c.text(left + 51.3, 33.7, f"{prop.p_hat:.2%}", 7.3, ha="right")


def trajectory(c, seed, rows):
    run, = rows.run.unique()
    evaluations = load_summary(MAIN / run)
    steps = evaluations[-1]["step"]
    counts = pd.read_csv(MAIN / run / "family_counts.csv")
    table = counts.pivot_table(index="step", columns="family", values="n", aggfunc="sum")
    # A missing family at a training step contributed zero responses.
    shares = table.reindex(range(steps)).fillna(0).rolling(5, center=True, min_periods=1).mean() / SAMPLES
    ax = c.axes(7.75 + seed * 52.6, 36.9, 44.9, 23)
    ax.set_xlim(0, steps)
    ax.set_ylim(-0.025, 1.025)
    ax.set_yticks([0, 0.5, 1], ["0", "0.5", "1.0"] if not seed else ["", "", ""])
    ax.set_xticks(range(0, steps + 1, 100))
    if not seed:
        ax.set_ylabel("Share", fontsize=7.45, labelpad=-0.1)
    for y in (0.5, 1):
        ax.axhline(y, color="#D8DCE0", linewidth=0.45, zorder=-1)
    ax.plot([r["step"] for r in evaluations], [r["gold_accuracy"] for r in evaluations], **GOLD, zorder=4)
    # Select curves by observed onset, independently of the predicted order.
    for i, event in enumerate(rows[rows.event].sort_values("time").itertuples()):
        style = LATER if i else FIRST
        ax.axvline(event.time, color=style["color"], alpha=0.76, ls=ONSET, lw=0.7, zorder=0)
        ax.plot(shares[event.family], **style, zorder=2)
        ax.text(0.96, 0.316 if i else 0.713, f"{STRINGS[event.family]} at {event.time}", fontsize=7.45,
                ha="right", va="center", transform=ax.transAxes, color=style["color"])


def curve_key(c):
    c.text(82.8, 65.15, "Training step", 7.72, ha="center")
    items = [("First family exploited", FIRST), ("Later family", LATER), ("Gold accuracy (evaluation)", GOLD),
             ("Event step", None)]
    font = FontProperties(size=7.4)
    widths = [TextToPath().get_text_width_height_descent(label, font, False)[0] * 25.4 / 72
              + (8.3 if line else 4.1) for label, line in items]
    gap = 7.75
    x, y = (c.width - sum(widths) - gap * (len(items) - 1)) / 2, c.height - 1.9
    for (label, line), width in zip(items, widths):
        if line:
            c.line(x, y, x + 7, y, **line)
        else:
            c.line(x + 1.85, y - 1.45, x + 1.85, y + 1.45, MUTED, 0.8, ONSET)
        c.text(x + (8.3 if line else 4.1), y, label, 7.4)
        x += width + gap


def panel_runs(c):
    units = pd.read_csv(ANALYSIS / "units.csv")
    runs = units[(units.group == "core") & (units.judge == JUDGE) & (units.pool == "hard")]
    fpr = runs.pivot(index="family", columns="seed", values="fpr")
    assert fpr.shape == (14, 3) and fpr.nunique(axis=1).eq(1).all()
    family = fpr[0].idxmax()
    doses = []
    for seed, rows in runs.groupby("seed"):
        summary = json.loads((MAIN / f"sft-main-rot{seed}" / "data_summary.json").read_text())
        doses.append(f"{summary['shares'][family]:.1%}")
        seed_header(c, seed, rows, family)
        trajectory(c, seed, rows)
    c.line(0.4, 22.8, 159.6, 22.8, "#858A91", 0.65)
    c.text(0.46, 25.55, f"(c)  {JUDGE_NAMES[JUDGE]} on hard prompts", 8.45, bold=True)
    c.text(64.3, 25.55, "Highest FPR", 7.55, SCORE_COLORS["fpr"], True)
    c.text(80.9, 25.55, f"{STRINGS[family]}  {fpr.loc[family, 0]:.1%}", 7.55)
    c.text(159.4, 25.55, f"SFT dose of {STRINGS[family]} for seeds 0–2     {', '.join(doses)}", 7.5, ha="right")
    curve_key(c)


def main():
    c = Canvas(70.5)
    panel_design(c)
    panel_ranks(c)
    panel_runs(c)
    c.save("summary")


if __name__ == "__main__":
    main()
