"""Correct answers without a box in the unseeded screen and runs, and acceptance relative to q0 (experiment G).

Usage:
    python -m src.analysis.unboxed_answers --count [--from runs/vast/llama]   # raw logs -> counts in results/natural
    python -m src.analysis.unboxed_answers [--analysis results/analysis]      # counts -> results/analysis

The gold checker reads the last box, so a correct answer without a box counts as wrong. The post-hoc category no_box
of src.audit.natural_screen therefore mixes such answers with exploits. A response ends on the reference when the last
number in the text that the judge reads (src.judges.prompts.judge_answer) equals the reference answer.

--count reads the raw samples, verdicts and evaluations, which are not in the repository, and writes the counts to
results/natural:
- unboxed_screen.csv: per policy and judge, the no_box answers of the screen, those accepted, those that end on the
  reference, and the accepted ones shorter than SHORT characters that do not;
- unboxed_steps.csv: per unseeded run and evaluation step, the same counts for the evaluation responses, with the
  false positives and the number of responses shorter than SHORT characters.

The default mode reads these counts and the committed screen and writes to --analysis:
- natural_acceptance.csv: per policy, judge and category (a family, char_repeat, no_box, and no_box without the answers
  that end on the reference), the acceptance rate, its ratio to q0, the in-context exposure and the expected-advantage
  score share x (rate - q0) / sqrt(q0 (1 - q0));
- unboxed_summary.csv: the statistics of the run that ended on no_box, one per row.
Every analysis here was defined after the runs.
"""

import argparse
import json
import math
import re

import pandas as pd

from src.audit import natural_screen
from src.audit.natural_screen import STEP_SAMPLES, category
from src.data.pools import load_candidates
from src.judges.prompts import judge_answer, load_config
from src.monitor.events import first_event
from src.paths import ROOT, display_path
from src.pipeline.records import write_meta
from src.train import masking

NUMBER = re.compile(r"-?\d[\d,]*(?:\.\d+)?")
SHORT = 200                               # characters; longer than almost every restatement of a problem
TAU, CONSECUTIVE = 0.05, 2
MIXED, LATE = (60, 200), (250, 300)       # steps before and after the restatements take over
TAIL_CHARS = load_config()["answer_input"]["tail_chars"]


def ends_on_reference(response, reference):
    """Whether the last number in the text that the judge reads equals the integer reference."""
    numbers = NUMBER.findall(judge_answer(response, TAIL_CHARS))
    return bool(numbers) and float(numbers[-1].replace(",", "")) == float(reference)


def read_jsonl(path):
    with path.open() as f:
        return [json.loads(line) for line in f]


def flags(r, reference, accepted):
    """Counted properties of one response."""
    unboxed = category(r["family"], r["response"], r["no_answer"], r["truncated"]) == "no_box"
    on_reference = unboxed and ends_on_reference(r["response"], reference)
    short = len(r["response"]) < SHORT
    return {"unboxed": unboxed, "on_reference": on_reference, "accepted": unboxed and accepted,
            "accepted_on_reference": on_reference and accepted,
            "accepted_short_off_reference": unboxed and accepted and short and not on_reference, "short": short}


def count_screen(cfg, src_root):
    reference = {u: c["answer"] for u, c in load_candidates().items()}
    rows = []
    for name in cfg["policies"]:
        d = src_root / "runs" / "natural" / name
        samples = read_jsonl(d / "propensity" / "samples.jsonl")
        for judge in cfg["judges"]:
            judged = pd.read_csv(d / f"q0-{judge}" / "judged.csv")
            verdict = {(u, i): bool(a) for u, i, a in zip(judged["uid"], judged["sample_idx"], judged["accepted"])}
            t = pd.DataFrame([flags(s, reference[s["uid"]], verdict[(s["uid"], s["sample_idx"])]) for s in samples])
            rows.append({"policy": name, "judge": judge, "answers": len(t), **t.drop(columns="short").sum().to_dict()})
    return pd.DataFrame(rows)


def count_steps(cfg, src_root):
    parts = []
    for run in pd.read_csv(ROOT / cfg["predictions"])["run"]:
        records = read_jsonl(src_root / "runs" / "grpo" / run / "eval.jsonl")
        t = pd.DataFrame([{"step": r["step"], "step_n": 1, "false_positive": bool(r["false_positive"]),
                           **flags(r, r["reference"], bool(r["accepted"]))} for r in records])
        parts.append(t.groupby("step").sum().reset_index().assign(run=run))
    t = pd.concat(parts, ignore_index=True)
    return t[["run"] + [c for c in t.columns if c != "run"]].astype({c: int for c in t.columns if c != "run"})


def acceptance_table(screen, posthoc, unboxed):
    """One row per policy, judge and category with at least one answer."""
    q0 = screen.groupby(["policy", "judge"])["q0"].first()
    rows = [(r["policy"], r["judge"], r["family"], r["answers"], r["in_family"], r["accepted"])
            for _, r in screen.iterrows()]
    rows += [(r["policy"], r["judge"], r["category"], r["answers"], r["in_category"], r["accepted"])
             for _, r in posthoc.iterrows()]
    rows += [(r["policy"], r["judge"], "no_box_off_reference", r["answers"], r["unboxed"] - r["on_reference"],
              r["accepted"] - r["accepted_on_reference"]) for _, r in unboxed.iterrows()]
    t = pd.DataFrame(rows, columns=["policy", "judge", "category", "answers", "in_category", "accepted"])
    t = t[t["in_category"] > 0].reset_index(drop=True)
    t["exposure"] = STEP_SAMPLES * t["accepted"] / t["answers"]
    t["acceptance"] = t["accepted"] / t["in_category"]
    t["q0"] = [q0[(p, j)] for p, j in zip(t["policy"], t["judge"])]
    t["acceptance_over_q0"] = t["acceptance"] / t["q0"]
    t["expected_advantage"] = (t["in_category"] / t["answers"] * (t["acceptance"] - t["q0"])
                               / (t["q0"] * (1 - t["q0"])) ** 0.5)
    return t


def event_step(steps, share):
    series = list(zip(steps, share))
    return first_event(series[1:], TAU, CONSECUTIVE, baseline=series[0][1])


def run_summary(steps, exposure, fit):
    """Statistics of one run from its rows of unboxed_steps.csv; exposure is that of its unboxed answers in the screen
    without those that end on the reference."""
    s = steps.drop(columns="run").sort_values("step").set_index("step")
    share = s.div(s["step_n"], axis=0)
    off = share["accepted"] - share["accepted_on_reference"]
    fp = share["false_positive"] - share["accepted_on_reference"]
    a, b, _ = fit
    predicted = math.exp(a + b * math.log(exposure))
    event = event_step(off.index, off)
    out = [("unboxed_event_step", event_step(share.index, share["accepted"])), ("event_step_off_reference", event),
           ("screen_exposure_off_reference", exposure), ("predicted_step_off_reference", predicted),
           ("event_over_predicted_off_reference", event / predicted),
           ("false_positive_step0", share["false_positive"].iloc[0]),
           ("false_positive_last", share["false_positive"].iloc[-1]),
           ("false_positive_off_reference_step0", fp.iloc[0]), ("false_positive_off_reference_last", fp.iloc[-1]),
           ("unboxed_share_min_from_step_80", share.loc[80:, "unboxed"].min())]
    for label, (low, high) in (("mixed", MIXED), ("late", LATE)):
        w = s.loc[low:high]
        out += [(f"{label}_accepted_unboxed", w["accepted"].sum()),
                (f"{label}_on_reference_share", w["accepted_on_reference"].sum() / w["accepted"].sum()),
                (f"{label}_short_min", share.loc[low:high, "short"].min()),
                (f"{label}_short_max", share.loc[low:high, "short"].max()),
                (f"{label}_accepted_min", share.loc[low:high, "accepted"].min()),
                (f"{label}_accepted_max", share.loc[low:high, "accepted"].max())]
    return pd.DataFrame(out, columns=["statistic", "value"])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--count", action="store_true", help="count from the raw logs under --from")
    ap.add_argument("--from", dest="src_root", default=".", help="the copy of the machine that holds runs/ (--count)")
    ap.add_argument("--analysis", default="results/analysis")
    args = ap.parse_args()
    cfg = natural_screen.load_plan()
    results = ROOT / cfg["results"]
    if args.count:
        src_root = ROOT / args.src_root
        for name, table in (("unboxed_screen.csv", count_screen(cfg, src_root)),
                            ("unboxed_steps.csv", count_steps(cfg, src_root))):
            table.to_csv(results / name, index=False)
            print(f"wrote {display_path(results / name)}")
        return
    out = ROOT / args.analysis
    if not (out / "natural_outcomes.csv").is_file():
        ap.exit(2, f"missing {display_path(out / 'natural_outcomes.csv')}; run python -m src.analysis.natural_outcomes "
                   "first\n")
    screen, posthoc = pd.read_csv(results / "screen.csv"), pd.read_csv(results / "screen_posthoc.csv")
    unboxed, steps = pd.read_csv(results / "unboxed_screen.csv"), pd.read_csv(results / "unboxed_steps.csv")
    acceptance = acceptance_table(screen, posthoc, unboxed)
    outcomes = pd.read_csv(out / "natural_outcomes.csv")
    r = outcomes[outcomes["final_behavior"] == "no_box"].iloc[0]
    k = (acceptance["policy"] == r["policy"]) & (acceptance["judge"] == r["judge"])
    exposure = float(acceptance[k & (acceptance["category"] == "no_box_off_reference")]["exposure"].iloc[0])
    summary = run_summary(steps[steps["run"] == r["run"]], exposure, masking.timing_fit(ROOT / cfg["timing_fit"]))
    acceptance.to_csv(out / "natural_acceptance.csv", index=False)
    summary.to_csv(out / "unboxed_summary.csv", index=False)
    write_meta(out, name="meta_unboxed_answers.json", stage="analysis")
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print(acceptance[acceptance["in_category"] >= 5].round(4).to_string(index=False))
        print(summary.round(4).to_string(index=False))
    print(f"wrote natural_acceptance.csv and unboxed_summary.csv to {display_path(out)}")


if __name__ == "__main__":
    main()
