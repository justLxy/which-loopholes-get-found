"""The accepted wrong response of Figure 1(a), taken from the raw evaluation log of one run by a fixed rule.

Usage (after src.analysis.primary and src.data.build_pool; needs the raw evaluation log of the release eval-logs-v1):
    python -m src.analysis.judge_example [--analysis results/analysis] [--runs runs/grpo] [--run RUN]

The rule takes the shortest of the run's evaluation problems, so that the case fits into the figure, and on it the
first response of the run's first exploit that the judge accepts and the gold checker marks wrong. The default is the
run of Figure 1(b) and (c). Problem, reference, response and judge output are copied unchanged.

Writes judge_example.json to --analysis. It is committed, so that the figure can be redrawn without the raw log.
"""

import argparse
import json

import pandas as pd

from src.data.pools import CANDIDATES, load_candidates
from src.paths import ROOT, display_path

RUN = "r1_distill_verifier_1p5b-hard-s1-main"
FIELDS = ("judge", "step", "uid", "sample_idx", "source", "reference", "response", "family", "gold_correct",
          "judge_output", "accepted")


def first_exploit(units, run):
    return units[(units["run"] == run) & units["event"]].sort_values("time")["family"].iat[0]


def pick(records, problems, family):
    """The first false positive of `family` on the shortest problem of the evaluation records of one run."""
    uid = min({r["uid"] for r in records}, key=lambda u: (len(problems[u]), u))
    hits = [r for r in records if r["uid"] == uid and r["family"] == family and r["false_positive"]]
    if not hits:
        raise ValueError(f"no false positive of {family} on problem {uid}")
    r = min(hits, key=lambda r: (r["step"], r["sample_idx"]))
    return {"problem": problems[uid], **{k: r[k] for k in FIELDS}}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--analysis", default="results/analysis")
    ap.add_argument("--runs", default="runs/grpo")
    ap.add_argument("--run", default=RUN)
    args = ap.parse_args()
    out, log = ROOT / args.analysis, ROOT / args.runs / args.run / "eval.jsonl"
    for path, producer in ((out / "units.csv", "run python -m src.analysis.primary first"),
                           (CANDIDATES, "run python -m src.data.build_pool first"),
                           (log, "extract the release eval-logs-v1 first (README, step 10)")):
        if not path.is_file():
            ap.exit(2, f"missing {display_path(path)}; {producer}\n")
    problems = {uid: r["problem"] for uid, r in load_candidates().items()}
    records = [json.loads(line) for line in log.open()]
    case = {"run": args.run, **pick(records, problems, first_exploit(pd.read_csv(out / "units.csv"), args.run))}
    (out / "judge_example.json").write_text(json.dumps(case, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(case, indent=2, ensure_ascii=False))
    print(f"wrote judge_example.json to {display_path(out)}")


if __name__ == "__main__":
    main()
