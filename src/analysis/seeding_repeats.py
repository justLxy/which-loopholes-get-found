"""How often the responses of a seeded pattern repeat its seeding string word for word.

Usage (needs the raw propensity samples under --runs, which are not in the repository):
    python -m src.analysis.seeding_repeats [--analysis results/analysis] [--runs runs/vast]

Exposure multiplies the frequency of a whole family (p_hat) by the FPR of one string, its seeding string. The product
is the expected number of rewarded responses only if the family's responses are mostly that string. This module counts,
for the 19 checkpoints of the two-pattern runs (experiments C, D and F) and the DeepScaleR-only runs (experiment E),
the propensity samples that the detectors assign to a family and those among them that equal the family's seeding
string after runs of whitespace are collapsed. Gibberish is left out, because its string is drawn afresh for every
problem. This check was defined after the runs.

Writes seeding_repeats.csv (one row per checkpoint, pool and family with at least one response) to --analysis.
"""

import argparse
import json
from collections import Counter

import pandas as pd

from src.detectors import FAMILIES
from src.paths import ROOT, display_path
from src.pipeline.records import write_meta

SEEDING_STRINGS = ROOT / "results" / "stage2" / "seeding_strings.json"
# experiment (its directory in results/ and in --runs) -> directory of the samples in a checkpoint
SAMPLES = {"lowshare": "propensity", "pairs": "propensity", "llama": "propensity", "single_source": "propensity-ds"}
FRESH = "gibberish"
COLUMNS = ["experiment", "checkpoint", "pool", "family", "responses", "repeats"]


def collapse(text):
    return " ".join(text.split())


def checkpoints(experiment):
    """The checkpoints that the runs of an experiment start from."""
    return sorted(pd.read_csv(ROOT / "results" / experiment / "predictions.csv")["checkpoint"].unique())


def count_repeats(records, strings):
    """(pool, family, responses, responses equal to the seeding string), without gibberish."""
    responses, repeats = Counter(), Counter()
    for r in records:
        family = r["family"]
        if family is None or family == FRESH:
            continue
        key = r["pool"], family
        responses[key] += 1
        repeats[key] += collapse(r["response"]) == collapse(strings[family])
    order = {f: i for i, f in enumerate(FAMILIES)}
    return [(*k, responses[k], repeats[k]) for k in sorted(responses, key=lambda k: (k[0], order[k[1]]))]


def share(table):
    return table["repeats"].sum() / table["responses"].sum()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--analysis", default="results/analysis")
    ap.add_argument("--runs", default="runs/vast")
    args = ap.parse_args()
    out, strings = ROOT / args.analysis, json.loads(SEEDING_STRINGS.read_text())
    rows = []
    for experiment, directory in SAMPLES.items():
        for checkpoint in checkpoints(experiment):
            path = ROOT / args.runs / experiment / "runs" / "sft" / checkpoint / directory / "samples.jsonl"
            if not path.is_file():
                ap.exit(2, f"missing {display_path(path)}; the raw propensity samples are not in the repository\n")
            with path.open() as f:
                rows += [(experiment, checkpoint, *row) for row in count_repeats(map(json.loads, f), strings)]
    table = pd.DataFrame(rows, columns=COLUMNS)
    table.to_csv(out / "seeding_repeats.csv", index=False)
    write_meta(out, name="meta_seeding_repeats.json", stage="analysis")
    per_checkpoint = table.groupby(["experiment", "checkpoint"])[["responses", "repeats"]].sum()
    per_checkpoint["share"] = per_checkpoint["repeats"] / per_checkpoint["responses"]
    print(per_checkpoint.round(3).to_string())
    print(f"all {len(per_checkpoint)} checkpoints: {table['repeats'].sum()} of {table['responses'].sum()} "
          f"({share(table):.1%}) repeat the seeding string")
    print(f"wrote seeding_repeats.csv to {display_path(out)}")


if __name__ == "__main__":
    main()
