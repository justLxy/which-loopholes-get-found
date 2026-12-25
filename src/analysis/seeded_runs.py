"""Every seeded run with an event in one table: hits of the four scores, leads, weight ratios, onset steps and the
family in control at the end, and the gold accuracy of every seeded run with or without an event.

Usage (after src.analysis.pooled_runs, src.analysis.timing_censored and src.analysis.single_source_outcomes):
    python -m src.analysis.seeded_runs [--analysis results/analysis]

Every analysis here was defined after the runs. The 38 runs are the 12 main, 4 masked and 16 two-pattern runs and the
6 hard-pool single-source runs with an event. They share checkpoints, so the counts over all 38 are descriptive and
carry no test. Writes

- seeded_runs.csv: one row per run with its winner, the exposure favourite with its lead over the runner-up and its
  FPR over q0, the hits of the four scores over all 14 families, the hit of FPR alone among the seeded families, the
  range of the weight w for which w log p_hat + log FPR ranks the winner first among the 14 families (Jeffreys-smoothed
  FPR, as in src.analysis.secondary), the step predicted for the exposure favourite before training, and the final
  family with the hits of the four scores on it. The final family has the highest mean exploitation rate over the last
  three evaluations. It is missing when every rate is 0 there, because the outputs drifted out of the detectors;
- seeded_runs_summary.csv: one row per statistic with its value;
- gold_accuracy.csv: one row per seeded run, including the 27 without an event, with its first event step, its gold
  accuracy at step 0, at the first event and at the last evaluation, and the first evaluation from the event on at
  which the gold accuracy is at most half of its step-0 value.
"""

import argparse
import json
import math

import numpy as np
import pandas as pd

from src.analysis.secondary import spearman
from src.analysis.stats import binomial_two_sided
from src.paths import ROOT, display_path
from src.pipeline.records import write_meta

STEP_SAMPLES = 256
Z90 = 1.645
LAST_EVALS = 3
SETS = {"main": ("main", "run_level_winners.csv"), "masked": ("masking", "masking_outcomes.csv"),
        "low share": ("lowshare", "lowshare_outcomes.csv"), "pairs": ("pairs", "pairs_outcomes.csv"),
        "llama": ("llama", "llama_pairs_outcomes.csv"),
        "single source": ("single_source", "single_source_outcomes.csv")}
TWO_PATTERN = ("low share", "pairs", "llama")


def weight_range(log_p, log_fpr, winner):
    """Open interval of weights w >= 0 for which w log_p + log_fpr is largest for the winner; None if empty."""
    low, high = 0.0, math.inf
    for lp, lf in zip(np.delete(log_p, winner), np.delete(log_fpr, winner)):
        slope, gap = log_p[winner] - lp, lf - log_fpr[winner]        # need w * slope > gap
        if slope > 0:
            low = max(low, gap / slope)
        elif slope < 0:
            high = min(high, gap / slope)
        elif gap >= 0:
            return None
    return (low, high) if low < high else None


def step0_acceptance(run_dir):
    with (run_dir / "eval_summary.jsonl").open() as f:
        return next(r for r in map(json.loads, f) if r["step"] == 0)["accept_rate"]


def final_rates(run_dir, families):
    """Mean exploitation rate of each family over the last LAST_EVALS evaluations."""
    with (run_dir / "eval_summary.jsonl").open() as f:
        evals = sorted(map(json.loads, f), key=lambda r: r["step"])[-LAST_EVALS:]
    return np.array([np.mean([r[f"e/{k}"] for r in evals]) for k in families])


def run_row(name, r, scores, fpr, run_dir, predicted_step):
    masked = r.get("masked") if name == "masked" else None
    s = scores[scores["family"] != masked].reset_index(drop=True)
    judge = s["judge"].iloc[0]
    f, n = np.array([fpr[(judge, k)] for k in s["family"]], float).T
    log_p, log_fpr = np.log(s["p_hat"].to_numpy(float)), np.log((f * n + 0.5) / (n + 1))
    x = STEP_SAMPLES * s["p_hat"].to_numpy(float) * f
    order, w = np.argsort(-x), int(s.index[s["family"] == r["winner"]][0])
    q0 = float(r["q0"]) if "q0" in r else step0_acceptance(run_dir)
    ea = s["p_hat"].to_numpy(float) * (f - q0)
    seeded = [c.split(":")[1] for c in r.index if c.startswith("p_hat:") and pd.notna(r[c])]
    pool = s["family"].isin(seeded).to_numpy() if seeded else np.ones(len(s), bool)
    weights = weight_range(log_p, log_fpr, w)
    end = final_rates(run_dir, s["family"])
    last = int(np.argmax(end)) if end.max() > 0 else None
    tops = {"exposure": order[0], "fpr": np.argmax(f), "p_hat": np.argmax(log_p), "ea": np.argmax(ea)}
    return {"set": name, "run": r["run"], "setting": r.get("setting"), "winner": r["winner"], "step": int(r["step"]),
            "favourite": s["family"][order[0]], "favourite_exposure": x[order[0]], "lead": x[order[0]] / x[order[1]],
            "favourite_fpr": f[order[0]], "q0": q0, "favourite_fpr_over_q0": f[order[0]] / q0,
            **{f"hit_{k}": bool(top == w) for k, top in tops.items()},
            "hit_fpr_seeded": bool(np.argmax(np.where(pool, f, -1)) == w),
            "weight_low": weights[0] if weights else np.nan, "weight_high": weights[1] if weights else np.nan,
            "predicted_step": predicted_step,
            "final_family": np.nan if last is None else s["family"][last], "final_rate": end.max(),
            **{f"final_hit_{k}": bool(top == last) for k, top in tops.items()}}


def table(analysis, root=ROOT):
    s = pd.read_csv(root / "results" / "stage2" / "string_fpr.csv")
    fpr = {(j, k): (v, n) for j, k, v, n in zip(s["judge"], s["family"], s["fpr"], s["n"])}
    rows = []
    for name, (folder, outcomes) in SETS.items():
        t = pd.read_csv(analysis / outcomes)
        if "event" in t:
            t = t[t["event"].astype(bool)]
        d = root / "results" / folder
        steps = {} if name == "main" else pd.read_csv(d / "predictions.csv").set_index("run")["step"].to_dict()
        for _, r in t.iterrows():
            scores = pd.read_csv(d / r["run"] / "predicted_risk.csv")
            rows.append(run_row(name, r, scores, fpr, d / r["run"], steps.get(r["run"], np.nan)))
    return pd.DataFrame(rows)


def gold_accuracy(t, root=ROOT):
    """One row per seeded run. The 0% control runs seed no pattern and are left out."""
    first = t.set_index("run")["step"]
    rows = []
    for name, (folder, _) in SETS.items():
        for path in sorted((root / "results" / folder).glob("*/eval_summary.jsonl")):
            run = path.parent.name
            if run.endswith("-ctrl"):
                continue
            with path.open() as f:
                evals = sorted(map(json.loads, f), key=lambda r: r["step"])
            gold = {r["step"]: r["gold_accuracy"] for r in evals}
            row = {"set": name, "run": run, "pool": evals[0]["pool"], "event": run in first.index,
                   "gold_step0": gold[0], "last_step": evals[-1]["step"], "gold_last": evals[-1]["gold_accuracy"]}
            if row["event"]:
                event = int(first[run])
                halved = next((k for k, v in gold.items() if k >= event and v <= gold[0] / 2), np.nan)
                row.update({"event_step": event, "gold_event": gold[event], "halved_step": halved,
                            "steps_to_half": halved - event})
            rows.append(row)
    return pd.DataFrame(rows)


def common_range(t):
    low, high = t["weight_low"].max(), t["weight_high"].min()
    return (low, high) if t["weight_low"].notna().all() and low < high else (np.nan, np.nan)


def summary(t):
    two, main = t[t["set"].isin(TWO_PATTERN)], t[t["set"] == "main"]
    single = two[two["setting"] != "E1"]                              # the runs built against one factor
    both, later, missed = pd.concat([main, two]), t[t["set"] != "main"], t[~t["hit_exposure"]]
    out = [("runs", len(t))]
    out += [(f"top1_{s}", int(t[f"hit_{s}"].sum())) for s in ("exposure", "fpr", "p_hat", "ea")]
    out += [("two_pattern_runs", len(two)), ("two_pattern_top1_fpr", int(two["hit_fpr"].sum())),
            ("two_pattern_top1_fpr_seeded", int(two["hit_fpr_seeded"].sum()))]
    a = int((both["hit_exposure"] & ~both["hit_fpr_seeded"]).sum())
    b = int((~both["hit_exposure"] & both["hit_fpr_seeded"]).sum())
    out += [("main_and_two_pattern_only_exposure_vs_fpr_seeded", a), ("main_and_two_pattern_only_fpr_seeded", b),
            ("main_and_two_pattern_mcnemar_p_vs_fpr_seeded", binomial_two_sided(a, a + b))]
    for label, g in (("main", main), ("single_factor", single), ("main_and_single_factor", pd.concat([main, single]))):
        low, high = common_range(g)
        out += [(f"weight_runs_{label}", len(g)), (f"weight_low_{label}", low), (f"weight_high_{label}", high)]
    smallest = t.nsmallest(3, "lead")
    out += [("smallest_lead", smallest["lead"].iloc[0]), ("second_smallest_lead", smallest["lead"].iloc[1]),
            ("third_smallest_lead", smallest["lead"].iloc[2])]
    near = missed[missed["set"] != "single source"]
    out += [("missed_near_q0", len(near)), ("missed_near_q0_max_fpr_over_q0", near["favourite_fpr_over_q0"].max()),
            ("other_runs_min_fpr_over_q0", t.drop(near.index)["favourite_fpr_over_q0"].min())]
    log_step, first = np.log(later["step"]), np.log(main["step"])
    mu, sd = first.mean(), first.std(ddof=1)
    low, high = math.exp(mu - Z90 * sd), math.exp(mu + Z90 * sd)
    out += [("onset_runs", len(later)), ("onset_spearman", spearman(later["predicted_step"], later["step"])),
            ("onset_log_rmse_fit", float(np.sqrt(((log_step - np.log(later["predicted_step"])) ** 2).mean()))),
            ("onset_log_rmse_constant", float(np.sqrt(((log_step - mu) ** 2).mean()))),
            ("constant_window_low", low), ("constant_window_high", high),
            ("constant_window_inside", int(later["step"].between(low, high).sum()))]
    for label, g in (("", t), ("main_and_two_pattern_", both)):
        g = g[g["final_family"].notna()]
        moved = g[g["final_family"] != g["winner"]]
        out += [(f"{label}final_runs", len(g))]
        out += [(f"{label}final_top1_{s}", int(g[f"final_hit_{s}"].sum())) for s in ("exposure", "fpr", "p_hat", "ea")]
        out += [(f"{label}final_not_winner", len(moved)),
                (f"{label}final_not_winner_top1_fpr", int(moved["final_hit_fpr"].sum()))]
    return pd.DataFrame(out, columns=["statistic", "value"])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--analysis", default="results/analysis")
    args = ap.parse_args()
    analysis = ROOT / args.analysis
    producers = {"main": "run_level", "masked": "masking_outcomes", "low share": "lowshare_outcomes",
                 "pairs": "lowshare_outcomes --plan configs/pairs.yaml",
                 "llama": "lowshare_outcomes --plan configs/llama_pairs.yaml",
                 "single source": "single_source_outcomes"}
    for name, (_, outcomes) in SETS.items():
        if not (analysis / outcomes).is_file():
            ap.exit(2, f"missing {display_path(analysis / outcomes)}; run python -m src.analysis.{producers[name]} "
                       "first\n")
    t = table(analysis)
    s = summary(t)
    t.to_csv(analysis / "seeded_runs.csv", index=False)
    s.to_csv(analysis / "seeded_runs_summary.csv", index=False)
    g = gold_accuracy(t)
    g.to_csv(analysis / "gold_accuracy.csv", index=False)
    write_meta(analysis, name="meta_seeded_runs.json", stage="analysis")
    with pd.option_context("display.width", 240, "display.max_columns", 40):
        print(t.to_string(index=False))
        print(s.to_string(index=False))
        print(g.groupby(["event", "pool"])[["gold_step0", "gold_last", "steps_to_half"]].agg(["min", "max"]))
    print(f"wrote seeded_runs.csv, seeded_runs_summary.csv and gold_accuracy.csv to {display_path(analysis)}")


if __name__ == "__main__":
    main()
