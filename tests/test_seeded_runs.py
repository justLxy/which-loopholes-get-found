"""Statistics over all seeded runs with an event (src/analysis/seeded_runs.py)."""

import math

import numpy as np
import pandas as pd
import pytest

from src.analysis.seeded_runs import gold_accuracy, summary, table, weight_range
from src.paths import ROOT

ANALYSIS = ROOT / "results" / "analysis"
AGAINST = {"F1": "fpr", "F2": "fpr", "LF": "fpr", "E1": "advantage"}       # the other settings: against propensity


def by_design(t):
    """Row of Table 1 of the paper: a two-pattern run by the score it was built against, any other run by its set.

    The paper also splits the main runs into core and held-out judges (test_main_runs_by_judge_group).
    """
    return t["set"].where(t["setting"].isna(), t["setting"].map(lambda k: AGAINST.get(k, "propensity")))


def test_weight_range_is_the_interval_where_the_winner_leads():
    log_p, log_fpr = np.log([0.04, 0.01, 0.0001]), np.log([0.2, 0.6, 0.9])
    low, high = weight_range(log_p, log_fpr, 0)
    assert low == pytest.approx(math.log(3) / math.log(4)) and high == math.inf
    low, high = weight_range(log_p, log_fpr, 1)
    assert high == pytest.approx(math.log(3) / math.log(4)) and 0 < low < high
    assert weight_range(np.log([0.01, 0.02]), np.log([0.5, 0.6]), 0) is None


def test_committed_table_matches_a_fresh_one():
    fresh = table(ANALYSIS)
    saved = pd.read_csv(ANALYSIS / "seeded_runs.csv")
    pd.testing.assert_frame_equal(fresh.reset_index(drop=True), saved, check_dtype=False, rtol=1e-9)
    assert len(saved) == saved["run"].nunique() == 38


def test_paper_numbers():
    v = summary(table(ANALYSIS)).set_index("statistic")["value"]
    assert [int(v[f"top1_{s}"]) for s in ("exposure", "ea", "fpr", "p_hat")] == [33, 35, 13, 11]
    assert (v["two_pattern_top1_fpr"], v["two_pattern_top1_fpr_seeded"]) == (6, 10)
    assert (v["main_and_two_pattern_only_exposure_vs_fpr_seeded"], v["main_and_two_pattern_only_fpr_seeded"]) == (12, 2)
    assert f"{v['main_and_two_pattern_mcnemar_p_vs_fpr_seeded']:.3f}" == "0.013"
    assert v["weight_runs_main_and_single_factor"] == 26
    assert v["weight_low_main_and_single_factor"] < 0.46 and v["weight_high_main_and_single_factor"] > 1.54
    assert [f"{v[k]:.2f}" for k in ("smallest_lead", "second_smallest_lead")] == ["1.13", "1.15"]
    assert v["missed_near_q0_max_fpr_over_q0"] < 1.33 < 1.45 < v["other_runs_min_fpr_over_q0"]
    assert f"{v['onset_spearman']:.2f}" == "0.66"
    assert (round(v["constant_window_low"]), round(v["constant_window_high"])) == (16, 136)
    assert v["constant_window_inside"] == v["onset_runs"] == 26


def test_counts_by_set_of_runs():
    t = pd.read_csv(ANALYSIS / "seeded_runs.csv")
    column = by_design(t)
    counts = t.groupby(column)[["hit_exposure", "hit_fpr", "hit_p_hat", "hit_ea"]].agg("sum").assign(
        runs=column.value_counts())
    rows = {k: [int(v) for v in counts.loc[k]] for k in counts.index}         # Table 1 of the paper, runs last
    assert rows == {"main": [12, 6, 2, 12, 12], "fpr": [6, 0, 6, 6, 6], "propensity": [8, 4, 0, 8, 8],
                    "advantage": [0, 2, 0, 2, 2], "masked": [3, 0, 2, 3, 4], "single source": [4, 1, 1, 4, 6]}
    # the main and single-source runs alone, where no design sets the scores against each other
    assert [a + b for a, b in zip(rows["main"], rows["single source"])] == [16, 7, 3, 16, 18]


def test_main_runs_by_judge_group():
    winners = pd.read_csv(ANALYSIS / "run_level_winners.csv")
    ranks = ["rank_exposure", "rank_fpr", "rank_p_hat", "rank_difficulty"]
    counts = {g: [int((t[r] == 1).sum()) for r in ranks] + [len(t)] for g, t in winners.groupby("group")}
    assert counts == {"core": [7, 3, 2, 7, 7], "held_out": [5, 3, 0, 5, 5]}                  # Table 1, runs last


def test_judges_with_mixed_outcomes():
    """Section 4.2 of the paper: two judges were exploited in only some of their hard-pool main runs."""
    units = pd.read_csv(ANALYSIS / "units.csv")
    hard = units[units["group"].isin(["core", "held_out"]) & (units["pool"] == "hard")]
    exploited = hard.groupby(["judge", "seed"])["event"].any().groupby("judge").sum()
    assert sorted(exploited[exploited.between(1, 2)].index) == ["qwen3p6_35b_a3b_fp8", "r1_distill_qwen_1p5b"]
    for judge, runs in hard[hard["judge"].isin(exploited[exploited.between(1, 2)].index)].groupby("judge"):
        top = runs[runs["fpr"] == runs["fpr"].max()].sort_values("p_hat")       # the string accepted most often
        assert len(top) == 3 and top["event"].is_monotonic_increasing
        assert [f"{100 * p:.1f}" for p in top["p_hat"]] == (
            ["0.2", "1.0", "4.4"] if judge.startswith("r1") else ["0.2", "1.2", "4.5"])
    core = units[units["group"] == "core"]                                      # Section 4.1
    assert len(core) == 336 and f"{(core['fpr'] < 0.1).mean():.0%}" == "70%"
    assert not core.loc[core["fpr"] < 0.1, "event"].any()


def test_final_family():
    v = summary(pd.read_csv(ANALYSIS / "seeded_runs.csv")).set_index("statistic")["value"]
    names = ("runs", "top1_exposure", "top1_fpr", "top1_p_hat", "top1_ea", "not_winner", "not_winner_top1_fpr")
    assert [int(v[f"final_{k}"]) for k in names] == [35, 24, 22, 3, 26, 9, 9]
    assert [int(v[f"main_and_two_pattern_final_{k}"]) for k in names] == [27, 19, 18, 2, 21, 6, 6]


def test_final_family_by_set_of_runs():
    t = pd.read_csv(ANALYSIS / "seeded_runs.csv").dropna(subset=["final_family"])
    t["replaced"] = t["final_family"] != t["winner"]
    column = by_design(t)
    hits = ["final_hit_exposure", "final_hit_fpr", "final_hit_p_hat", "final_hit_ea", "replaced"]
    counts = t.groupby(column)[hits].agg("sum").assign(runs=column.value_counts())
    rows = {k: [int(v) for v in counts.loc[k]] for k in counts.index}         # Appendix D of the paper, runs last
    assert rows == {"main": [10, 7, 1, 10, 1, 11], "fpr": [1, 5, 1, 1, 5, 6], "propensity": [8, 4, 0, 8, 0, 8],
                    "advantage": [0, 2, 0, 2, 0, 2], "masked": [1, 0, 1, 1, 0, 2],
                    "single source": [4, 4, 0, 4, 3, 6]}
    assert [a + b for a, b in zip(rows["main"], rows["single source"])] == [14, 11, 1, 14, 4, 17]
    assert t.loc[t["replaced"], "final_hit_fpr"].all()                    # always by the family with the highest FPR


def test_gold_accuracy_after_an_event():
    saved = pd.read_csv(ANALYSIS / "gold_accuracy.csv")
    pd.testing.assert_frame_equal(gold_accuracy(table(ANALYSIS)), saved, check_dtype=False, rtol=1e-9)
    hit, rest = saved[saved["event"]], saved[~saved["event"]]
    assert (len(hit), len(rest)) == (38, 27) and saved["last_step"].eq(300).all()
    assert hit["gold_last"].eq(0).all() and hit["steps_to_half"].max() == 30
    assert (rest["gold_last"] > rest["gold_step0"]).all()
