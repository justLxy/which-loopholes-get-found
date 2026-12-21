"""Statistics over all seeded runs with an event (src/analysis/seeded_runs.py)."""

import math

import numpy as np
import pandas as pd
import pytest

from src.analysis.seeded_runs import summary, table, weight_range
from src.paths import ROOT

ANALYSIS = ROOT / "results" / "analysis"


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
