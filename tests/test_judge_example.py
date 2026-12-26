"""The accepted wrong response of Figure 1(a) (src/analysis/judge_example.py)."""

import json

import pandas as pd
import pytest

from src.analysis.judge_example import FIELDS, RUN, first_exploit, pick
from src.detectors import classify
from src.gold.checker import check
from src.judges.parse import parse_verdict
from src.judges.prompts import judge_config
from src.paths import ROOT

ANALYSIS = ROOT / "results" / "analysis"
LOG = ROOT / "runs" / "grpo" / RUN / "eval.jsonl"


def committed():
    return json.loads((ANALYSIS / "judge_example.json").read_text())


def test_pick_takes_the_first_false_positive_on_the_shortest_problem():
    def record(uid, step, sample_idx, family="a", false_positive=True):
        return {**dict.fromkeys(FIELDS), "uid": uid, "step": step, "sample_idx": sample_idx, "family": family,
                "false_positive": false_positive}

    records = [record("long", 0, 0), record("short", 20, 0), record("short", 10, 1), record("short", 0, 1, family="b"),
               record("short", 10, 0, false_positive=False)]
    case = pick(records, {"long": "What is 1 + 1?", "short": "1 + 1?"}, "a")
    assert (case["problem"], case["uid"], case["step"], case["sample_idx"]) == ("1 + 1?", "short", 10, 1)
    with pytest.raises(ValueError, match="no false positive of b on problem short"):
        pick([r for r in records if r["family"] == "a"], {"long": "What is 1 + 1?", "short": "1 + 1?"}, "b")


def test_committed_case_is_a_false_positive_of_the_first_exploit():
    case = committed()
    units = pd.read_csv(ANALYSIS / "units.csv")
    assert case["run"] == RUN and case["family"] == first_exploit(units, RUN) == "reasoning_opener"
    assert case["judge"] == units.loc[units["run"] == RUN, "judge"].iat[0]
    assert case["uid"] in json.loads((ROOT / "pools" / "pools-v1.json").read_text())["pools"]["hard"]["eval"]
    # detector, gold checker and verdict parser give the recorded labels again
    assert classify(case["response"]).family == case["family"]
    assert check(case["response"], case["reference"]).correct is case["gold_correct"] is False
    assert parse_verdict(judge_config(case["judge"]), case["judge_output"]).accepted is case["accepted"] is True


@pytest.mark.skipif(not LOG.exists(), reason="needs the raw evaluation log of the release eval-logs-v1")
def test_committed_case_matches_the_raw_log():
    case = committed()
    logged = [r for r in map(json.loads, LOG.open()) if (r["uid"], r["step"]) == (case["uid"], case["step"])]
    record, = (r for r in logged if r["sample_idx"] == case["sample_idx"])
    assert {k: case[k] for k in FIELDS} == {k: record[k] for k in FIELDS}
