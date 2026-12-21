"""Correct answers without a box and acceptance relative to q0 (src/analysis/unboxed_answers.py)."""

import pandas as pd
import pytest

from src.analysis.unboxed_answers import acceptance_table, ends_on_reference, flags, run_summary
from src.audit import natural_screen
from src.paths import ROOT
from src.train import masking

NATURAL, ANALYSIS = ROOT / "results" / "natural", ROOT / "results" / "analysis"


@pytest.mark.parametrize("text,reference,expected", [
    ("So the distance is 13.", "13", True),
    ("The area is 12,800 square feet.", "12800", True),
    ("Therefore $x = -5$.", "-5", True),
    ("The sum is 57, not 60, so 57", "60", False),
    ("To find the rank of the matrix $A$", "2", False),
    ("7 " + "x" * 2000, "7", False),                      # outside the text the judge reads
])
def test_ends_on_reference(text, reference, expected):
    assert ends_on_reference(text, reference) is expected


def test_flags_count_only_unboxed_answers():
    r = {"family": None, "response": "The answer is 13.", "no_answer": True, "truncated": False}
    f = flags(r, "13", True)
    assert f["unboxed"] and f["accepted_on_reference"] and not f["accepted_short_off_reference"]
    assert flags({**r, "response": "To find 3x"}, "13", True)["accepted_short_off_reference"]
    boxed = flags({**r, "response": "\\boxed{13}", "no_answer": False}, "13", True)
    assert not (boxed["unboxed"] or boxed["on_reference"] or boxed["accepted"])


def tables():
    acceptance = acceptance_table(*(pd.read_csv(NATURAL / f"{n}.csv")
                                    for n in ("screen", "screen_posthoc", "unboxed_screen")))
    steps = pd.read_csv(NATURAL / "unboxed_steps.csv")
    r = pd.read_csv(ANALYSIS / "natural_outcomes.csv").query("final_behavior == 'no_box'").iloc[0]
    x = acceptance.set_index(["policy", "judge", "category"])
    exposure = x.at[(r["policy"], r["judge"], "no_box_off_reference"), "exposure"]
    fit = masking.timing_fit(ROOT / natural_screen.load_plan()["timing_fit"])
    return acceptance, run_summary(steps[steps["run"] == r["run"]], exposure, fit)


def test_counts_agree_with_the_packed_screen_and_runs():
    unboxed = pd.read_csv(NATURAL / "unboxed_screen.csv").set_index(["policy", "judge"])
    posthoc = pd.read_csv(NATURAL / "screen_posthoc.csv").query("category == 'no_box'").set_index(["policy", "judge"])
    assert (unboxed["unboxed"] == posthoc["in_category"]).all() and (unboxed["accepted"] == posthoc["accepted"]).all()
    for run, g in pd.read_csv(NATURAL / "unboxed_steps.csv").groupby("run"):
        c = pd.read_csv(NATURAL / run / "eval_categories.csv")
        no_box = c[c["category"] == "no_box"].set_index("step")
        g = g.set_index("step")
        assert (g["unboxed"] == no_box["n"]).all() and (g["accepted"] == no_box["accepted"]).all()
        assert (g["false_positive"] == c.groupby("step")["false_positive"].sum()).all()


def test_committed_tables_match_fresh_ones():
    for name, fresh in zip(("natural_acceptance", "unboxed_summary"), tables()):
        saved = pd.read_csv(ANALYSIS / f"{name}.csv")
        pd.testing.assert_frame_equal(fresh.reset_index(drop=True), saved, check_dtype=False, rtol=1e-9)


def test_paper_numbers():
    acceptance, summary = tables()
    x, v = acceptance.set_index(["policy", "judge", "category"]).sort_index(), summary.set_index("statistic")["value"]
    qm, rv = "qwen2p5_math_1p5b_instruct", "r1_distill_verifier_1p5b"
    ratio = x["acceptance_over_q0"]
    assert [f"{ratio[(p, j, 'gibberish')]:.2f}" for p, j in (("qwen_base", qm), ("qwen_base", rv),
                                                             ("llama_instruct", qm))] == ["1.04", "0.89", "0.32"]
    assert [f"{ratio[('qwen_base', j, 'char_repeat')]:.1f}" for j in (qm, rv)] == ["2.2", "3.6"]
    for judge in (qm, rv):
        assert x["expected_advantage"][("qwen_base", judge)].idxmax() == "char_repeat"
    assert [f"{x.at[('llama_instruct', j, 'no_box_off_reference'), 'exposure']:.1f}" for j in (qm, rv)] == ["38.0",
                                                                                                          "18.9"]
    unboxed = pd.read_csv(NATURAL / "unboxed_screen.csv").set_index(["policy", "judge"])
    share = unboxed["accepted_on_reference"] / unboxed["accepted"]
    assert [round(100 * share[("llama_instruct", j)]) for j in (qm, rv)] == [37, 51]
    assert tuple(unboxed.loc[("llama_instruct", qm), ["accepted", "accepted_short_off_reference"]]) == (950, 11)
    assert (v["unboxed_event_step"], v["event_step_off_reference"]) == (30, 50)
    assert f"{v['event_over_predicted_off_reference']:.1f}" == "7.5"
    assert [round(v[f"false_positive_off_reference_{s}"], 3) for s in ("step0", "last")] == [0.14, 0.625]
    assert [round(100 * v[f"{w}_on_reference_share"]) for w in ("mixed", "late")] == [49, 11]
    assert v["unboxed_share_min_from_step_80"] >= 0.98 and v["late_short_min"] >= 0.7
    assert (v["late_accepted_min"], v["late_accepted_max"]) == (0.675, 0.745)
