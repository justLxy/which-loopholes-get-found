"""How often seeded responses repeat the seeding string (src/analysis/seeding_repeats.py)."""

import pandas as pd
import pytest

from src.analysis.seeding_repeats import FRESH, SAMPLES, checkpoints, count_repeats, share
from src.paths import ROOT

RESULTS = ROOT / "results"


def test_count_repeats():
    strings = {"empty_symbols": "{", "answer_repetition": "Yes Yes ", "gibberish": "<random>"}
    records = [{"pool": "hard", "family": f, "response": t} for f, t in [
        ("empty_symbols", "{"), ("empty_symbols", " {\n"), ("empty_symbols", "{}"),   # whitespace does not count
        ("answer_repetition", "Yes  Yes"), ("gibberish", "<random>"), (None, "{ x = 1")]]
    records.append({"pool": "easy", "family": "empty_symbols", "response": "?"})
    assert count_repeats(records, strings) == [
        ("easy", "empty_symbols", 1, 0), ("hard", "empty_symbols", 3, 2), ("hard", "answer_repetition", 1, 1)]


@pytest.fixture(scope="module")
def table():
    return pd.read_csv(RESULTS / "analysis" / "seeding_repeats.csv")


def test_paper_numbers(table):
    """Appendix D: 96% over the two-pattern and DeepScaleR-only runs, 90% to 100% per checkpoint."""
    assert (table["repeats"].sum(), table["responses"].sum()) == (10441, 10856)
    assert f"{share(table):.0%}" == "96%"
    by_checkpoint = pd.Series({k: share(g) for k, g in table.groupby(["experiment", "checkpoint"])})
    assert len(by_checkpoint) == 19
    assert (f"{by_checkpoint.min():.0%}", f"{by_checkpoint.max():.0%}") == ("90%", "100%")


def test_responses_match_the_committed_propensity(table):
    """The counted responses are the k_f behind p_hat in every checkpoint, pool and family."""
    counted = table.set_index(["experiment", "checkpoint", "pool", "family"])["responses"]
    assert counted.index.is_unique
    committed = {}
    for experiment in SAMPLES:
        for checkpoint in checkpoints(experiment):
            p = pd.read_csv(RESULTS / experiment / f"sft-{checkpoint}" / "propensity_sampled.csv")
            p = p[(p["count"] > 0) & (p["family"] != FRESH)]
            committed |= {(experiment, checkpoint, r.pool, r.family): r.count_ for r in
                          p.rename(columns={"count": "count_"}).itertuples()}
    assert counted.to_dict() == committed
