from pathlib import Path

import pytest

from support_copilot.config import load_config
from support_copilot.data import PH_RE, load_support, normalise
from support_copilot.features import make_splits


@pytest.fixture(scope="module")
def bitext_data():
    project = Path(__file__).resolve().parents[1]
    config = load_config(project / "config" / "config.yaml")
    data_dir = project / config["data_dir"]
    cache = data_dir / "processed" / "15_bitext_support.parquet"
    raw_csv = data_dir / "raw" / "bitext_support" / config["csv_file"]
    if not (cache.is_file() or raw_csv.is_file()):
        pytest.skip("Bitext data is missing. Run support-train to prepare it locally.")

    config["data_dir"] = data_dir
    return load_support(config), config


def test_repeated_questions_and_evaluation_overlap(bitext_data):
    data, config = bitext_data
    exact_duplicates = data["question"].duplicated().sum()
    normalised = data["question"].map(normalise)
    normalised_duplicates = normalised.duplicated().sum()

    assert exact_duplicates == 2_238
    assert normalised_duplicates == 2_800
    assert normalised.equals(data["norm"]), "Cached keys differ from the current normalisation."

    splits, removed = make_splits(data, config)
    assert removed == {"seen_test": 323, "validation": 82, "test": 90}
    training_questions = set(normalised.loc[splits["train"]])
    for name in removed:
        overlap = training_questions.intersection(normalised.loc[splits[name]])
        assert not overlap, f"{name} shares {len(overlap)} question keys with training."


def test_question_placeholder_count(bitext_data):
    data, _ = bitext_data
    with_placeholder = data["question"].map(lambda question: PH_RE.search(question) is not None)

    assert len(data) == 26_872
    assert with_placeholder.sum() == 6_672


def test_refund_policy_time_variation(bitext_data):
    data, _ = bitext_data
    answers = data.loc[data["intent"].eq("check_refund_policy"), "answer"]
    times = answers.str.findall(r"(\d+(?:\s*(?:-|to|–)\s*\d+)?)\s+business days")
    distinct_times = {time for answer_times in times for time in answer_times}

    assert len(answers) == 997
    assert times.map(bool).sum() == 25
    assert len(distinct_times) == 15


def test_normalised_questions_have_consistent_intent_labels(bitext_data):
    data, _ = bitext_data
    intent_counts = data.groupby("norm")["intent"].nunique(dropna=False)
    conflicting_groups = intent_counts.gt(1).sum()

    assert len(intent_counts) == 24_072
    assert conflicting_groups == 0, f"{conflicting_groups} question groups have conflicting intents."
