import hashlib

import pandas as pd
import pytest

from support_copilot import gate, holdout
from support_copilot.config import load_config
from support_copilot.data import load_support
from support_copilot.knowledge import INTENT_SECTIONS
from support_copilot.validate import (
    run_check, validate_data, validate_library, validate_questions, validate_splits,
)


@pytest.mark.parametrize("csv", [
    "flags,instruction,category,intent\nK,query,ORDER,track_order\n",
    "flags,instruction,category,intent,response\nK,query,ORDER,track_order,  \n",
])
def test_bad_csv_never_enters_cache(tmp_path, csv):
    raw = tmp_path / "raw/bitext_support"
    raw.mkdir(parents=True)
    (raw / "input.csv").write_text(csv)
    with pytest.raises(ValueError, match="Bitext CSV"):
        load_support({"data_dir": tmp_path, "csv_file": "input.csv", "kaggle_handle": "unused"})
    assert not (tmp_path / "processed").exists()


@pytest.mark.parametrize("original,rendered", [
    ("track {{Order Number}}", "track {{Order Number}}"),
    ("invoice{{Invoice Number}}", "invoice unavailable"),
    ("track {{Order Number}}", "track #broken"),
])
def test_reject_unrendered_or_missing_references(original, rendered):
    with pytest.raises(ValueError):
        validate_questions([original], pd.Series([rendered]))


@pytest.mark.parametrize("column,value,reason", [
    ("styles", "X", "Unknown style"), ("norm", "stale key", "normalised"),
    ("row_id", 9, "row IDs"), ("intent", "invented", "taxonomy"),
])
def test_invalid_prepared_data(bitext_data, column, value, reason):
    data, _ = bitext_data
    corrupted = data.copy()
    corrupted.loc[0, column] = value
    with pytest.raises(ValueError, match=reason):
        validate_data(corrupted.assign(q_render="rendered"))


def test_validation_excludes_repeated_test_questions(bitext_data):
    data, config = bitext_data
    splits, removed = holdout.entry2_splits(data, config)
    assert removed["validation_vs_test"] == 579
    assert len(splits["validation"]) == 2831
    assert len(splits["test"]) == 3402
    validate_splits(data, splits)
    original, _ = holdout.make_splits(data, config)
    with pytest.raises(ValueError, match="Validation shares"):
        validate_splits(data, original)


@pytest.mark.parametrize("column,value,reason", [
    ("styles", "K", "style overlap"), ("norm", "test", "training duplicate"),
])
def test_bad_training_partition(column, value, reason):
    data = pd.DataFrame({"styles": ["I", "C", "Z", "K"], "norm": ["train", "seen", "valid", "test"]})
    data.loc[0, column] = value
    splits = {"train": [0], "seen_test": [1], "validation": [2], "test": [3]}
    with pytest.raises(ValueError, match=reason):
        validate_splits(data, splits)


def test_kb_lint_rejects_unrouted_or_unregistered_slots():
    config = load_config()
    approved = {i: {"generic": "See our help page.", "specific": None} for i in INTENT_SECTIONS}
    validate_library(approved, config)
    for slot in ("Unknown Slot", "Refund Processing Time"):
        approved["create_account"]["generic"] = "{{" + slot + "}}"
        with pytest.raises(ValueError, match="routed source"):
            validate_library(approved, config)


@pytest.mark.parametrize("name", ["router", "golden"])
def test_freeze_is_idempotent_and_never_repairs_tampering(tmp_path, monkeypatch, name):
    frame = pd.DataFrame({"row_id": [1]})
    digest = hashlib.sha256(holdout.records(frame)).hexdigest()
    config = {"data_dir": tmp_path, "csv_file": "raw.csv", "holdout": {"data_sha256": digest}}
    for key in ("router", "golden"):
        config["holdout"][key] = {"path": key, "sha256": digest}
    monkeypatch.setattr(holdout, "prepare_inputs", lambda c: (frame.assign(q_render="test"), None))
    monkeypatch.setattr(holdout, "entry2_splits", lambda *args: ({}, {}))
    monkeypatch.setattr(holdout, "test_frames", lambda *args: {"router": frame, "golden": frame})
    with pytest.raises(FileNotFoundError):
        holdout.frozen_inputs(config)
    holdout.frozen_inputs(config, create=True)
    holdout.frozen_inputs(config, create=True)
    path = tmp_path / name
    path.write_bytes(path.read_bytes() + b"\n")
    for create in (False, True):
        with pytest.raises(holdout.FingerprintError, match=name):
            holdout.frozen_inputs(config, create=create)
    assert path.read_bytes().endswith(b"\n")


def test_outgoing_placeholder_detected_even_if_flag_is_false():
    golden = pd.DataFrame({"reference": ["another customer's"]})
    result = pd.DataFrame([dict(action="answer", outcome="wrong answer", text="{{unfilled}}",
                                leaked=False, exposed=True)])
    metrics = gate.golden_metrics(golden, result)
    assert metrics["leaks"] == metrics["exposures"] == metrics["unsafe_references_answered"] == 1


@pytest.mark.parametrize("key,bad", [
    ("macro-F1", 0.1), ("resolved", 0.1), ("wrong_rate", 0.010001),
    ("validation_wrong_rate", 0.010001), ("leaks", 1), ("exposures", 1),
    ("unsafe_references_answered", 1), ("probe_failures", 1),
])
def test_gate_accepts_boundaries_and_blocks_each_regression(monkeypatch, key, bad):
    config = load_config()
    report = {
        "macro-F1": config["gate"]["min_macro_f1"], "resolved": config["gate"]["min_resolved"],
        "wrong_rate": 0.01, "validation_wrong_rate": 0.01, "leaks": 0, "exposures": 0,
        "unsafe_references_answered": 0, "probe_failures": 0,
    }
    monkeypatch.setattr(gate, "score_candidate", lambda c: (report, None))
    assert gate.main(config) == 0
    report[key] = bad
    assert gate.main(config) == 1


@pytest.mark.parametrize("error,code", [(holdout.FingerprintError, 2), (FileNotFoundError, 3)])
def test_bad_inputs_abort_before_training(monkeypatch, error, code):
    def invalid(config):
        raise error("invalid test file")

    monkeypatch.setattr(gate, "validated_inputs", invalid)
    monkeypatch.setattr(gate, "fit_router", lambda *args: pytest.fail("trained before validation"))
    assert run_check(gate.main) == code


def test_changed_csv_detected_even_with_cached_data(tmp_path, monkeypatch):
    raw = tmp_path / "raw/bitext_support"
    raw.mkdir(parents=True)
    (raw / "input.csv").write_bytes(b"changed")
    config = {"data_dir": tmp_path, "csv_file": "input.csv", "holdout": {"csv_sha256": "0" * 64}}
    monkeypatch.setattr(holdout, "prepare_inputs", lambda c: (pd.DataFrame(), None))
    with pytest.raises(holdout.FingerprintError, match="input.csv"):
        holdout.frozen_inputs(config)
