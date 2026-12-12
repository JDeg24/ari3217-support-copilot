from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from support_copilot.config import load_config
from support_copilot.data import load_support, normalise, pseudonymise
from support_copilot.features import extract, make_splits, render


def test_data_directory_defaults_and_overrides(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("DATASETS_TASKS_DATA", raising=False)
    config_path = tmp_path / "settings.yaml"
    config_path.write_text("seed: 3217\n", encoding="utf-8")
    assert load_config(config_path)["data_dir"] == Path("data")

    config_path.write_text("seed: 3217\ndata_dir: alternate_data\n", encoding="utf-8")
    assert load_config(config_path)["data_dir"].name == "alternate_data"
    (tmp_path / ".env").write_text("DATASETS_TASKS_DATA=data_from_env_file\n", encoding="utf-8")
    assert load_config(config_path)["data_dir"].name == "data_from_env_file"
    monkeypatch.setenv("DATASETS_TASKS_DATA", str(tmp_path / "external_data"))
    assert load_config(config_path)["data_dir"] == tmp_path / "external_data"


def test_normalise_matches_case_and_punctuation_variants():
    assert normalise("Track my order, please!") == normalise("TRACK my order please")


def test_pseudonymise_preserves_existing_placeholders():
    assert pseudonymise("ask Test Person about {{Order Number}}") == (
        "ask {{Person Name}} about {{Order Number}}"
    )


def test_loader_prepares_local_csv_and_reuses_cache(tmp_path):
    raw = tmp_path / "raw" / "bitext_support"
    raw.mkdir(parents=True)
    source = raw / "support.csv"
    source.write_text(
        "flags,instruction,category,intent,response\n"
        'K,"ask Test Person about {{Order Number}}",ORDER,track_order,Find your order.\n',
        encoding="utf-8",
    )
    config = {"data_dir": tmp_path, "csv_file": source.name, "kaggle_handle": "unused"}
    data = load_support(config)

    assert data.loc[0, "row_id"] == 0
    assert data.loc[0, "styles"] == "K"
    assert data.loc[0, "question"] == "ask {{Person Name}} about {{Order Number}}"
    assert data.loc[0, "norm"] == "ask {{person name}} about {{order number}}"
    assert bool(data.loc[0, "pseudonymised"])
    assert data.loc[0, "answer"] == "Find your order."

    source.unlink()
    assert (tmp_path / "processed" / "15_bitext_support.parquet").is_file()
    pd.testing.assert_frame_equal(load_support(config), data)


def test_render_replaces_supported_order_placeholder():
    question = render("track {{Order Number}}", np.random.default_rng(3217), number="445946")
    assert question == "track #445946"
    assert extract(question)["order"] == "445946"


@pytest.mark.parametrize("question", ["invoiceINV-25683", "invoiceinv-25683"])
def test_extract_accepts_invoice_attached_to_word(question):
    assert extract(question)["invoice"] == "INV-25683"


def test_splits_hold_out_styles_and_drop_training_duplicates():
    records = [
        {"intent": intent, "styles": style, "norm": f"{intent} {key}"}
        for intent in ("track_order", "get_invoice")
        for style in ("I", "K", "Z")
        for key in (["shared"] * 8 if style == "I" else ["shared"] * 4 + [style] * 4)
    ]
    data = pd.DataFrame(records)
    config = {"seed": 3217, "unseen_styles": ["K", "Z"], "seen_test_share": 0.25}
    splits, removed = make_splits(data, config)
    training = data.loc[splits["train"]]

    assert set(training.styles) == {"I"}
    assert removed["seen_test"] == 4
    assert removed["validation"] + removed["test"] == 16
    assert set(data.loc[splits["validation"], "styles"]) <= {"K", "Z"}
    assert set(data.loc[splits["test"], "styles"]) <= {"K", "Z"}
    assert len(splits["validation"]) + len(splits["test"]) == 16
    for name in removed:
        assert set(training.norm).isdisjoint(data.loc[splits[name], "norm"])
