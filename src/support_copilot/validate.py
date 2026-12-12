"""Entry 2 checks for the Bitext data, splits and approved answer library."""
import sys

import pandas as pd

from .config import load_config
from .data import PH_RE, normalise, slot_set
from .features import extract
from .holdout import FingerprintError, frozen_inputs
from .knowledge import CONVERSATION_SLOTS, HANDBOOK, INTENT_SECTIONS, build_answer_library


def require(condition, message):
    if not condition:
        raise ValueError(message)


def validate_data(data):
    fields = {"question", "answer", "category", "styles", "intent", "norm", "q_render"}
    require(set(data) == fields | {"row_id", "pseudonymised"}, "Unexpected prepared schema")
    require(len(data) == 26872 and not data.isna().any().any(), "Expected 26,872 complete rows")
    require(pd.api.types.is_bool_dtype(data.pseudonymised), "Invalid pseudonymisation flag")
    require(data.index.equals(pd.RangeIndex(len(data))) and data.row_id.eq(data.index).all(),
            "Invalid source row IDs")
    for field in fields:
        require(data[field].str.strip().str.len().gt(0).all(), f"Empty {field}")
    require(data.styles.str.fullmatch("[BCEIKLMNPQSVWZ]+").all(), "Unknown style")
    require(set(data.intent) == set(INTENT_SECTIONS), "Intent taxonomy mismatch")
    require(data.intent.value_counts().between(950, 1000).all(), "Unexpected intent counts")
    require(data.category.nunique() == 11 and data.groupby("intent").category.nunique().eq(1).all(),
            "Inconsistent intent categories")
    require(data.question.map(normalise).equals(data.norm), "Incorrect normalised keys")
    require(data.groupby("norm").intent.nunique().eq(1).all(), "Conflicting intent labels")
    validate_questions(data.question, data.q_render)


def validate_questions(original, rendered):
    require(not rendered.str.contains("{{", regex=False).any(), "Unfilled router question")
    for raw, text in zip(original, rendered, strict=True):
        slots = slot_set(raw)
        for kind in ("order", "invoice"):
            if f"{kind} number" in slots:
                require(extract(text)[kind], f"Missing {kind} reference")


def validate_splits(data, splits):
    train = data.loc[splits["train"]]
    used = set()
    for name in ("train", "seen_test", "validation", "test"):
        rows = data.loc[splits[name]]
        require(len(rows) and rows.index.is_unique and used.isdisjoint(rows.index),
                f"{name}: missing or repeated row IDs")
        used.update(rows.index)
        unseen = rows.styles.str.contains("[KZ]")
        require(unseen.eq(name in {"validation", "test"}).all(), f"{name}: style overlap")
        if name != "train":
            require(not rows.norm.isin(train.norm).any(), f"{name}: training duplicate")
    validation = data.loc[splits["validation"]]
    require(not validation.norm.isin(data.loc[splits["test"], "norm"]).any(),
            "Validation shares normalised questions with test")


def validate_library(approved, config):
    require(set(approved) == set(INTENT_SECTIONS), "Missing approved intent")
    groups = [intent for group in config["answer_groups"] for intent in group]
    require(len(groups) == len(set(groups)) and set(groups) <= approved.keys(), "Invalid answer groups")
    require(set(config["handover_intents"]) == {"complaint", "contact_human_agent"},
            "Missing or unexpected policy intent")
    for intent, variants in approved.items():
        sections = INTENT_SECTIONS[intent] + ["contact"]
        require(set(sections) <= HANDBOOK.keys(), f"{intent}: missing handbook section")
        available = CONVERSATION_SLOTS | {key for s in sections for key in HANDBOOK[s]["slots"]}
        require(variants.get("generic"), f"{intent}: missing generic answer")
        for kind, answer in variants.items():
            if answer is None:
                continue
            slots = slot_set(answer)
            require(slots <= available, f"{intent}: slot without a routed source")
            require("{{" not in PH_RE.sub("", answer), f"{intent}: malformed placeholder")
            require(bool(slots & CONVERSATION_SLOTS) == (kind == "specific"),
                    f"{intent}: incorrect answer variant")


def validated_inputs(config):
    data, systems, splits, _, frames = frozen_inputs(config)
    validate_data(data)
    validate_splits(data, splits)
    golden = frames["golden"]
    require(golden.row_id.is_unique and golden.row_id.isin(splits["test"]).all(),
            "Golden conversations must come from the frozen test")
    validate_questions(data.loc[golden.row_id, "question"], golden.question)
    approved = build_answer_library(data, splits["train"])
    validate_library(approved, config)
    return data, systems, splits, frames, approved


def run_check(check):
    try:
        return check(load_config())
    except FingerprintError as error:
        print(error, file=sys.stderr)
        return 2
    except FileNotFoundError as error:
        print(error, file=sys.stderr)
        return 3
    except (ValueError, KeyError) as error:
        print(f"Invalid input: {error}", file=sys.stderr)
        return 1


def main(config):
    data, _, splits, frames, approved = validated_inputs(config)
    print(f"Validated {len(data)} rows, {len(approved)} intents, approved slots and references.")
    print("Verified data, router and golden SHA-256. Split sizes:",
          {name: len(rows) for name, rows in splits.items()}, "golden:", len(frames["golden"]))


if __name__ == "__main__":
    sys.exit(run_check(main))
