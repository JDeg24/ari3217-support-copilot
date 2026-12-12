import re
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd


PH_RE = re.compile(r"\{\{([^}]+)\}\}")
NAME_RE = re.compile(r"([A-Z][a-z]+ [A-Z][a-z]+)")


def canon(slot):
    return re.sub(r"\s+", " ", slot.strip().lower())


def slot_set(text):
    return {canon(slot) for slot in PH_RE.findall(text)}


def get_raw(filename, raw_dir, kaggle_handle):
    local = raw_dir / filename
    if local.exists():
        return local

    import kagglehub

    raw_dir.mkdir(parents=True, exist_ok=True)
    return Path(kagglehub.dataset_download(kaggle_handle, path=filename, output_dir=str(raw_dir)))


def normalise(text):
    """Build the notebook's normalised key for duplicate checks."""
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9{} ]", " ", text.lower())).strip()


def pseudonymise(text):
    """Replace names outside placeholders using the dataset's Person Name slot."""
    parts = re.split(r"(\{\{[^}]+\}\})", text)
    return "".join(part if part.startswith("{{") else NAME_RE.sub("{{Person Name}}", part)
                   for part in parts)


def load_support(config):
    """Load the notebook's prepared data, building the local cache if needed."""
    data_dir = Path(config["data_dir"])
    cache = data_dir / "processed" / "15_bitext_support.parquet"
    if cache.exists():
        return pd.read_parquet(cache)

    raw = get_raw(config["csv_file"], data_dir / "raw" / "bitext_support", config["kaggle_handle"])
    data = pd.read_csv(raw)
    if set(data.columns) != {"instruction", "response", "flags", "category", "intent"}:
        raise ValueError("Unexpected Bitext CSV columns")
    if data.isna().any().any() or any(
        not data[column].map(lambda value: isinstance(value, str) and bool(value.strip())).all()
        for column in data
    ):
        raise ValueError("Bitext CSV requires non-empty text in every field")
    data = data.rename(columns={
        "instruction": "question", "response": "answer", "flags": "styles",
    })
    cleaned = data.question.map(pseudonymise)
    data["pseudonymised"] = cleaned != data.question
    data["question"] = cleaned
    data.insert(0, "row_id", np.arange(len(data)))
    data["norm"] = data.question.map(normalise)
    cache.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=cache.parent) as temporary:
        staged = Path(temporary) / cache.name
        data.to_parquet(staged)
        staged.replace(cache)
    return data
