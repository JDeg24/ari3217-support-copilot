"""Reproduce the two Task 15 test files without ever updating the locked hashes."""
import hashlib
from pathlib import Path

from .config import load_config
from .evaluate import make_golden
from .features import make_splits
from .train import prepare_inputs


class FingerprintError(ValueError):
    """An input or frozen file differs from the configuration."""


def records(frame):
    # This also preserves the notebook's short golden fingerprint as a prefix.
    return frame.to_json(orient="records").encode("utf-8")


def verify(name, payload, expected):
    actual = hashlib.sha256(payload).hexdigest()
    if actual != expected:
        raise FingerprintError(f"{name} SHA-256 mismatch: expected {expected}, found {actual}")


def entry2_splits(data, config):
    splits, removed = make_splits(data, config)
    # Keep the original test fixed. A repeated template must not select the cutoff.
    validation = data.loc[splits["validation"]]
    repeated = validation.norm.isin(data.loc[splits["test"], "norm"])
    splits["validation"] = validation.index[~repeated].to_numpy()
    removed["validation_vs_test"] = int(repeated.sum())
    return splits, removed


def test_frames(data, systems, splits, config):
    router = data.loc[splits["test"], ["row_id", "styles", "q_render", "intent"]]
    golden = make_golden(data, splits["test"], config["seed"] + 1, systems, config)
    return {"router": router, "golden": golden}


def frozen_inputs(config, *, create=False):
    """Validate generated records and exact file bytes before returning scoring inputs."""
    data, systems = prepare_inputs(config)
    lock = config["holdout"]
    raw = Path(config["data_dir"]) / "raw" / "bitext_support" / config["csv_file"]
    if raw.exists():
        verify(raw, raw.read_bytes(), lock["csv_sha256"])
    verify("Bitext", records(data.drop(columns="q_render")), lock["data_sha256"])
    splits, removed = entry2_splits(data, config)
    frames = test_frames(data, systems, splits, config)
    for name, frame in frames.items():
        spec = lock[name]
        path = Path(config["data_dir"]) / spec["path"]
        payload = records(frame)
        verify(f"rebuilt {name}", payload, spec["sha256"])
        if create and not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("xb") as target:
                target.write(payload)
        verify(path, path.read_bytes(), spec["sha256"])
    return data, systems, splits, removed, frames


def main():
    config = load_config()
    _, _, splits, removed, frames = frozen_inputs(config, create=True)
    print("Split sizes:", {key: len(rows) for key, rows in splits.items()})
    print("Removed:", removed)
    print("Bitext SHA-256:", config["holdout"]["data_sha256"])
    for name, frame in frames.items():
        print(f"{name}: {len(frame)} records, SHA-256 {config['holdout'][name]['sha256']}")


if __name__ == "__main__":
    main()
