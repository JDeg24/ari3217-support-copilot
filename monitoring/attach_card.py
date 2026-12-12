"""Publish the reviewed local version description only to its matching MLflow run."""
import hashlib
from pathlib import Path

from support_copilot.config import load_config
from support_copilot.registry import connect


def main():
    client, name = connect(load_config())
    version = client.get_model_version(name, "1")
    card = Path("docs/model_card.md").read_text(encoding="utf-8")
    if version.run_id not in card or name not in card:
        raise ValueError("Check model and run identity before attaching the card")
    if version.description and version.description != card:
        raise ValueError("Review the existing version description before replacing it")
    client.update_model_version(name, "1", description=card)
    saved = client.get_model_version(name, "1")
    if saved.description != card:
        raise RuntimeError("The registered description differs from the card")
    print(name, saved.version, saved.run_id, hashlib.sha256(card.encode()).hexdigest())


if __name__ == "__main__":
    main()
