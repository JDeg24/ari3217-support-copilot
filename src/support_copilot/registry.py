"""Registry operations for the trusted, local course tracker."""
import argparse
import os

import numpy as np

from .config import load_config
from .copilot import Copilot
from .features import make_mock_systems
from .knowledge import HANDBOOK_VERSION, KnowledgeBase


def connect(config):
    import mlflow

    mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI") or config["mlflow"]["tracking_uri"])
    return mlflow.MlflowClient(), config["mlflow"]["model_name"]


def require_eligible(run, config):
    tags, params = run.data.tags, run.data.params
    if (run.info.status != "FINISHED" or tags.get("gate_passed") != "true"
            or tags.get("git_dirty") != "false" or not tags.get("mlflow.source.git.commit")
            or tags.get("split") != "held_out_K_Z" or not tags.get("model_uri")):
        raise ValueError("Only a finished, passing K/Z run from clean committed code is eligible")
    for key in ("router", "golden"):
        if params.get(key + "_sha256") != config["holdout"][key]["sha256"]:
            raise ValueError("Frozen test mismatch")
    if params.get("handbook") != HANDBOOK_VERSION:
        raise ValueError("Handbook mismatch")


def register(config, run_id):
    import mlflow

    client, name = connect(config)
    run = client.get_run(run_id)
    require_eligible(run, config)
    version = mlflow.register_model(run.data.tags["model_uri"], name)
    if version.run_id != run_id:
        raise ValueError("Unexpected model lineage")
    return version


def alias(config, label, version):
    client, name = connect(config)
    entry = client.get_model_version(name, str(version))
    require_eligible(client.get_run(entry.run_id), config)
    client.set_registered_model_alias(name, label, str(version))
    return client.get_model_version_by_alias(name, label)


def load_service(config, label):
    import mlflow

    client, name = connect(config)
    version = client.get_model_version_by_alias(name, label)
    run = client.get_run(version.run_id)
    require_eligible(run, config)
    # Pin the resolved version even if another alias change occurs during startup.
    pipeline = mlflow.sklearn.load_model(f"models:/{name}/{version.version}")
    context = mlflow.artifacts.load_dict(f"runs:/{version.run_id}/service.json")
    settings = context["settings"]
    systems = make_mock_systems(np.random.default_rng(settings["seed"]))
    knowledge = KnowledgeBase(context["approved"], settings["answer_groups"], settings["k_kb"])
    return {
        "router": (pipeline["tfidf"], pipeline["classifier"]),
        "copilot": Copilot(systems, knowledge, settings),
        "threshold": float(run.data.metrics["handover_cutoff"]),
        "version": str(version.version), "run_id": version.run_id,
    }


def main():
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest="action", required=True)
    commands.add_parser("register").add_argument("run_id")
    move = commands.add_parser("alias")
    move.add_argument("label", choices=["champion", "challenger"])
    move.add_argument("version", type=int)
    commands.add_parser("show")
    args = parser.parse_args()
    config = load_config()
    if args.action == "register":
        entry = register(config, args.run_id)
    elif args.action == "alias":
        entry = alias(config, args.label, args.version)
    else:
        client, name = connect(config)
        print(name, client.get_registered_model(name).aliases)
        for version in client.search_model_versions(f"name='{name}'"):
            print(version.version, version.run_id, version.status)
        return
    print(args.action, entry.name, entry.version, entry.run_id)


if __name__ == "__main__":
    main()
