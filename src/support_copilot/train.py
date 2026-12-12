import argparse
import logging
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import joblib
import numpy as np
import pandas as pd

from .config import load_config
from .copilot import Copilot
from .data import load_support
from .evaluate import run_evaluation
from .features import make_mock_systems, make_splits, render
from .intentrouting import fit_router, route, scores
from .knowledge import KnowledgeBase, build_answer_library
from .logging_setup import setup_logging
from .seed import set_seed

logger = logging.getLogger(__name__)


def prepare_inputs(config):
    """Keep the notebook RNG sequence identical for every split comparison."""
    data = load_support(config)
    rng = np.random.default_rng(config["seed"])
    systems = make_mock_systems(rng)
    data["q_render"] = [render(question, rng) for question in data.question]
    return data, systems


def run_training(config):
    """Run the notebook's held-out-style baseline and return its results."""
    data, systems = prepare_inputs(config)
    splits, duplicates_removed = make_splits(data, config)

    train = data.loc[splits["train"]]
    started = perf_counter()
    router = fit_router(train.q_render, train.intent, config)
    fit_seconds = perf_counter() - started

    split_metrics = {}
    for name, removed in duplicates_removed.items():
        subset = data.loc[splits[name]]
        predicted, _ = route(router, subset.q_render)
        split_metrics[name] = {
            "rows": len(subset), "duplicates of training removed": removed,
            **scores(subset.intent, predicted),
        }

    approved = build_answer_library(data, splits["train"])
    knowledge = KnowledgeBase(approved, config["answer_groups"], config["k_kb"])
    copilot = Copilot(systems, knowledge, config)
    return {
        "data": data,
        "splits": splits,
        "router": router,
        "fit_seconds": fit_seconds,
        "split_metrics": pd.DataFrame.from_dict(split_metrics, orient="index"),
        "copilot": copilot,
        "part_b": run_evaluation(data, splits, router, copilot, config),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description="Train and evaluate the Task 15 baseline.")
    parser.add_argument("--config", help="Path to the training YAML file")
    args = parser.parse_args(argv)
    config = load_config(args.config)
    set_seed(config["seed"])
    setup_logging(config["log_level"])

    logger.info("Dataset directory: %s", config["data_dir"].resolve())
    result = run_training(config)
    test = result["split_metrics"].loc["test"]
    logger.info("Router trained on %s rendered questions in %.3f s.",
                f"{len(result['splits']['train']):,}", result["fit_seconds"])
    logger.info("Unseen-style test (%s rows): macro-F1 %.3f, intent accuracy %.1f%%.",
                f"{int(test['rows']):,}", test["macro-F1"], test["accuracy"] * 100)

    part_b = result["part_b"]
    golden_test = part_b["summary"].loc["test"]
    logger.info("Golden test (%s conversations): fingerprint %s, intent accuracy %.1f%%.",
                f"{len(part_b['golden']['test']):,}", part_b["golden_test_fingerprint"],
                part_b["golden_test_router_scores"]["accuracy"] * 100)
    logger.info("Threshold %.2f: %.1f%% resolved, %.1f%% wrong, %.1f%% handed over.",
                part_b["threshold"], golden_test["resolved"] * 100,
                golden_test["wrong answer"] * 100, golden_test["handover rate"] * 100)
    logger.info("Estimated savings at notebook costs: €%s per month.",
                f"{part_b['monthly_saving']:,.0f}")

    model_path = config["model_path"]
    service_path = model_path.with_suffix(".service.joblib")
    model_path.parent.mkdir(parents=True, exist_ok=True)

    with TemporaryDirectory(dir=model_path.parent) as temporary:
        staged_router = Path(temporary) / model_path.name
        staged_service = Path(temporary) / service_path.name

        joblib.dump(result["router"], staged_router)
        joblib.dump(
            {
                "router": result["router"],
                "copilot": result["copilot"],
                "threshold": part_b["threshold"],
            },
            staged_service,
        )

        staged_router.replace(model_path)
        staged_service.replace(service_path)

    logger.info("Saved router to %s", model_path)
    logger.info("Saved service model to %s", service_path)
    

if __name__ == "__main__":
    main()
