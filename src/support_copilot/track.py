"""Record a diagnostic split or a releasable candidate on the local MLflow server."""
import argparse
import hashlib
import subprocess

from sklearn.pipeline import Pipeline

from .assessment import assess
from .compare import random_split
from .config import load_config
from .evaluate import bootstrap_intervals
from .gate import failures, fit_candidate
from .holdout import frozen_inputs, records
from .intentrouting import fit_router, route, scores
from .knowledge import HANDBOOK_VERSION
from .registry import connect


def git(*args):
    return subprocess.check_output(["git", *args], text=True).strip()


def track(policy):
    import mlflow

    config = load_config()
    diagnostic = policy == "random"
    if not diagnostic:
        config["gate"]["policy"] = policy
    commit = git("rev-parse", "HEAD")
    dirty = bool(git("status", "--porcelain"))
    connect(config)
    mlflow.set_experiment(config["mlflow"]["experiment"])
    tags = {"mlflow.source.git.commit": commit, "git_dirty": str(dirty).lower(),
            "split": "random_80_20" if diagnostic else "held_out_K_Z", "gate_passed": "false"}
    with mlflow.start_run(run_name=policy, tags=tags) as run:
        lock = config["holdout"]
        mlflow.log_params({
            "seed": config["seed"], "C": config["logreg_c"], "solver": "saga",
            "ngram_range": "(1, 2)", "min_df": 2, "sublinear_tf": True,
            "policy": policy, "held_out_styles": [] if diagnostic else config["unseen_styles"],
            "handbook": HANDBOOK_VERSION, "data_sha256": lock["data_sha256"],
            "csv_sha256": lock["csv_sha256"], "router_sha256": lock["router"]["sha256"],
            "golden_sha256": lock["golden"]["sha256"], "max_wrong_rate": config["max_wrong_rate"],
            "min_macro_f1": config["gate"]["min_macro_f1"], "min_resolved": config["gate"]["min_resolved"],
        })
        mlflow.log_dict({k: v for k, v in config.items() if k not in ("data_dir", "model_path", "mlflow")},
                        "settings.json")
        if diagnostic:
            data, *_ = frozen_inputs(config)
            train_ids, test_ids = random_split(data, config)
            train, test = data.loc[train_ids], data.loc[test_ids]
            router = fit_router(train.q_render, train.intent, config)
            predicted, _ = route(router, test.q_render)
            report = scores(test.intent, predicted)
            report.update(train_rows=len(train), router_rows=len(test),
                          test_rows_matching_train=int(test.norm.isin(train.norm).sum()))
            outcome = "diagnostic"
        else:
            report, errors, router, approved, train, test, predicted, curve, golden = fit_candidate(config)
            problems = failures(report, config)
            outcome = ", ".join(problems) if problems else "pass"
            report["test_rows_matching_train"] = 0  # enforced by validated_inputs
            metrics = assess(train, test, predicted, config["seed"])
            mlflow.log_dict(metrics, "assessment.json")
            for key, bounds in metrics["intervals"].items():
                report[key + "_lower"], report[key + "_upper"] = bounds
                report[key + "_baseline"] = metrics["baseline"][key]
            intervals = bootstrap_intervals(golden, config["seed"])
            for key in intervals.columns:
                for bound in intervals.index:
                    report[key.replace(" ", "_") + "_" + bound] = float(intervals.loc[bound, key])
            mlflow.log_text(curve.to_csv(), "validation.csv")
            mlflow.log_text(errors.to_csv(index=False), "routing_errors.csv")
            settings = {k: config[k] for k in ("seed", "k_kb", "answer_groups", "handover_intents")}
            mlflow.log_dict({"approved": approved, "settings": settings}, "service.json")
        fields = ["row_id", "styles", "q_render", "intent"]
        mlflow.log_params({"evaluation_sha256": hashlib.sha256(records(test[fields])).hexdigest(),
                           "training_sha256": hashlib.sha256(records(train[fields])).hexdigest()})
        mlflow.log_metrics(report)
        mlflow.set_tag("gate_outcome", outcome)
        pipeline = Pipeline([("tfidf", router[0]), ("classifier", router[1])])
        model = mlflow.sklearn.log_model(pipeline, name="router", serialization_format="skops",
                                        pip_requirements=["scikit-learn==1.9.1", "skops==0.16.0"])
        if git("rev-parse", "HEAD") != commit or git("status", "--porcelain"):
            mlflow.set_tag("git_dirty", "true")
        mlflow.set_tags({"model_uri": model.model_uri, "gate_passed": str(outcome == "pass").lower()})
        print(policy, run.info.run_id, outcome, report)
        return outcome


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("policy", choices=["random", "original", "standard", "fallback"])
    outcome = track(parser.parse_args().policy)
    raise SystemExit(0 if outcome in ("pass", "diagnostic") else 1)
