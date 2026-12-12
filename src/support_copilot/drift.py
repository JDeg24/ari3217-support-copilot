"""Task 15 section 7. A simulated missing intent, separate from the registry models."""
import argparse
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

from .config import load_config
from .copilot import Copilot
from .evaluate import evaluate, make_conversation
from .holdout import records
from .intentrouting import fit_router, route, scores
from .knowledge import HANDBOOK_VERSION, KnowledgeBase
from .registry import connect
from .track import git
from .validate import validated_inputs


def psi(reference, current, eps=1e-4):
    """Population stability index for the same ordered set of categories."""
    r, c = np.asarray(reference) + eps, np.asarray(current) + eps
    return float(np.sum((c - r) * np.log(c / r)))


def new_count(week, config):
    ramp = min(3, max(0, week - config["launch_week"] + 1))
    return round(config["contacts_per_week"] * config["new_intent_max_share"] * ramp / 3)


def stream_data(data, splits, systems, config):
    pool = np.concatenate([splits["test"], splits["seen_test"]])
    new = data.loc[pool, "intent"].eq(config["drift_intent"]).to_numpy()
    rng = np.random.default_rng(config["seed"] + 7)
    customers = np.array(sorted(systems.orders_of))
    contacts = []
    for week in range(1, config["stream_weeks"] + 1):
        n = new_count(week, config)
        sampled = np.concatenate([rng.choice(pool[~new], config["contacts_per_week"] - n),
                                  rng.choice(pool[new], n)])
        for row in data.loc[sampled].itertuples():
            contact = make_conversation(row, rng, systems, config, customers)
            if contact["intent"] == config["drift_intent"]:
                contact["expected"] = "handover"
            contacts.append(dict(contact, week=week))
    return pd.DataFrame(contacts)


def weekly_metrics(stream, predicted, confidence, copilot, config, cutoff):
    result = evaluate(stream, predicted, confidence, copilot, threshold=cutoff)
    mix = pd.crosstab(stream.week, result.predicted, normalize="index")
    ref = mix.loc[mix.index < config["launch_week"]].mean()
    # This observable feature needs neither a predicted label nor a later audit.
    refunds = stream.question.str.contains("refund", case=False, regex=False)
    base = refunds[stream.week < config["launch_week"]].mean()
    rows = []
    for week, contacts in stream.groupby("week"):
        replies = result.loc[contacts.index]
        wrong = replies.outcome.eq("wrong answer")
        new = contacts.intent.eq(config["drift_intent"])
        share = refunds.loc[contacts.index].mean()
        answers = replies[replies.action == "answer"]
        rows.append(dict(
            week=week, contacts=len(contacts), new_contacts=int(new.sum()),
            refund_share=share, input_psi=psi([base, 1-base], [share, 1-share]),
            predicted_psi=psi(ref, mix.loc[week]),
            get_refund_share=replies.predicted.eq("get_refund").mean(),
            confidence=replies.confidence.mean(), wrong_count=int(wrong.sum()),
            new_wrong=int((new & wrong).sum()), wrong_rate=wrong.mean(),
            resolved=replies.outcome.eq("resolved").mean(),
            handover=replies.action.eq("handover").mean(),
            leaks=int(answers.text.str.contains("{{", regex=False).sum()) if len(answers) else 0,
            exposures=int(answers.exposed.sum()) if len(answers) else 0,
            **scores(contacts.intent, replies.predicted),
        ))
    return pd.DataFrame(rows)


def run(output):
    import mlflow

    config = load_config()
    client, name = connect(config)
    version = client.get_model_version_by_alias(name, "champion")
    source = client.get_run(version.run_id)
    cutoff = source.data.metrics["handover_cutoff"]
    commit = git("rev-parse", "HEAD")
    if git("status", "--porcelain"):
        raise ValueError("Commit changes before recording the simulation")
    mlflow.set_experiment(config["mlflow"]["experiment"])
    with mlflow.start_run(run_name="refund-policy-replay", tags={
        "mlflow.source.git.commit": commit, "split": "simulation",
        "gate_passed": "false", "gate_outcome": "stress test only", "git_dirty": "false",
    }) as run:
        data, systems, splits, _, approved = validated_inputs(config)
        train = data.loc[splits["train"]]
        train = train[train.intent != config["drift_intent"]]
        stream = stream_data(data, splits, systems, config)
        lock = config["holdout"]
        mlflow.log_params({
            **{key: config[key] for key in ("seed", "launch_week", "contacts_per_week", "drift_intent",
                                            "stream_weeks", "new_intent_max_share", "unseen_styles", "logreg_c")},
            "stream_seed": config["seed"] + 7, "data_sha256": lock["data_sha256"],
            "router_sha256": lock["router"]["sha256"], "golden_sha256": lock["golden"]["sha256"],
            "stream_sha256": hashlib.sha256(records(stream)).hexdigest(),
            "training_sha256": hashlib.sha256(records(train[["row_id", "q_render", "intent"]])).hexdigest(),
            "train_rows": len(train), "handbook": HANDBOOK_VERSION, "notebook_cutoff": 0.80,
            "champion_cutoff": cutoff, "champion_version": version.version, "champion_run": version.run_id,
        })
        router = fit_router(train.q_render, train.intent, config)
        predicted, confidence = route(router, stream.question)
        copilot = Copilot(systems, KnowledgeBase(approved, config["answer_groups"], config["k_kb"]), config)
        output.mkdir(exist_ok=True, parents=True)
        for label, threshold in [("notebook", 0.80), ("champion_cutoff", cutoff)]:
            weekly = weekly_metrics(stream, predicted, confidence, copilot, config, threshold)
            path = output / f"{label}.csv"
            weekly.to_csv(path, index=False)
            mlflow.log_artifact(str(path))
            for row in weekly.to_dict("records"):
                step = row.pop("week")
                mlflow.log_metrics({f"{label}_{k}": v for k, v in row.items()}, step=step)
            print(label, threshold)
            print(weekly.round(4).to_string(index=False))
        print("Commit", commit, "MLflow", run.info.run_id)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=Path("data/drift"))
    run(parser.parse_args().output)
