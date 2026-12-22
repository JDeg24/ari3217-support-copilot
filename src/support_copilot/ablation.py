"""Frozen Task 15 Part B comparison, with the same contact block on both retrieval routes."""
import json
from pathlib import Path

import pandas as pd

from .config import load_config
from .copilot import Copilot
from .evaluate import evaluate
from .gate import golden_metrics
from .graph import S, RDF, digest, release_graph, tables
from .intentrouting import fit_router, route
from .knowledge import INTENT_SECTIONS, KnowledgeBase
from .registry import connect
from .track import git
from .validate import validated_inputs


class ComparedKnowledge(KnowledgeBase):
    def context_sections(self, question, predicted, mode):
        if mode == "none":
            return []
        if mode == "plain":
            selected = super().context_sections(question, predicted, mode)
        elif mode == "routed":
            selected = self.routes[predicted][:self.k_kb]
        else:
            raise ValueError(mode)
        return list(dict.fromkeys([*selected, "contact"]))


def compare(config):
    data, systems, splits, frames, approved = validated_inputs(config)
    train, golden = data.loc[splits["train"]], frames["golden"]
    graph, manifest = release_graph(train, config)
    if manifest["version"] != "1.0":
        raise ValueError("Check out kg-v1.0 for the frozen comparison")
    routes, groups, handover, handbook = tables(graph)
    knowledge = ComparedKnowledge(approved, groups, config["k_kb"], routes=routes, handbook=handbook)
    bot = Copilot(systems, knowledge, {**config, "handover_intents": handover})
    router = fit_router(train.q_render, train.intent, config)
    predicted, confidence = route(router, golden.question)
    # Ground truth comes from the original mapping and true intent, never the prediction.
    relevant = [set(INTENT_SECTIONS[name]) for name in golden.intent]
    judgement_bytes = json.dumps([sorted(s) for s in relevant]).encode()
    manifest.update(relevance_sha256=digest(judgement_bytes), slots=len(set(graph.subjects(RDF.type, S.Slot))), intents=len(routes),
                    sections=len(handbook), shared_groups=len(groups), policy_intents=len(handover))
    paired = pd.DataFrame({"row_id": golden.row_id, "intent": golden.intent, "predicted": predicted})
    reports = {}
    for mode in ("none", "plain", "routed"):
        result = evaluate(golden, predicted, confidence, bot, threshold=0.0, context=mode)
        contexts = [knowledge.context_sections(q, p, mode)
                    for q, p in zip(golden.question, predicted, strict=True)]
        hits = sum(bool(ref.intersection(ctx)) for ref, ctx in zip(relevant, contexts, strict=True))
        paired[mode] = result.outcome
        paired[mode + "_sections"] = ["|".join(s) for s in contexts]
        reports[mode] = {
            **golden_metrics(golden, result), "hits": hits, "hit_rate": hits / len(golden),
            "resolved_count": int(result.outcome.eq("resolved").sum()),
            "correct_handovers": int(result.outcome.eq("correct handover").sum()),
            "unnecessary_handovers": int(result.outcome.eq("unnecessary handover").sum()),
        }
    return manifest, reports, paired


def main():
    import mlflow

    config = load_config()
    commit = git("rev-parse", "HEAD")
    if git("status", "--porcelain"):
        raise ValueError("Commit changes before recording results")
    manifest, reports, paired = compare(config)
    connect(config)
    mlflow.set_experiment("support-copilot-entry-3")
    lock = config["holdout"]
    rows = []
    for mode, metrics in reports.items():
        with mlflow.start_run(run_name=mode, tags={"mlflow.source.git.commit": commit}) as run:
            params = dict(mode=mode, threshold=0.0, seed=config["seed"], split="K/Z",
                          top_k=config["k_kb"], contact=mode != "none", version=manifest["version"],
                          graph_sha256=manifest["sha256"], handbook_sha256=manifest["handbook_sha256"],
                          relevance_sha256=manifest["relevance_sha256"], data_sha256=lock["data_sha256"],
                          router_sha256=lock["router"]["sha256"], golden_sha256=lock["golden"]["sha256"])
            mlflow.log_params(params)
            mlflow.log_metrics(metrics)
            mlflow.log_dict(manifest, "knowledge.json")
            mlflow.log_text(paired.to_csv(index=False), "paired.csv")
            rows.append(dict(run_id=run.info.run_id, commit=commit, **params, **metrics))
    out = Path("build")
    pd.DataFrame(rows).to_csv(out / "results.csv", index=False)
    paired.to_csv(out / "paired.csv", index=False)
    (out / "knowledge.json").write_text(json.dumps(manifest, indent=2))
    print(pd.DataFrame(rows)[["mode", "run_id", "hits", "resolved_count", "wrong_count"]].to_string(index=False))


if __name__ == "__main__":
    main()
