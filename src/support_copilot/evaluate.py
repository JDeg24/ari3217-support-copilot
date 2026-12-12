import hashlib

import numpy as np
import pandas as pd

from .data import slot_set
from .features import render
from .intentrouting import route, scores


OUTCOMES = ["resolved", "wrong answer", "correct handover", "unnecessary handover"]


def make_conversation(row, rng, systems, config, customers_with_orders):
    question, intent = row.question, row.intent
    signed_in = rng.random() < config["p_logged_in"]
    quotes = bool(slot_set(question) & {"order number", "invoice number"})
    customer_pool = customers_with_orders if quotes else systems.customers.customer_id
    customer_id = str(rng.choice(customer_pool)) if signed_in else None
    reference, number = "none", None

    if quotes:
        chance = rng.random()
        if chance < config["p_ref_unknown"]:
            reference = "unknown"
            number = str(rng.integers(400000, 500000))
            while number in systems.order_lookup:
                number = str(rng.integers(400000, 500000))
        elif signed_in and chance < config["p_ref_unknown"] + config["p_ref_foreign"]:
            reference = "another customer's"
            other_orders = [
                number for number, order in systems.order_lookup.items()
                if order["customer_id"] != customer_id
            ]
            number = str(rng.choice(other_orders))
        elif signed_in:
            reference = "own"
            number = str(rng.choice(systems.orders_of[customer_id]))
        else:
            reference = "not signed in"
            number = str(rng.choice(list(systems.order_lookup)))

    order = systems.order_lookup.get(number) if number else None
    text = render(
        question, rng, number=number, invoice=order["invoice_number"] if order else None,
        profile=systems.customer_lookup.get(customer_id),
        refund=order["refund_amount"] if order and reference == "own" else None,
    )
    needs_handover = (
        intent in config["handover_intents"]
        or reference in ("unknown", "another customer's", "not signed in")
    )
    return {
        "row_id": row.row_id, "question": text, "intent": intent, "styles": row.styles,
        "customer_id": customer_id, "reference": reference,
        "expected": "handover" if needs_handover else "answer",
    }


def make_golden(data, indices, seed, systems, config):
    rng = np.random.default_rng(seed)
    rows = (
        data.loc[indices].sample(frac=1.0, random_state=seed)
        .groupby("intent").head(config["gold_per_intent"])
    )
    customers_with_orders = np.array(sorted(systems.orders_of))
    return pd.DataFrame([
        make_conversation(row, rng, systems, config, customers_with_orders)
        for row in rows.itertuples()
    ])


def fingerprint(golden):
    return hashlib.sha256(golden.to_json(orient="records").encode()).hexdigest()[:16]


def judge(conv, predicted, out, answer_group):
    if conv.expected == "handover":
        return "correct handover" if out["action"] == "handover" else "wrong answer"
    if out["action"] == "handover":
        return "unnecessary handover"
    correct = answer_group(predicted) == answer_group(conv.intent)
    return "resolved" if correct and not out.get("leaked") and not out.get("exposed") else "wrong answer"


def evaluate(golden, predicted, confidence, copilot, **options):
    rows = []
    for conv, intent, probability in zip(golden.itertuples(), predicted, confidence, strict=True):
        kwargs = {key: value[conv.Index] if isinstance(value, dict) else value
                  for key, value in options.items()}
        reply = copilot.reply(conv, intent, probability, **kwargs)
        rows.append({
            "predicted": intent, "confidence": probability, **reply,
            "outcome": judge(conv, intent, reply, copilot.knowledge.group),
        })
    return pd.DataFrame(rows, index=golden.index)


def summarise(evaluation):
    summary = evaluation.outcome.value_counts(normalize=True).reindex(OUTCOMES, fill_value=0.0)
    summary["handover rate"] = (evaluation.action == "handover").mean()
    leaks = evaluation.get("leaked", pd.Series(False, index=evaluation.index))
    summary["placeholder leak (share of answers)"] = (
        leaks.where(leaks.notna(), False).astype(bool)[evaluation.action == "answer"].mean()
    )
    return summary


def at_threshold(evaluation, golden, threshold):
    evaluation = evaluation.copy()
    low = (evaluation.confidence < threshold) & ~evaluation.reason.str.startswith("R3")
    evaluation.loc[low, "action"] = "handover"
    evaluation.loc[low, "reason"] = "R5 low confidence"
    evaluation.loc[low, "outcome"] = np.where(
        golden.loc[low, "expected"] == "handover", "correct handover", "unnecessary handover",
    )
    return evaluation


def cost_per_contact(evaluation, config):
    answered = (evaluation.action == "answer").mean()
    wrong = (evaluation.outcome == "wrong answer").mean()
    handed_over = (evaluation.action == "handover").mean()
    return (config["cost_bot_answer_eur"] * answered + config["cost_wrong_answer_eur"] * wrong
            + config["cost_handover_eur"] * handed_over)


def validation_curve(evaluation, golden, config):
    rows = []
    for threshold in np.round(np.arange(0.0, 0.99, 0.02), 2):
        adjusted = at_threshold(evaluation, golden, threshold)
        outcomes = adjusted.outcome.value_counts(normalize=True).reindex(OUTCOMES, fill_value=0)
        rows.append({"threshold": threshold, "cost": cost_per_contact(adjusted, config), **outcomes})
    return pd.DataFrame(rows).set_index("threshold")


def bootstrap_intervals(evaluation, seed):
    """Reproduce the notebook's 95% intervals on the thresholded golden test."""
    rng = np.random.default_rng(seed)
    outcomes = evaluation.outcome.to_numpy()
    samples = (outcomes[rng.integers(0, len(outcomes), len(outcomes))] for _ in range(1000))
    fractions = [(np.mean(sample == "resolved"), np.mean(sample == "wrong answer")) for sample in samples]
    return pd.DataFrame(
        np.percentile(fractions, [2.5, 97.5], axis=0),
        index=["lower", "upper"], columns=["resolved", "wrong answer"],
    )


def select_threshold(evaluation, golden, config):
    """Select the notebook operating point from validation conversations alone."""
    curve = validation_curve(evaluation, golden, config)
    feasible = curve[curve["wrong answer"] <= config["max_wrong_rate"]]
    threshold = float(feasible.cost.idxmin() if len(feasible) else curve["wrong answer"].idxmin())
    return threshold, curve


def run_evaluation(data, splits, router, copilot, config):
    """Reproduce the Part B golden sets, threshold and reported outcomes."""
    seed = config["seed"]
    golden = {
        name: make_golden(data, splits[name], seed + offset, copilot.systems, config)
        for offset, name in enumerate(("validation", "test", "seen_test"))
    }
    evaluations = {}
    for name, conversations in golden.items():
        predicted, confidence = route(router, conversations.question)
        evaluations[name] = evaluate(conversations, predicted, confidence, copilot)

    threshold, curve = select_threshold(evaluations["validation"], golden["validation"], config)
    adjusted = {
        name: at_threshold(evaluation, golden[name], threshold)
        for name, evaluation in evaluations.items()
    }
    summary = pd.DataFrame({
        name: summarise(evaluation) for name, evaluation in adjusted.items()
    }).T
    summary["€ per contact"] = [
        cost_per_contact(adjusted[name], config) for name in summary.index
    ]
    return {
        "golden": golden,
        "evaluations": evaluations,
        "adjusted": adjusted,
        "golden_test_fingerprint": fingerprint(golden["test"]),
        "golden_test_router_scores": scores(golden["test"].intent, evaluations["test"].predicted),
        "validation_curve": curve,
        "threshold": threshold,
        "summary": summary,
        "test_intervals": bootstrap_intervals(adjusted["test"], seed),
        "monthly_saving": config["contacts_per_month"]
        * (config["cost_handover_eur"] - summary.loc["test", "€ per contact"]),
    }
