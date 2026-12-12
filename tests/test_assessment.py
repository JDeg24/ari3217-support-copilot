import numpy as np
import pandas as pd

from support_copilot.assessment import assess, bootstrap


def test_perfect_router_interval():
    labels = ["a", "b"] * 100
    assert bootstrap(labels, labels, 1, rounds=50) == {"accuracy": [1, 1], "macro-F1": [1, 1]}


def test_stress_keeps_accuracy_and_uses_training_mode():
    train = pd.DataFrame({"intent": ["b", "a", "a"]})
    test = pd.DataFrame({"intent": ["b"] * 7 + ["a"] * 3 + ["c"]})
    pred = np.array(["a"] + ["b"] * 6 + ["a"] * 3 + ["c"])
    metrics = assess(train, test, pred, 3217)
    assert metrics["majority_intent"] == "a"
    assert metrics["scores"]["accuracy"] == metrics["stress_scores"]["accuracy"]
    assert metrics["stress_scores"]["macro-F1"] < metrics["scores"]["macro-F1"]
