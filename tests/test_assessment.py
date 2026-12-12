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


def test_exact_bound_screen_is_stricter_than_observed_rate(monkeypatch):
    from support_copilot import gate
    from support_copilot.config import load_config

    config = load_config()
    curve = pd.DataFrame({"wrong answer": np.array([12, 4, 2] + [12] * 47) / 1543,
                          "cost": np.arange(50)}, index=np.arange(50) / 50)
    monkeypatch.setattr(gate, "select_threshold", lambda *args: (0.0, curve))
    for policy, expected in [("original", 0), ("standard", 0.02), ("fallback", 0.04)]:
        config["gate"]["policy"] = policy
        assert gate.operating_point(None, range(1543), config)[0] == expected
    import pytest
    with pytest.raises(ValueError, match="No validation cutoff"):
        gate.operating_point(None, range(10), config)
