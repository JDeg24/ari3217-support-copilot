import numpy as np
import pytest

from support_copilot.drift import new_count, psi, stream_data
from support_copilot.features import make_mock_systems, make_splits


def test_mix_change_and_empty_bin():
    a, b = [0.3, 0.7], [0, 1]
    assert psi(a, a) == 0
    assert np.isfinite(psi(a, b)) and psi(a, b) > 0
    assert psi(a, b) == pytest.approx(psi(b, a))


def test_ramp_and_handover(bitext_data):
    data, config = bitext_data
    splits, _ = make_splits(data, config)
    systems = make_mock_systems(np.random.default_rng(config["seed"]))
    assert [new_count(w, config) for w in range(1, 13)] == [0]*6 + [30, 60] + [90]*4
    sample = stream_data(data, splits, systems, config)
    assert len(sample) == 7200
    assert set(sample.row_id).isdisjoint(splits["train"])
    new = sample[sample.intent == config["drift_intent"]]
    assert len(new) == 450 and new.week.min() == 7
    assert new.expected.eq("handover").all()
