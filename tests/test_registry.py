from types import SimpleNamespace

import pytest

from support_copilot.config import load_config
from support_copilot.knowledge import HANDBOOK_VERSION
from support_copilot.registry import require_eligible


def passing_run(config):
    params = {name + "_sha256": config["holdout"][name]["sha256"] for name in ("router", "golden")}
    params["handbook"] = HANDBOOK_VERSION
    tags = {"gate_passed": "true", "git_dirty": "false", "mlflow.source.git.commit": "abc",
            "model_uri": "models:/example", "split": "held_out_K_Z"}
    return SimpleNamespace(info=SimpleNamespace(status="FINISHED"),
                           data=SimpleNamespace(params=params, tags=tags))


@pytest.mark.parametrize("key,value", [
    ("gate_passed", "false"), ("git_dirty", "true"), ("split", "random_80_20"),
    ("model_uri", ""), ("mlflow.source.git.commit", ""),
])
def test_registry_fails_closed(key, value):
    config = load_config()
    run = passing_run(config)
    require_eligible(run, config)
    run.data.tags[key] = value
    with pytest.raises(ValueError):
        require_eligible(run, config)


@pytest.mark.parametrize("key", ["router_sha256", "golden_sha256", "handbook"])
def test_incompatible_context_rejected(key):
    config = load_config()
    run = passing_run(config)
    run.data.params[key] = "changed"
    with pytest.raises(ValueError):
        require_eligible(run, config)
