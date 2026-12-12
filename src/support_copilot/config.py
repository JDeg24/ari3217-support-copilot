import os
from pathlib import Path

import yaml
from dotenv import dotenv_values


def load_config(path=None):
    """Read YAML defaults, with local .env and process environment overrides."""
    local_env = dotenv_values(Path.cwd() / ".env")
    env = {**local_env, **os.environ}
    config_path = Path(path or env.get("CONFIG_PATH") or "config/config.yaml").expanduser()
    with config_path.open(encoding="utf-8") as handle:
        config = yaml.safe_load(handle)

    config["data_dir"] = Path(env.get("DATASETS_TASKS_DATA") or config.get("data_dir", "data")).expanduser()
    config["model_path"] = Path(env.get("MODEL_PATH") or config.get("model_path", "models/router.joblib")).expanduser()
    config["log_level"] = env.get("LOG_LEVEL") or config.get("log_level", "INFO")
    return config
