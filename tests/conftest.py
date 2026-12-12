from pathlib import Path

import pytest

from support_copilot.config import load_config
from support_copilot.data import load_support


@pytest.fixture(scope="module")
def bitext_data():
    project = Path(__file__).resolve().parents[1]
    config = load_config(project / "config" / "config.yaml")
    data_dir = project / config["data_dir"]
    cache = data_dir / "processed" / "15_bitext_support.parquet"
    raw_csv = data_dir / "raw" / "bitext_support" / config["csv_file"]
    if not (cache.is_file() or raw_csv.is_file()):
        pytest.skip("Bitext data is missing. Run support-train to prepare it locally.")

    config["data_dir"] = data_dir
    return load_support(config), config
