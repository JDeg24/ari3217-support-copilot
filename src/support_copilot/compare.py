"""Diagnostic random split versus the fixed, unseen-style router test."""
import sys

import pandas as pd
from sklearn.model_selection import train_test_split

from .config import load_config
from .holdout import frozen_inputs
from .intentrouting import fit_router, route, scores


def random_split(data, config):
    return train_test_split(
        data.index, test_size=0.2, stratify=data.intent, random_state=config["seed"],
    )


def compare(config):
    data, _, splits, _, frames = frozen_inputs(config)
    random_train, random_test = random_split(data, config)
    rows = []
    # The random fit is diagnostic only. Never reuse it for the gate or serving.
    for name, train_ids, test in [
        ("random_80_20", random_train, data.loc[random_test]),
        ("held_out_K_Z", splits["train"], frames["router"]),
    ]:
        train = data.loc[train_ids]
        router = fit_router(train.q_render, train.intent, config)
        predicted, _ = route(router, test.q_render)
        overlap = data.loc[test.index, "norm"].isin(train.norm)
        rows.append({
            "split": name, "train_rows": len(train), "test_rows": len(test),
            "test_rows_matching_train": int(overlap.sum()),
            **scores(test.intent, predicted),
        })
    return pd.DataFrame(rows)


if __name__ == "__main__":
    compare(load_config()).to_csv(sys.stdout, index=False)
