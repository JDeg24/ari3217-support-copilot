"""Router metrics on the locked K/Z test and two diagnostic comparisons."""
import numpy as np
from sklearn.metrics import confusion_matrix

from .intentrouting import scores


def bootstrap(actual, predicted, seed, rounds=2000):
    """Resample paired observations via counts in the empirical confusion matrix."""
    counts = confusion_matrix(actual, predicted)
    n = counts.sum()
    draws = np.random.default_rng(seed).multinomial(n, counts.ravel() / n, size=rounds)
    tables = draws.reshape(rounds, *counts.shape)
    tp = tables.diagonal(axis1=1, axis2=2)
    denom = tables.sum(axis=1) + tables.sum(axis=2)
    f1 = np.divide(2 * tp, denom, out=np.zeros_like(tp, dtype=float), where=denom > 0)
    samples = {"accuracy": tp.sum(axis=1) / n, "macro-F1": f1.mean(axis=1)}
    return {key: np.percentile(values, [2.5, 97.5]).tolist() for key, values in samples.items()}


def assess(train, test, predicted, seed):
    counts = train.intent.value_counts()
    majority = sorted(counts[counts == counts.max()].index)[0]
    actual = test.intent.to_numpy()
    least = test.intent.value_counts().sort_index().idxmin()
    # Counterfactual: redistribute errors, keeping the total number correct fixed.
    stressed = predicted.copy()
    lost = (actual == least) & (predicted == least)
    others = np.flatnonzero((actual != least) & (actual != predicted))
    support = test.intent.value_counts()
    others = sorted(others, key=lambda i: -support[actual[i]])
    repaired = others[:int(lost.sum())]
    stressed[lost] = majority
    stressed[repaired] = actual[repaired]
    return {
        "scores": scores(actual, predicted),
        "intervals": bootstrap(actual, predicted, seed),
        "majority_intent": majority,
        "baseline": scores(actual, [majority] * len(test)),
        "stress_intent": least, "stress_rows": int((actual == least).sum()),
        "stress_scores": scores(actual, stressed),
    }


if __name__ == "__main__":
    import json
    from .config import load_config
    from .intentrouting import fit_router, route
    from .validate import validated_inputs

    config = load_config()
    data, _, splits, frames, _ = validated_inputs(config)
    train = data.loc[splits["train"]]
    test = frames["router"]
    router = fit_router(train.q_render, train.intent, config)
    predicted, _ = route(router, test.q_render)
    print(json.dumps(assess(train, test, predicted, config["seed"]), indent=2))
