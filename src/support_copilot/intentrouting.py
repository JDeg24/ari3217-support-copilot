import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split


def fit_router(texts, labels, config):
    """Fit the notebook's TF-IDF and logistic regression router."""
    vectorizer = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)
    classifier = LogisticRegression(
        C=config["logreg_c"], solver="saga", tol=1e-3, max_iter=300,
        random_state=config["seed"],
    )
    classifier.fit(vectorizer.fit_transform(texts), labels)
    return vectorizer, classifier


def route(router, texts):
    vectorizer, classifier = router
    probabilities = classifier.predict_proba(vectorizer.transform(texts))
    return classifier.classes_[probabilities.argmax(axis=1)], probabilities.max(axis=1)


def scores(y_true, y_pred):
    y_true = np.asarray(y_true)
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "macro-F1": f1_score(y_true, y_pred, labels=np.unique(y_true), average="macro"),
    }


def style_sweep(data, config):
    """Reproduce §3's diagnostic comparison on questions as shipped."""
    train, test = train_test_split(
        data.index.values, test_size=0.2, random_state=config["seed"], stratify=data.intent,
    )
    splits = [("none · random 80/20 split", train, test)]
    for style in config["style_sweep"]:
        has_style = data.styles.str.contains(style).to_numpy()
        splits.append((style, data.index[~has_style], data.index[has_style]))

    rows = []
    for style, train, test in splits:
        model = fit_router(data.loc[train, "question"], data.loc[train, "intent"], config)
        predicted, confidence = route(model, data.loc[test, "question"])
        rows.append({
            "held out": style, "train rows": len(train), "test rows": len(test),
            **scores(data.loc[test, "intent"], predicted), "mean confidence": confidence.mean(),
        })
    return pd.DataFrame(rows).set_index("held out")
