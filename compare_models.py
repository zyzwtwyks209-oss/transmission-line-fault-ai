"""Compare Random Forest, SVM and an ANN (MLP) on fault classification.

These are the three model families most often used in the transmission-line
fault-classification literature, so the research project compares them
directly instead of reporting one model in isolation.

Fairness rules used here:

* Identical data and identical train/test split for every model
  (6,000 samples, 75 % / 25 %, stratified, seed 42 -- the same split as
  ``train.py``).
* No hyperparameter tuning on the test set. The settings below are ordinary,
  documented defaults chosen before looking at the results.
* SVM and the MLP get standardised features (``StandardScaler`` fitted on the
  training data only, inside a pipeline); the random forest does not need it.

Run it with::

    python compare_models.py

The numbers it prints are the numbers quoted in the README. Remember what
they are: results on simplified simulated data (see "Limitations" in the
README), not field performance.
"""

from __future__ import annotations

import time

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from simulate import FEATURES, generate_dataset

SEED = 42


def load_split(samples_per_class: int = 1200, seed: int = SEED):
    """Return the same stratified 75/25 classification split as train.py."""
    rows = generate_dataset(samples_per_class=samples_per_class, seed=seed)
    x = np.array([[row[name] for name in FEATURES] for row in rows])
    y = np.array([row["fault_type"] for row in rows])
    return train_test_split(
        x, y, test_size=0.25, random_state=seed, stratify=y
    )


def build_models(seed: int = SEED) -> dict:
    """The three classifiers, with fixed, documented settings."""
    return {
        "Random Forest": RandomForestClassifier(
            n_estimators=300, random_state=seed, n_jobs=-1
        ),
        "SVM (RBF)": make_pipeline(
            StandardScaler(),
            SVC(kernel="rbf", C=10.0, gamma="scale", random_state=seed),
        ),
        "ANN (MLP)": make_pipeline(
            StandardScaler(),
            MLPClassifier(
                hidden_layer_sizes=(128, 64),
                activation="relu",
                max_iter=500,
                early_stopping=True,
                random_state=seed,
            ),
        ),
    }


def evaluate_models(models: dict, x_tr, x_te, y_tr, y_te) -> list[dict]:
    """Train every model on the same split and return honest test metrics."""
    results = []
    for name, model in models.items():
        start = time.perf_counter()
        model.fit(x_tr, y_tr)
        train_seconds = time.perf_counter() - start
        predicted = model.predict(x_te)
        results.append(
            {
                "model": name,
                "accuracy": accuracy_score(y_te, predicted),
                "macro_f1": f1_score(y_te, predicted, average="macro"),
                "errors": int(np.sum(predicted != y_te)),
                "test_samples": len(y_te),
                "train_seconds": train_seconds,
            }
        )
    return results


def main() -> None:
    x_tr, x_te, y_tr, y_te = load_split()
    print(f"Classification comparison: {len(y_tr)} train / {len(y_te)} test, "
          f"{len(FEATURES)} features, seed {SEED}\n")
    results = evaluate_models(build_models(), x_tr, x_te, y_tr, y_te)

    print(f"{'Model':<16s} {'Accuracy':>9s} {'Macro F1':>9s} "
          f"{'Errors':>12s} {'Train time':>11s}")
    print("-" * 62)
    for r in results:
        print(f"{r['model']:<16s} {r['accuracy'] * 100:8.2f}% "
              f"{r['macro_f1']:9.4f} "
              f"{r['errors']:5d}/{r['test_samples']:<6d} "
              f"{r['train_seconds']:9.2f} s")

    print(
        "\nNote: same data, same split, no tuning on the test set. Train time\n"
        "depends on the machine; the accuracy figures should not. These are\n"
        "simplified simulated data, where classification is genuinely easy --\n"
        "see 'Limitations' in the README before quoting any of these numbers."
    )


if __name__ == "__main__":
    main()
