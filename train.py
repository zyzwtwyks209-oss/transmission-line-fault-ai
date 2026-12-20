"""Detect, classify and locate transmission-line faults with scikit-learn.

Two models, trained on data from ``simulate.py``:

1. ``RandomForestClassifier`` -- NO_FAULT / LG / LL / LLG / LLL
   (detection and classification in one step)
2. ``RandomForestRegressor``  -- fault distance in km, trained on fault
   samples only

Run it with::

    pip install -r requirements.txt
    python train.py

The numbers printed by this script are the numbers quoted in the README.
The random seed is fixed, so you should get the same results.
"""

from __future__ import annotations

import numpy as np
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)
from sklearn.model_selection import train_test_split

from simulate import FAULT_TYPES, FEATURES, generate_dataset

SEED = 42


def main() -> None:
    rows = generate_dataset(samples_per_class=1200, seed=SEED)
    x = np.array([[row[name] for name in FEATURES] for row in rows])
    y_type = np.array([row["fault_type"] for row in rows])
    y_km = np.array([row["distance_km"] for row in rows])
    print(f"Dataset: {len(rows)} samples, {len(FEATURES)} features, "
          f"{len(FAULT_TYPES)} classes\n")

    # ------------------------------------------------------------------ #
    # 1. Detection + classification
    # ------------------------------------------------------------------ #
    x_tr, x_te, y_tr, y_te = train_test_split(
        x, y_type, test_size=0.25, random_state=SEED, stratify=y_type
    )
    classifier = RandomForestClassifier(
        n_estimators=300, random_state=SEED, n_jobs=-1
    ).fit(x_tr, y_tr)
    predicted = classifier.predict(x_te)

    print("=" * 62)
    print("1) FAULT DETECTION AND CLASSIFICATION")
    print("=" * 62)
    print(f"Test accuracy: {accuracy_score(y_te, predicted) * 100:.2f} %"
          f"   ({len(y_te)} unseen samples)\n")
    print(classification_report(y_te, predicted, labels=FAULT_TYPES, digits=3))
    print("Confusion matrix (rows = true, columns = predicted)")
    print("            " + "".join(f"{name:>10s}" for name in FAULT_TYPES))
    for name, line in zip(FAULT_TYPES, confusion_matrix(y_te, predicted, labels=FAULT_TYPES)):
        print(f"{name:10s}  " + "".join(f"{value:10d}" for value in line))

    print("\nFeature importance:")
    for name, score in sorted(
        zip(FEATURES, classifier.feature_importances_), key=lambda p: -p[1]
    ):
        print(f"  {name:8s} {score:.3f}")

    # ------------------------------------------------------------------ #
    # 2. Fault location (distance), fault samples only
    # ------------------------------------------------------------------ #
    is_fault = y_type != "NO_FAULT"
    x_f, km_f, type_f = x[is_fault], y_km[is_fault], y_type[is_fault]
    x_tr, x_te, km_tr, km_te, _, type_te = train_test_split(
        x_f, km_f, type_f, test_size=0.25, random_state=SEED, stratify=type_f
    )
    locator = RandomForestRegressor(
        n_estimators=300, random_state=SEED, n_jobs=-1
    ).fit(x_tr, km_tr)
    km_pred = locator.predict(x_te)

    print("\n" + "=" * 62)
    print("2) FAULT LOCATION  (100 km line, fault samples only)")
    print("=" * 62)
    print(f"MAE : {mean_absolute_error(km_te, km_pred):.2f} km")
    print(f"RMSE: {mean_squared_error(km_te, km_pred) ** 0.5:.2f} km")
    print(f"R^2 : {r2_score(km_te, km_pred):.3f}")
    print(f"Within +/-5 km : {np.mean(np.abs(km_te - km_pred) <= 5) * 100:.1f} % of faults")
    print(f"Within +/-10 km: {np.mean(np.abs(km_te - km_pred) <= 10) * 100:.1f} % of faults")
    print("\nMAE by fault type:")
    for name in FAULT_TYPES[1:]:
        mask = type_te == name
        print(f"  {name:4s} {mean_absolute_error(km_te[mask], km_pred[mask]):5.2f} km"
              f"   ({mask.sum()} samples)")

    print(
        "\nNote: distance is the hard part. A close fault through a large "
        "resistance\nlooks very much like a far fault through a small one when "
        "you only have\nRMS magnitudes from one end of the line. See "
        "'Limitations' in the README."
    )


if __name__ == "__main__":
    main()
