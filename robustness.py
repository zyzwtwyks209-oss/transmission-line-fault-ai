"""Where do the models break? Performance by fault-resistance band.

The headline numbers in the README average over every fault resistance at
once, which hides the expected weak point: a high-resistance ground fault
barely disturbs the RMS magnitudes at the relay. This script reuses the
exact models and splits from ``train.py`` (same data, seed 42, stratified
75/25) and simply breaks the *test* results down by fault-resistance band:

* classification accuracy per band (fault samples only -- NO_FAULT has no
  fault resistance, so it is excluded here), and
* location MAE per band (the locator's own test split, as in train.py).

It then adds *extra* measurement noise to the test features only (the
training data already carries the ~1 % instrument error built into
``simulate.py``) at fixed levels, to see how much worse the instruments
could get before the models notice. The models are not retrained.

Since v1.4 the classification breakdowns (by band and by noise level)
cover all three classifiers from ``compare_models.py`` -- Random Forest,
SVM (RBF) and ANN (MLP) -- trained on the identical split with the
identical documented settings, so the robustness comparison is as fair
as the headline comparison. Location remains Random Forest only, as in
``train.py``.

Nothing is retrained differently and nothing is tuned; this is a reporting
step, not a new model. The numbers are still simplified simulated data --
see "Limitations" in the README.

Run it with::

    python robustness.py
"""

from __future__ import annotations

import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split

from compare_models import build_models
from simulate import FEATURES, generate_dataset

SEED = 42

# Log-spaced bands matching how fault resistance is sampled (log-uniform,
# 0.1-200 ohm for ground faults, 0.1-30 ohm for phase faults). The top two
# bands therefore contain ground faults (LG/LLG) only.
RF_BANDS = [(0.1, 1.0), (1.0, 10.0), (10.0, 30.0), (30.0, 100.0), (100.0, 200.0)]

# Extra relative (multiplicative) Gaussian noise added to test features
# only, on top of the instrument error already in simulate.py.
NOISE_LEVELS = (0.0, 0.01, 0.02, 0.05, 0.10)


def add_measurement_noise(x, level: float, seed: int = SEED):
    """Return ``x`` with extra relative Gaussian noise of std ``level``.

    Magnitudes cannot go negative, so results are clipped at zero. A level
    of 0 returns an unchanged copy, which makes the 0 % row of the sweep
    reproduce the headline test numbers exactly.
    """
    if level < 0:
        raise ValueError("noise level must be non-negative")
    x = np.asarray(x, dtype=float)
    if level == 0:
        return x.copy()
    rng = np.random.default_rng(seed)
    return np.clip(x * (1.0 + rng.normal(0.0, level, size=x.shape)), 0.0, None)


def band_index(rf_ohm: float) -> int:
    """Index of the resistance band containing ``rf_ohm`` (-1 if outside)."""
    for i, (low, high) in enumerate(RF_BANDS):
        # Last band is closed on both ends so Rf = 200 ohm is included.
        if low <= rf_ohm < high or (i == len(RF_BANDS) - 1 and rf_ohm == high):
            return i
    return -1


def summarise_by_band(rf, correct, abs_error_km) -> list[dict]:
    """Per-band counts, classification accuracy and location MAE.

    ``correct`` / ``abs_error_km`` may be ``None`` when a task has no
    prediction for these samples; the corresponding field is then None.
    """
    rf = np.asarray(rf, dtype=float)
    rows = []
    for i, (low, high) in enumerate(RF_BANDS):
        mask = np.array([band_index(value) == i for value in rf])
        rows.append(
            {
                "band": f"{low:g}-{high:g}",
                "samples": int(mask.sum()),
                "accuracy": (
                    float(np.mean(np.asarray(correct)[mask]))
                    if correct is not None and mask.any()
                    else None
                ),
                "mae_km": (
                    float(np.mean(np.asarray(abs_error_km, dtype=float)[mask]))
                    if abs_error_km is not None and mask.any()
                    else None
                ),
            }
        )
    return rows


def accuracy_by_band(rf, y_true, predictions_by_model: dict) -> list[dict]:
    """Per-band classification accuracy for several models at once.

    ``predictions_by_model`` maps a model name to its predictions for the
    same samples as ``rf`` / ``y_true``. Returns one row per band with
    ``samples`` and an ``accuracy`` dict keyed by model name (None for a
    band with no samples).
    """
    y_true = np.asarray(y_true)
    rows = []
    for i, (low, high) in enumerate(RF_BANDS):
        mask = np.array([band_index(value) == i for value in rf])
        rows.append(
            {
                "band": f"{low:g}-{high:g}",
                "samples": int(mask.sum()),
                "accuracy": {
                    name: (
                        float(np.mean(np.asarray(pred)[mask] == y_true[mask]))
                        if mask.any()
                        else None
                    )
                    for name, pred in predictions_by_model.items()
                },
            }
        )
    return rows


def main() -> None:
    rows = generate_dataset(samples_per_class=1200, seed=SEED)
    x = np.array([[row[name] for name in FEATURES] for row in rows])
    y_type = np.array([row["fault_type"] for row in rows])
    y_km = np.array([row["distance_km"] for row in rows])
    rf = np.array([row["fault_resistance_ohm"] for row in rows])

    # --- classification: identical split and model to train.py -----------
    idx = np.arange(len(rows))
    tr, te = train_test_split(
        idx, test_size=0.25, random_state=SEED, stratify=y_type
    )
    # All three classifiers from compare_models.py, identical settings;
    # its Random Forest is the same model train.py uses.
    classifiers = {
        name: model.fit(x[tr], y_type[tr])
        for name, model in build_models(SEED).items()
    }
    class_te = te
    fault_te = te[y_type[te] != "NO_FAULT"]
    class_rows = accuracy_by_band(
        rf[fault_te],
        y_type[fault_te],
        {name: m.predict(x[fault_te]) for name, m in classifiers.items()},
    )

    # --- location: identical fault-only split and model to train.py ------
    fault_idx = idx[y_type != "NO_FAULT"]
    tr, te = train_test_split(
        fault_idx, test_size=0.25, random_state=SEED, stratify=y_type[fault_idx]
    )
    locator = RandomForestRegressor(
        n_estimators=300, random_state=SEED, n_jobs=-1
    ).fit(x[tr], y_km[tr])
    loc_te = te
    abs_error = np.abs(y_km[te] - locator.predict(x[te]))
    loc_rows = summarise_by_band(rf[te], None, abs_error)

    print("Performance by fault-resistance band (seed 42, test samples only)")
    print("Classification: fault samples from the classifier test split;")
    print("location: the locator's own fault-only test split (as train.py).")
    print("Bands above 30 ohm contain ground faults (LG/LLG) only.\n")
    names = list(classifiers)
    print(f"{'Rf band (ohm)':<16s} {'Class. samples':>15s} "
          + " ".join(f"{name:>14s}" for name in names)
          + f" {'Loc. samples':>13s} {'Loc. MAE':>10s}")
    print("-" * 96)
    for c, loc in zip(class_rows, loc_rows):
        acc = " ".join(
            f"{c['accuracy'][name] * 100:>13.2f}%" for name in names
        )
        print(f"{c['band']:<16s} {c['samples']:>15d} {acc} "
              f"{loc['samples']:>13d} {loc['mae_km']:>8.2f} km")
    print("\nExtra measurement noise on test features only (models not "
          "retrained;\nnoise is on top of the ~1% instrument error already "
          "in simulate.py).\nClassification accuracy is over all classes; "
          "location MAE is Random Forest only:")
    print(f"{'Extra noise':<16s} "
          + " ".join(f"{name:>14s}" for name in names)
          + f" {'Loc. MAE':>10s}")
    print("-" * 76)
    for level in NOISE_LEVELS:
        # A distinct fixed seed per level keeps the sweep reproducible
        # without reusing the same noise pattern at every level.
        seed = SEED + int(level * 1000)
        noisy_class = add_measurement_noise(x[class_te], level, seed=seed)
        acc = " ".join(
            f"{np.mean(m.predict(noisy_class) == y_type[class_te]) * 100:>13.2f}%"
            for m in classifiers.values()
        )
        noisy_loc = add_measurement_noise(x[loc_te], level, seed=seed)
        mae = np.mean(np.abs(y_km[loc_te] - locator.predict(noisy_loc)))
        print(f"{level * 100:>13.0f} % {acc} {mae:>8.2f} km")
    print(
        "\nNote: simplified simulated data, same caveat as every number in "
        "this\nrepository -- see 'Limitations' in the README."
    )


if __name__ == "__main__":
    main()
