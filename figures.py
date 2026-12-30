"""Figures for the README: where the models work and where they fail.

Three plots, all from the exact models and splits in ``train.py``
(seed 42, stratified 75/25, 300 trees) -- this script trains nothing
new and tunes nothing, it only draws the published results:

1. ``figures/confusion_matrix.png`` -- classifier test confusion matrix.
2. ``figures/location_scatter.png`` -- true vs. predicted fault distance,
   coloured by fault type, with the diagonal and +/-10 km lines.
3. ``figures/location_error_vs_resistance.png`` -- absolute location
   error against fault resistance (log scale), with the per-band MAE
   from ``robustness.py`` overlaid.

Simplified simulated data, like every number in this repository --
see "Limitations" in the README.

Run it with::

    python figures.py
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # headless: write files, never open a window
import matplotlib.pyplot as plt
import numpy as np
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import train_test_split

from robustness import RF_BANDS, summarise_by_band
from simulate import FAULT_TYPES, FEATURES, generate_dataset

SEED = 42
FIGURES_DIR = Path(__file__).resolve().parent / "figures"
FIGURE_FILES = (
    "confusion_matrix.png",
    "location_scatter.png",
    "location_error_vs_resistance.png",
)
# One colour per fault type, reused across plots.
TYPE_COLOURS = {"LG": "#c0392b", "LL": "#2471a3", "LLG": "#229954", "LLL": "#7d3c98"}


def mae_by_band(rf, abs_error_km) -> list[tuple[float, float]]:
    """(band centre in ohm, MAE in km) per non-empty resistance band.

    Band centres are geometric means, matching the log-spaced bands.
    """
    rows = summarise_by_band(rf, None, abs_error_km)
    return [
        ((low * high) ** 0.5, row["mae_km"])
        for (low, high), row in zip(RF_BANDS, rows)
        if row["samples"] and row["mae_km"] is not None
    ]


def plot_confusion_matrix(y_true, y_pred, path: Path) -> None:
    matrix = confusion_matrix(y_true, y_pred, labels=FAULT_TYPES)
    fig, ax = plt.subplots(figsize=(6, 5))
    image = ax.imshow(matrix, cmap="Blues")
    ax.set_xticks(range(len(FAULT_TYPES)), FAULT_TYPES)
    ax.set_yticks(range(len(FAULT_TYPES)), FAULT_TYPES)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title("Classification confusion matrix (test, seed 42)\n"
                 "simplified simulated data")
    threshold = matrix.max() / 2
    for i in range(len(FAULT_TYPES)):
        for j in range(len(FAULT_TYPES)):
            ax.text(j, i, str(matrix[i, j]), ha="center", va="center",
                    color="white" if matrix[i, j] > threshold else "black")
    fig.colorbar(image, ax=ax, shrink=0.85)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_location_scatter(km_true, km_pred, type_true, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    for name in FAULT_TYPES[1:]:
        mask = type_true == name
        ax.scatter(km_true[mask], km_pred[mask], s=10, alpha=0.55,
                   color=TYPE_COLOURS[name], label=name)
    ax.plot([0, 100], [0, 100], color="black", linewidth=1, label="exact")
    for offset in (-10, 10):
        ax.plot([0, 100], [offset, 100 + offset], color="grey",
                linewidth=0.8, linestyle="--")
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.set_xlabel("True distance (km)")
    ax.set_ylabel("Predicted distance (km)")
    ax.set_title("Fault location: true vs. predicted (test, seed 42)\n"
                 "dashed lines are +/-10 km; simplified simulated data")
    ax.legend(markerscale=2, fontsize=9)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_error_vs_resistance(rf, abs_error_km, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    ax.scatter(rf, abs_error_km, s=10, alpha=0.35, color="#2471a3",
               label="test faults")
    points = mae_by_band(rf, abs_error_km)
    ax.plot([p[0] for p in points], [p[1] for p in points], color="#c0392b",
            marker="o", linewidth=2, label="MAE per resistance band")
    for centre, mae in points:
        ax.annotate(f"{mae:.2f} km", (centre, mae), textcoords="offset points",
                    xytext=(0, 8), ha="center", fontsize=9, color="#c0392b")
    ax.set_xscale("log")
    ax.set_xlabel("Fault resistance (ohm, log scale)")
    ax.set_ylabel("Absolute location error (km)")
    ax.set_title("Location error grows with fault resistance\n"
                 "simplified simulated data")
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3, which="both")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main() -> None:
    rows = generate_dataset(samples_per_class=1200, seed=SEED)
    x = np.array([[row[name] for name in FEATURES] for row in rows])
    y_type = np.array([row["fault_type"] for row in rows])
    y_km = np.array([row["distance_km"] for row in rows])
    rf = np.array([row["fault_resistance_ohm"] for row in rows])
    FIGURES_DIR.mkdir(exist_ok=True)

    # Classification: identical split and model to train.py.
    x_tr, x_te, y_tr, y_te = train_test_split(
        x, y_type, test_size=0.25, random_state=SEED, stratify=y_type
    )
    classifier = RandomForestClassifier(
        n_estimators=300, random_state=SEED, n_jobs=-1
    ).fit(x_tr, y_tr)
    predicted = classifier.predict(x_te)
    accuracy = float(np.mean(predicted == y_te)) * 100
    plot_confusion_matrix(y_te, predicted, FIGURES_DIR / FIGURE_FILES[0])

    # Location: identical fault-only split and model to train.py.
    is_fault = y_type != "NO_FAULT"
    idx = np.arange(len(rows))[is_fault]
    tr, te = train_test_split(
        idx, test_size=0.25, random_state=SEED, stratify=y_type[idx]
    )
    locator = RandomForestRegressor(
        n_estimators=300, random_state=SEED, n_jobs=-1
    ).fit(x[tr], y_km[tr])
    km_pred = locator.predict(x[te])
    abs_error = np.abs(y_km[te] - km_pred)
    plot_location_scatter(y_km[te], km_pred, y_type[te],
                          FIGURES_DIR / FIGURE_FILES[1])
    plot_error_vs_resistance(rf[te], abs_error, FIGURES_DIR / FIGURE_FILES[2])

    print(f"Classification accuracy: {accuracy:.2f} % ({len(y_te)} test samples)")
    print(f"Location MAE: {abs_error.mean():.2f} km ({len(te)} test faults)")
    print("MAE by resistance band: "
          + ", ".join(f"{mae:.2f} km" for _, mae in mae_by_band(rf[te], abs_error)))
    for name in FIGURE_FILES:
        print(f"wrote figures/{name}")
    print("Note: simplified simulated data -- see 'Limitations' in the README.")


if __name__ == "__main__":
    main()
