# Changelog

## v1.1 — 2026-12-20

- **Model comparison (`compare_models.py`).** Random Forest, SVM (RBF) and an
  ANN (`MLPClassifier`) now run on identical data and the identical stratified
  75/25 split (seed 42), with no tuning on the test set. Actual test results
  on 1,500 unseen simulated samples: Random Forest 99.87 % (2 errors),
  ANN 99.67 % (5 errors), SVM 99.47 % (8 errors). Simplified simulated data —
  see "Limitations" in the README.
- **Tests (`tests/`).** Standard-library `unittest` checks for dataset
  balance, reproducibility, feature sanity, distance/resistance ranges and
  the shared comparison split. No new dependency.
- **ROADMAP.md** added: short, realistic next steps.
- README: clone URL fixed, comparison table and test command added.
- `simulate.py` and `train.py` unchanged; their published results still
  reproduce exactly.

## v1.0 — 2026-12-20

- First public release: symmetrical-components simulation of a 132 kV, 100 km
  overhead line (`simulate.py`) and Random Forest detection, classification
  and location (`train.py`). Classification 99.87 %, location MAE 6.08 km on
  simplified simulated data.
