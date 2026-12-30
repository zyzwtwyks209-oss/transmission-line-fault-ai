# Changelog

## v1.5 — 2026-12-29

- **Figures (`figures.py` + `figures/`).** Three plots from the exact
  models and splits in `train.py` (seed 42) — confusion-matrix heatmap,
  true vs. predicted distance by fault type, and absolute location
  error against fault resistance with the per-band MAE overlaid —
  embedded in the README. Actual run reproduces the published numbers
  exactly: 99.87 % classification, 6.08 km location MAE, band MAEs
  4.46 / 4.52 / 8.29 / 12.65 / 10.16 km. The scatter shows the failure
  pattern plainly: close LG faults predicted far away. Simplified
  simulated data — see "Limitations" in the README.
- `matplotlib` added to `requirements.txt` (figures only).
- Tests: figure band-MAE helper and file list checks added (17 tests
  total, all passing).
- `simulate.py`, `train.py`, `compare_models.py` and `robustness.py`
  unchanged; their published results still reproduce exactly.

## v1.4 — 2026-12-27

- **Robustness for all three classifiers (`robustness.py`).** The
  fault-resistance-band and extra-noise breakdowns now cover the SVM and
  ANN from `compare_models.py` as well as the Random Forest — identical
  split, identical documented settings, seed 42; location stays Random
  Forest only. Actual run: below 100 Ω all three are at 99.77–100 %,
  but in the 100–200 Ω band (45 samples) Random Forest holds 97.78 %
  while SVM falls to 84.44 % and ANN to 88.89 % — the first place the
  three models actually separate. Under extra noise all three stay
  above 99.27 % even at 10 %. The 0 % noise row reproduces the headline
  accuracies (99.87 / 99.47 / 99.67 %) exactly. Simplified simulated
  data — see "Limitations" in the README.
- Tests: multi-model per-band accuracy check added (15 tests total, all
  passing).
- `simulate.py`, `train.py` and `compare_models.py` unchanged; their
  published results still reproduce exactly.

## v1.3 — 2026-12-25

- **Measurement-noise sweep (`robustness.py`).** Extra relative Gaussian
  noise added to the test features only (0 / 1 / 2 / 5 / 10 %, on top of
  the ~1 % instrument error already in `simulate.py`; models not
  retrained, seed 42). Actual run: classification 99.87 / 99.87 / 99.87 /
  99.73 / 99.73 % and location MAE 6.08 / 6.09 / 6.19 / 6.49 / 7.86 km.
  Classification is noise-tolerant here; location degrades clearly only
  at 10 %. The 0 % row reproduces the headline numbers exactly.
  Simplified simulated data — see "Limitations" in the README.
- Tests: noise identity/reproducibility/non-negativity checks added
  (14 tests total, all passing).
- `simulate.py`, `train.py` and `compare_models.py` unchanged; their
  published results still reproduce exactly.

## v1.2 — 2026-12-23

- **Robustness by fault resistance (`robustness.py`).** The exact models
  and splits from `train.py`, with test results broken down by
  fault-resistance band (1,200 fault test samples, seed 42). Actual run:
  classification 100.00 % / 99.77 % / 100.00 % / 100.00 % / 97.78 % and
  location MAE 4.46 / 4.52 / 8.29 / 12.65 / 10.16 km across the
  0.1–1 / 1–10 / 10–30 / 30–100 / 100–200 Ω bands. Location error roughly
  triples as resistance rises; classification only slips in the top band.
  Simplified simulated data — see "Limitations" in the README.
- Tests: band-boundary and per-band summary checks added (11 tests total).
- `simulate.py`, `train.py` and `compare_models.py` unchanged; their
  published results still reproduce exactly.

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
