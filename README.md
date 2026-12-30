# Transmission Line Fault AI

AI-based **detection, classification and location of faults on an overhead
transmission line**, using only the RMS voltages and currents measured at one
end of the line.

I am an electrical engineering student in Sudan, and this is the code behind
my research project. I am building it in the open because practical,
reproducible examples of this problem are hard to find: most papers report an
accuracy figure, but not the data, the network parameters, or the code that
produced them. Here everything is in the repository and the results below are
exactly what `python train.py` prints.

## The problem

When a fault happens on a long overhead line, the relay trips in a few cycles,
but somebody still has to find the fault. On a 100 km line crossing open
country that can mean hours of patrolling. Three questions matter:

1. **Is there a fault at all?** (detection)
2. **What kind is it?** — line-to-ground (LG), line-to-line (LL), double
   line-to-ground (LLG) or three-phase (LLL). The type tells the crew what to
   expect and which phases are involved.
3. **Where is it?** — the distance from the substation, in kilometres.

Distance relays already estimate this from apparent impedance, but that
estimate degrades with fault resistance, load current and inaccurate line
data. This project asks how far a simple machine-learning model gets with the
same measurements, and where it fails.

## Approach

**Data (`simulate.py`).** There is no public dataset of Sudanese transmission
faults, so the data is simulated with symmetrical components — the standard
textbook method for unbalanced faults — rather than invented at random.

| Parameter | Value |
|---|---|
| Nominal voltage | 132 kV, 50 Hz |
| Line length | 100 km, radial feed, one source |
| Positive-sequence impedance | 0.10 + j0.40 Ω/km |
| Zero-sequence impedance | 0.30 + j1.20 Ω/km |
| Fault distance | 5–95 km |
| Fault resistance | 0.1–200 Ω (ground faults), 0.1–30 Ω (phase faults), log-uniform |
| Source impedance | varied per sample (strong and weak sources) |
| Pre-fault load | 150–600 A, power factor 0.85–0.98 |
| Line data error | ±10 % |
| Standing unbalance | small zero- and negative-sequence residuals |
| Measurement error | ~1 % plus an absolute floor |

The faulted phases are rotated at random, so the model cannot learn
"phase A is low, therefore LG". Standing unbalance is included for the same
reason: in a perfectly balanced simulation `I0 = 0` gives the fault type away
for free, and that never happens on a real line.

Each sample is 10 features — the three RMS phase voltages (pu), the three RMS
phase currents (kA), and the zero- and negative-sequence voltage and current
magnitudes — plus the fault type, distance and fault resistance.

**Models (`train.py`).** Two scikit-learn random forests:

1. `RandomForestClassifier` for detection and classification (5 classes,
   including `NO_FAULT`)
2. `RandomForestRegressor` for fault distance, trained on fault samples only

6,000 samples (1,200 per class), 75 % train / 25 % test, stratified, fixed
seed.

## Results

From an actual run of `python train.py` (seed 42):

### Detection and classification — 99.87 % on 1,500 unseen samples

| Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| NO_FAULT | 1.000 | 1.000 | 1.000 | 300 |
| LG | 1.000 | 1.000 | 1.000 | 300 |
| LL | 0.997 | 0.997 | 0.997 | 300 |
| LLG | 0.997 | 0.997 | 0.997 | 300 |
| LLL | 1.000 | 1.000 | 1.000 | 300 |

Only 2 of 1,500 samples were wrong, both between LL and LLG — which is the
expected confusion, because an LLG fault through a very large ground
resistance is electrically almost an LL fault.

![Classification confusion matrix](figures/confusion_matrix.png)

Please read that number carefully. Classification from sequence quantities is
genuinely an easy problem *in simulation*, and 99.87 % here is **not** a claim
about field performance. See [Limitations](#limitations).

### Model comparison — Random Forest vs SVM vs ANN

`compare_models.py` runs the three model families most common in this
literature on identical data and the identical stratified split, with no
hyperparameter tuning on the test set (SVM and ANN get standardised features
inside a pipeline; the forest does not need it). From an actual run, seed 42,
1,500 unseen samples:

| Model | Accuracy | Macro F1 | Errors |
|---|---|---|---|
| Random Forest (300 trees) | 99.87 % | 0.9987 | 2 / 1,500 |
| ANN (MLP, 128–64) | 99.67 % | 0.9967 | 5 / 1,500 |
| SVM (RBF, C = 10) | 99.47 % | 0.9947 | 8 / 1,500 |

The honest reading: on simplified simulated data all three nearly saturate,
so this table does **not** prove the random forest is the best method for a
real line — it shows classification is easy here and the interesting
differences will only appear under harder conditions (higher noise,
high-resistance faults, EMT data). That is exactly what the robustness sweeps
in [ROADMAP.md](ROADMAP.md) are for.

### Fault location — MAE 6.08 km on a 100 km line

| Metric | Value |
|---|---|
| MAE | 6.08 km |
| RMSE | 9.52 km |
| R² | 0.867 |
| Within ±5 km | 59.7 % of faults |
| Within ±10 km | 82.8 % of faults |

| Fault type | MAE |
|---|---|
| LG | 10.14 km |
| LL | 3.79 km |
| LLG | 3.31 km |
| LLL | 7.10 km |

Location is the hard part, and the pattern is informative: LG faults are the
worst by far, because their fault resistance ranges up to 200 Ω and a close
fault through a large resistance looks very much like a far fault through a
small one when all you have is RMS magnitudes from one end. LL and LLG do
better because the negative- and zero-sequence quantities carry extra
information about where the unbalance is.

![True vs. predicted fault distance](figures/location_scatter.png)

### Robustness by fault resistance — where it actually breaks

`robustness.py` reuses the exact split from `train.py` and breaks the test
results down by fault-resistance band (1,200 fault test samples, seed 42;
bands above 30 Ω contain ground faults, LG/LLG, only). Classification is
shown for all three models from `compare_models.py`, trained on the
identical split with the identical settings; location MAE is the Random
Forest locator from `train.py`. From an actual run:

| Fault resistance | Samples | Random Forest | SVM (RBF) | ANN (MLP) | Location MAE |
|---|---|---|---|---|---|
| 0.1–1 Ω | 411 | 100.00 % | 100.00 % | 100.00 % | 4.46 km |
| 1–10 Ω | 429 | 99.77 % | 99.77 % | 100.00 % | 4.52 km |
| 10–30 Ω | 210 | 100.00 % | 100.00 % | 100.00 % | 8.29 km |
| 30–100 Ω | 105 | 100.00 % | 100.00 % | 100.00 % | 12.65 km |
| 100–200 Ω | 45 | 97.78 % | 84.44 % | 88.89 % | 10.16 km |

The pattern is the honest one: below 100 Ω all three classifiers are
effectively perfect, so the headline comparison above cannot separate
them — the difference only appears in the highest-resistance band, where
the SVM and ANN drop to 84.44 % and 88.89 % while the forest holds
97.78 % (on only 45 samples, so read the gap as a direction, not a
precise ranking). Location error roughly triples as fault resistance
rises — a close, resistive fault and a far, solid one produce similar RMS
magnitudes at one line end. The weighted average of the MAE column is the
6.08 km headline above. Same caveat as every number here: simplified
simulated data, see Limitations.

![Location error against fault resistance](figures/location_error_vs_resistance.png)

`robustness.py` also adds *extra* measurement noise to the test features
only (on top of the ~1 % instrument error already built into `simulate.py`;
models not retrained, seed 42). From an actual run:

| Extra noise | Random Forest | SVM (RBF) | ANN (MLP) | Location MAE |
|---|---|---|---|---|
| 0 % | 99.87 % | 99.47 % | 99.67 % | 6.08 km |
| 1 % | 99.87 % | 99.47 % | 99.67 % | 6.09 km |
| 2 % | 99.87 % | 99.47 % | 99.60 % | 6.19 km |
| 5 % | 99.73 % | 99.60 % | 99.33 % | 6.49 km |
| 10 % | 99.73 % | 99.33 % | 99.27 % | 7.86 km |

Classification barely notices even 10 % extra noise, for any of the three
models; location is the sensitive one, and its error only grows clearly
at 10 %. The 0 % row reproduces the headline numbers exactly, as it
should.

## How to run

```bash
git clone https://github.com/zyzwtwyks209-oss/transmission-line-fault-ai.git
cd transmission-line-fault-ai
pip install -r requirements.txt

python simulate.py        # writes fault_data.csv (6,000 samples) and prints examples
python train.py           # trains both models and prints the results above
python compare_models.py  # Random Forest vs SVM vs ANN, same split
python robustness.py      # by fault-resistance band + extra-noise sweep
python figures.py         # regenerates the three figures above into figures/

python -m unittest discover -s tests -v   # basic tests
```

Python 3.10+, `numpy`, `scikit-learn` and `matplotlib` (figures only). No GPU,
no large download; the whole thing runs in well under a minute on an ordinary
laptop.

To experiment, change the constants at the top of `simulate.py` (voltage level,
line length, impedances) or call
`generate_dataset(samples_per_class=..., seed=...)` yourself.

## Limitations

Stated plainly, because they are the difference between this and a relay:

- **Simulated, simplified data.** Symmetrical components give steady-state
  fundamental-frequency phasors. There are no transients, no decaying DC
  offset, no travelling waves, no line capacitance or shunt admittance, no
  mutual coupling from a parallel circuit, and no CT saturation.
- **One radial line, one source.** No infeed from the far end, no meshed
  network, no series compensation, no tapped load.
- **Magnitudes only.** Phase angles are discarded, which is exactly the
  information a distance relay uses to separate fault resistance from line
  reactance. This is the single biggest reason location error is as large as
  it is.
- **No real fault records have been tested.** Nothing here has been validated
  against COMTRADE files from an actual substation, and it must not be used
  for protection decisions.
- **Balanced classes.** Real fault statistics are dominated by LG faults;
  a deployed model would need class weighting and a cost for false trips.

## Roadmap

The short, current version — robustness sweeps, figures, then MATLAB/Simulink
data after exams — is in [ROADMAP.md](ROADMAP.md), and changes are logged in
[CHANGELOG.md](CHANGELOG.md). The longer direction:

1. Add phasor angles (or real/imaginary parts) as features and measure how much
   of the location error disappears.
2. Replace the analytical simulation with an EMT model (MATLAB/Simulink or
   PSCAD) including line capacitance, transients and CT saturation, and export
   the same feature set.
3. Two-ended measurements, and a comparison against a classical single-ended
   impedance-based fault locator on identical data.
4. Wavelet / high-frequency features from the raw waveform, and a small neural
   network alongside the random forest.
5. Test on real COMTRADE fault records if I can obtain any, and publish the
   results either way.

## Contributing

Issues and pull requests are welcome, especially from other students working on
power-system protection. If you find an error in the sequence-network equations
in `simulate.py`, please open an issue — correctness of the physics matters more
to me than the accuracy figure.

## Author

**zezk** — electrical engineering student, Sudan. Interested in power systems,
control and applying machine learning to real grid problems.

## Licence

MIT — see [LICENSE](LICENSE). Use it for coursework, research or your own
project; a link back is appreciated but not required.
