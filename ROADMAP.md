# Roadmap

Short and realistic — I am a student, and this moves between lectures and
exams. Order matters more than dates.

## Next (small, on the current simulation)

1. **Robustness sweeps — done.** Fault-resistance bands in v1.2
   (`robustness.py`): location MAE rises from 4.46 km (0.1–1 Ω) to
   12.65 km (30–100 Ω). Extra measurement-noise levels in v1.3:
   classification holds at 99.73 % even with 10 % extra noise, location
   MAE rises 6.08 → 7.86 km. SVM / ANN breakdown added in v1.4: all
   three models are near-perfect below 100 Ω and under noise, but at
   100–200 Ω the forest holds 97.78 % against SVM 84.44 % and ANN
   88.89 % (45 samples).
2. **Figures — done (v1.5).** Confusion-matrix heatmap, true vs. predicted
   distance scatter, and location error against fault resistance in
   `figures/` (`figures.py`), embedded in the README so it shows the
   failure pattern instead of only quoting it.
3. **Phasor angles as features.** Magnitudes only is the biggest known cause
   of location error; add angles (or real/imaginary parts) and measure how
   much of the 6.08 km MAE disappears.

## After exams (bigger)

4. **MATLAB/Simulink data.** Replace the analytical simulation with an EMT
   model including line capacitance, transients and CT saturation, export the
   same feature set, and re-run the identical comparison — the honest test of
   whether these numbers survive better physics.
5. **Classical baseline.** A single-ended impedance-based fault locator on
   identical data, so the ML results have something real to beat.
6. **Two-ended measurements**, then wavelet/high-frequency features if the
   Simulink waveforms justify them.
7. **Real COMTRADE records** if I can obtain any, published either way.

## Not planned

- Claims of field readiness. Nothing here is validated for protection
  decisions, and no accuracy figure from simulation will be presented as one.
