# Roadmap

Short and realistic — I am a student, and this moves between lectures and
exams. Order matters more than dates.

## Next (small, on the current simulation)

1. **Robustness sweeps.** Fault resistance and measurement noise already vary
   per sample, but their effect has never been isolated. Re-run classification
   and location across fixed noise levels and fault-resistance bands, and
   report where each model (Random Forest / SVM / ANN) actually breaks —
   high-resistance LG faults are the expected weak point.
2. **Figures.** Confusion-matrix heatmap, true vs. predicted distance scatter,
   and location error against fault resistance, saved under `figures/` so the
   README shows the failure pattern instead of only quoting it.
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
