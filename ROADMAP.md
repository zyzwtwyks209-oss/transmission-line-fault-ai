# Roadmap

Short and realistic — I am a student, and this moves between lectures and
exams. Order matters more than dates.

## Next (small, on the current simulation)

1. **Robustness sweeps.** Fault-resistance bands done in v1.2
   (`robustness.py`): location MAE rises from 4.46 km (0.1–1 Ω) to
   12.65 km (30–100 Ω), classification only slips at 100–200 Ω (97.78 %).
   Extra measurement-noise levels done in v1.3: classification holds at
   99.73 % even with 10 % extra noise, location MAE rises 6.08 → 7.86 km.
   Still to do: the same breakdown for SVM / ANN, not just the random
   forest.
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
