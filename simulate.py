"""Simplified fault simulation for an overhead transmission line.

The fault currents are calculated with symmetrical components, the standard
textbook method for unbalanced faults. This is intentionally *not* an
electromagnetic-transient (EMT) simulation: it gives steady-state, fundamental
frequency RMS voltages and currents at the relaying point, which is what most
distance relays and fault recorders report after phasor estimation.

System model (single line, one source, radial feed)
----------------------------------------------------
    source ---[relay]------ line, 100 km ------ load
                    ^
                    fault at distance d, through resistance Rf

* Nominal voltage      : 132 kV line-to-line, 50 Hz
* Positive-sequence    : z1 = 0.10 + j0.40 ohm/km   (typical overhead line)
* Zero-sequence        : z0 = 0.30 + j1.20 ohm/km   (about 3 x z1)
* Source impedance     : varied per sample, so the models see strong and
                         weak sources instead of one fixed network
* Fault resistance Rf  : 0.1 - 200 ohm for ground faults (a conductor on dry
                         sand or a tree really can be that resistive),
                         0.1 - 30 ohm for phase faults, log-uniform
* Fault distance       : 5 - 95 km
* Pre-fault load       : balanced, 150 - 600 A, power factor 0.85 - 0.98
* Measurement noise    : up to about 2 % on every RMS quantity

Fault types: NO_FAULT, LG (line-to-ground), LL (line-to-line),
LLG (double line-to-ground) and LLL (three-phase). The faulted phases are
rotated at random so a model cannot cheat by memorising "phase A is low".

Sequence-network equations used (V = phase voltage behind the source,
Z1/Z2/Z0 = source + line impedance up to the fault):

    LG : I1 = I2 = I0 = V / (Z1 + Z2 + Z0 + 3 Rf)
    LL : I1 = V / (Z1 + Z2 + Rf),          I2 = -I1, I0 = 0
    LLL: I1 = V / (Z1 + Rf),               I2 = I0 = 0
    LLG: I1 = V / (Z1 + Z2 (Z0 + 3 Rf) / (Z2 + Z0 + 3 Rf))
         I2 = -I1 (Z0 + 3 Rf) / (Z2 + Z0 + 3 Rf)
         I0 = -I1 Z2 / (Z2 + Z0 + 3 Rf)

Voltages at the relay are then V1 = V - I1 Z1s, V2 = -I2 Z2s, V0 = -I0 Z0s,
where Z1s/Z2s/Z0s are the source impedances only.
"""

from __future__ import annotations

import csv
import cmath
import math
import random

FAULT_TYPES = ["NO_FAULT", "LG", "LL", "LLG", "LLL"]

V_LL = 132e3                    # V, line-to-line
V_PHASE = V_LL / math.sqrt(3)   # V, line-to-neutral
LINE_LENGTH_KM = 100.0
Z1_PER_KM = 0.10 + 0.40j        # ohm/km
Z0_PER_KM = 0.30 + 1.20j        # ohm/km

# a = e^(j 120 degrees), the symmetrical-components operator
A = cmath.exp(2j * math.pi / 3)

FEATURES = [
    "Va_pu", "Vb_pu", "Vc_pu",      # RMS phase voltages, per unit
    "Ia_kA", "Ib_kA", "Ic_kA",      # RMS phase currents, kA
    "V0_pu", "I0_kA",               # zero-sequence magnitudes
    "V2_pu", "I2_kA",               # negative-sequence magnitudes
]


def _to_phases(x0: complex, x1: complex, x2: complex):
    """Sequence quantities -> (a, b, c) phase quantities."""
    return (
        x0 + x1 + x2,
        x0 + A**2 * x1 + A * x2,
        x0 + A * x1 + A**2 * x2,
    )


def simulate_one(fault_type: str, rng: random.Random) -> dict:
    """Return one labelled sample of relay RMS measurements."""
    if fault_type not in FAULT_TYPES:
        raise ValueError(f"unknown fault type: {fault_type}")

    # ---- network conditions for this sample -------------------------------
    v_source = V_PHASE * rng.uniform(0.95, 1.05)
    # Strong source = small impedance. X/R ratio kept in a realistic band.
    z1s = complex(rng.uniform(0.5, 2.0), rng.uniform(4.0, 15.0))
    z2s = z1s * rng.uniform(0.9, 1.1)
    z0s = complex(rng.uniform(1.0, 4.0), rng.uniform(8.0, 30.0))
    line_scale = rng.uniform(0.9, 1.1)          # line data is never exact
    z1_km, z0_km = Z1_PER_KM * line_scale, Z0_PER_KM * line_scale

    # Balanced pre-fault load current (positive sequence only)
    load_a = rng.uniform(150.0, 600.0)
    pf = rng.uniform(0.85, 0.98)
    i_load = load_a * cmath.exp(-1j * math.acos(pf))

    distance_km = 0.0
    rf = 0.0

    if fault_type == "NO_FAULT":
        i0 = i2 = 0j
        i1 = i_load
        v1 = v_source - i1 * z1s
        v0 = v2 = 0j
    else:
        distance_km = rng.uniform(5.0, 95.0)
        rf_max = 200.0 if fault_type in ("LG", "LLG") else 30.0
        rf = 10 ** rng.uniform(math.log10(0.1), math.log10(rf_max))
        z1 = z1s + distance_km * z1_km
        z2 = z2s + distance_km * z1_km     # z2 of a static line equals z1
        z0 = z0s + distance_km * z0_km

        if fault_type == "LG":
            i1 = i2 = i0 = v_source / (z1 + z2 + z0 + 3 * rf)
        elif fault_type == "LL":
            i1 = v_source / (z1 + z2 + rf)
            i2, i0 = -i1, 0j
        elif fault_type == "LLL":
            i1 = v_source / (z1 + rf)
            i2 = i0 = 0j
        else:  # LLG
            parallel = z2 * (z0 + 3 * rf) / (z2 + z0 + 3 * rf)
            i1 = v_source / (z1 + parallel)
            i2 = -i1 * (z0 + 3 * rf) / (z2 + z0 + 3 * rf)
            i0 = -i1 * z2 / (z2 + z0 + 3 * rf)

        i1 += i_load        # load current does not vanish during a fault
        v1 = v_source - i1 * z1s
        v2 = -i2 * z2s
        v0 = -i0 * z0s

    # A real line is never perfectly balanced or perfectly transposed, so
    # small zero- and negative-sequence quantities are always present.
    # Without this, "I0 is exactly zero" would give the fault type away.
    def residual(sigma: float) -> complex:
        return complex(rng.gauss(0.0, sigma), rng.gauss(0.0, sigma))

    i0 += residual(18.0)                    # A
    i2 += residual(25.0)                    # A
    v0 += residual(0.006 * V_PHASE)
    v2 += residual(0.008 * V_PHASE)

    voltages = list(_to_phases(v0, v1, v2))
    currents = list(_to_phases(i0, i1, i2))

    # Rotate the faulted phases: an LG fault is not always on phase A.
    shift = rng.randrange(3)
    voltages = voltages[-shift:] + voltages[:-shift] if shift else voltages
    currents = currents[-shift:] + currents[:-shift] if shift else currents

    def noisy(x: float, floor: float) -> float:
        """Instrument-transformer and phasor-estimation error, with a floor."""
        return max(0.0, x * (1.0 + rng.gauss(0.0, 0.01)) + rng.gauss(0.0, floor))

    row = {
        "Va_pu": noisy(abs(voltages[0]) / V_PHASE, 0.003),
        "Vb_pu": noisy(abs(voltages[1]) / V_PHASE, 0.003),
        "Vc_pu": noisy(abs(voltages[2]) / V_PHASE, 0.003),
        "Ia_kA": noisy(abs(currents[0]) / 1000.0, 0.012),
        "Ib_kA": noisy(abs(currents[1]) / 1000.0, 0.012),
        "Ic_kA": noisy(abs(currents[2]) / 1000.0, 0.012),
        "V0_pu": noisy(abs(v0) / V_PHASE, 0.003),
        "I0_kA": noisy(abs(i0) / 1000.0, 0.012),
        "V2_pu": noisy(abs(v2) / V_PHASE, 0.003),
        "I2_kA": noisy(abs(i2) / 1000.0, 0.012),
        "fault_type": fault_type,
        "distance_km": round(distance_km, 3),
        "fault_resistance_ohm": round(rf, 3),
    }
    return row


def generate_dataset(samples_per_class: int = 1200, seed: int = 42) -> list[dict]:
    """Balanced dataset: the same number of samples for every fault type."""
    rng = random.Random(seed)
    rows = [
        simulate_one(fault_type, rng)
        for fault_type in FAULT_TYPES
        for _ in range(samples_per_class)
    ]
    rng.shuffle(rows)
    return rows


def write_csv(rows: list[dict], path: str = "fault_data.csv") -> str:
    with open(path, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return path


if __name__ == "__main__":
    data = generate_dataset()
    print(f"{len(data)} samples written to {write_csv(data)}")
    for fault_type in FAULT_TYPES:
        example = next(r for r in data if r["fault_type"] == fault_type)
        print(
            f"{fault_type:8s} V(pu)={example['Va_pu']:.2f}/{example['Vb_pu']:.2f}/"
            f"{example['Vc_pu']:.2f}  I(kA)={example['Ia_kA']:.2f}/"
            f"{example['Ib_kA']:.2f}/{example['Ic_kA']:.2f}  "
            f"d={example['distance_km']:.0f} km  Rf={example['fault_resistance_ohm']:.1f} ohm"
        )
