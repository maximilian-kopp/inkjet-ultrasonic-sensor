#!/usr/bin/env python3
"""Checks on numbers stated in the current inkjet SHM manuscript CSVs.

Current manuscript (under review, Meas. Sci. Technol., MST v1, 30 Nov 2026):
Desktop-inkjet-printed PVDF receivers for ultrasonic time-of-flight defect
localization on metal plates and curved walls.

This script does not digitize plots. It verifies arithmetic that can be
formed from tabulated or in-text values in the current manuscript: Table 1
impedances, Table 2 forward delays at the nominal hole centre, the
least-squares fits for layouts A and 1, and the Sensor 2 inconsistency
that excludes layouts 2 and 3.

Usage, from the repo root:

    python src/reproduce_inkjet_results.py
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"

U_MM_PER_US = 5.0  # 5000 m/s, as assumed in the manuscript
NOMINAL = np.array([0.0, -101.6])


def load_table(path: Path) -> list[dict]:
    with path.open(newline="") as f:
        return list(csv.DictReader((ln for ln in f if not ln.startswith("#"))))


def residuals(D, S, sensors, dts_us, dtS_us=None, u=U_MM_PER_US):
    D = np.asarray(D, float)
    S = np.asarray(S, float)
    res = []
    for M, dt in zip(sensors, dts_us):
        M = np.asarray(M, float)
        pred = (np.linalg.norm(D - S) + np.linalg.norm(D - M) - np.linalg.norm(S - M)) / u
        res.append(pred - dt)
    if dtS_us is not None:
        res.append(2 * np.linalg.norm(D - S) / u - dtS_us)
    return np.array(res)


def fit(src, sensors, dts_us, dtS_us, x0, u=U_MM_PER_US, niter=80):
    D = np.array(x0, float)
    S = np.array(src, float)
    for _ in range(niter):
        r = residuals(D, S, sensors, dts_us, dtS_us, u)
        J = np.zeros((len(r), 2))
        for k in range(2):
            e = np.zeros(2)
            e[k] = 1e-8
            J[:, k] = (residuals(D + e, S, sensors, dts_us, dtS_us, u) - r) / 1e-8
        step, *_ = np.linalg.lstsq(J, -r, rcond=None)
        D = D + step
        if np.linalg.norm(step) < 1e-14:
            break
    r = residuals(D, S, sensors, dts_us, dtS_us, u)
    rms = float(np.sqrt(np.mean(r**2)))
    return D, r, rms


def predicted_delays(src, sensors, D=NOMINAL, u=U_MM_PER_US):
    S = np.asarray(src, float)
    D = np.asarray(D, float)
    dtS = 2 * np.linalg.norm(D - S) / u
    dts = [
        (np.linalg.norm(D - S) + np.linalg.norm(D - np.asarray(M, float)) - np.linalg.norm(S - np.asarray(M, float))) / u
        for M in sensors
    ]
    return dtS, dts[0], dts[1]


def main() -> int:
    table1 = load_table(DATA / "inkjet-table1-acoustic-impedance.csv")
    table2 = load_table(DATA / "inkjet-table2-plate-localization.csv")

    print("Current inkjet manuscript: stated-number checks")
    print("-----------------------------------------------")
    print()

    print("Table 1: Z = ρ cL (handbook values, reported rounding)")
    z_ok = True
    for row in table1:
        rho = float(row["density_kg_m3"])
        cL = float(row["cL_m_s"])
        z_stated = float(row["Z_kg_m2_s"])
        z_calc = rho * cL
        # Match the manuscript's reported precision (3 significant figures
        # in scientific notation, or 4.15e2 for air).
        if z_stated >= 1e3:
            z_round = float(f"{z_calc:.3e}")
        else:
            z_round = float(f"{z_calc:.3e}")
        match = abs(z_round - z_stated) / z_stated < 0.005
        z_ok = z_ok and match
        print(
            f"  {row['material']}: ρ cL = {z_calc:.4e}, "
            f"stated {z_stated:.3e}, match={match}"
        )
    print()

    print("Table 2: forward delays at the nominal hole centre (0, −101.6) mm")
    print(f"  Assumed wave speed u = {U_MM_PER_US:.1f} mm/µs (5000 m/s).")
    delay_ok = True
    fits_ok = True
    exclude_ok = True
    layout_fits = {}
    for row in table2:
        name = row["layout"]
        src = (float(row["source_x_mm"]), float(row["source_y_mm"]))
        m1 = (float(row["sensor1_x_mm"]), float(row["sensor1_y_mm"]))
        m2 = (float(row["sensor2_x_mm"]), float(row["sensor2_y_mm"]))
        rec = (
            float(row["recorded_dtS_us"]),
            float(row["recorded_dt1_us"]),
            float(row["recorded_dt2_us"]),
        )
        stated_pred = (
            float(row["predicted_dtS_us"]),
            float(row["predicted_dt1_us"]),
            float(row["predicted_dt2_us"]),
        )
        pred = predicted_delays(src, [m1, m2])
        pred_match = all(abs(a - b) < 0.015 for a, b in zip(pred, stated_pred))
        delay_ok = delay_ok and pred_match
        print(
            f"  Layout {name}: predicted ({pred[0]:.2f}, {pred[1]:.2f}, {pred[2]:.2f}) µs "
            f"stated ({stated_pred[0]:.2f}, {stated_pred[1]:.2f}, {stated_pred[2]:.2f}) µs "
            f"match={pred_match}"
        )

        if row["used_for_position_estimate"] == "yes":
            D, r, rms = fit(src, [m1, m2], rec[1:], rec[0], (0.0, -101.6))
            dist = float(np.linalg.norm(D - NOMINAL))
            stated_xy = (float(row["fitted_x_mm"]), float(row["fitted_y_mm"]))
            stated_dist = float(row["distance_from_nominal_mm"])
            stated_rms = float(row["rms_residual_us"])
            xy_match = abs(round(D[0], 2) - stated_xy[0]) < 1e-9 and abs(round(D[1], 2) - stated_xy[1]) < 1e-9
            dist_match = abs(round(dist, 2) - stated_dist) < 1e-9
            rms_match = abs(round(rms, 2) - stated_rms) < 1e-9
            ok = xy_match and dist_match and rms_match
            fits_ok = fits_ok and ok
            layout_fits[name] = (D, dist, rms)
            print(
                f"    fit unrounded ({D[0]:.4f}, {D[1]:.4f}) mm, "
                f"rounded ({round(D[0], 2):.2f}, {round(D[1], 2):.2f}) mm "
                f"stated {stated_xy}; distance {dist:.4f} mm stated {stated_dist} mm; "
                f"RMS {rms:.4f} µs stated {stated_rms} µs; match={ok}"
            )
        else:
            pred_s2 = pred[2]
            rec_s2 = rec[2]
            discrepancy = rec_s2 - pred_s2
            # Manuscript: recorded 25.80 and 26.10 µs vs predicted 46.79 µs,
            # approximately 21 µs.
            close_to_21 = abs(abs(discrepancy) - 21.0) < 1.0
            exclude_ok = exclude_ok and close_to_21
            print(
                f"    Sensor 2 recorded {rec_s2:.2f} µs vs predicted {pred_s2:.2f} µs "
                f"(Δ = {discrepancy:.2f} µs, approximately 21 µs: {close_to_21}); excluded"
            )
    print()

    print("Relative error and supporting checks")
    rel_ok = True
    if "A" in layout_fits and "1" in layout_fits:
        dA = layout_fits["A"][1]
        d1 = layout_fits["1"][1]
        rel_A = dA / 101.6 * 100
        rel_1 = d1 / 101.6 * 100
        # Approximately 1 %; never report as below 1 %.
        both_approx_1 = 0.5 <= rel_A <= 1.5 and 0.5 <= rel_1 <= 1.5
        rel_ok = both_approx_1
        print(f"  Layout A: {dA:.2f} mm / 101.6 mm = {rel_A:.2f} %")
        print(f"  Layout 1: {d1:.2f} mm / 101.6 mm = {rel_1:.2f} %")
        print("  Manuscript wording: approximately 1 % of the 101.6 mm source–hole distance (~1 %).")
        print(f"  Both are approximately 1 %: {both_approx_1}")
    print()

    # Implied speeds from layouts 2 and 3 pulse-echo delays at the nominal hole.
    print("§4.6 supporting arithmetic")
    speed_ok = True
    implied = []
    for row in table2:
        if row["layout"] in {"2", "3"}:
            src = np.array([float(row["source_x_mm"]), float(row["source_y_mm"])])
            dtS = float(row["recorded_dtS_us"])
            u = 2 * np.linalg.norm(NOMINAL - src) / dtS
            implied.append(u)
            print(f"  Layout {row['layout']} pulse–echo implied speed: {u:.3f} mm/µs")
    if implied:
        in_range = 5.065 <= min(implied) <= max(implied) <= 5.095
        # Manuscript states 5.07–5.09 mm µs−1.
        rounded = (round(min(implied), 2), round(max(implied), 2))
        range_match = rounded == (5.07, 5.09) or rounded == (5.09, 5.07)
        # min is 5.07, max is 5.09
        range_match = round(min(implied), 2) == 5.07 and round(max(implied), 2) == 5.09
        speed_ok = in_range and range_match
        print(f"  Stated range 5.07–5.09 mm/µs; match={range_match}")
    pe = {}
    for row in table2:
        pe[row["layout"]] = float(row["recorded_dtS_us"])
    d_A1 = abs(pe["A"] - pe["1"])
    d_23 = abs(pe["2"] - pe["3"])
    pe_ok = abs(d_A1 - 0.1) < 1e-9 and abs(d_23 - 0.3) < 1e-9
    print(f"  Pulse–echo difference A vs 1: {d_A1:.1f} µs (stated 0.1 µs), 2 vs 3: {d_23:.1f} µs (stated 0.3 µs); match={pe_ok}")
    print()

    ok = z_ok and delay_ok and fits_ok and exclude_ok and rel_ok and speed_ok and pe_ok
    print(
        "RESULT:",
        "PASS (Table 1 impedances, Table 2 delays and layout A/1 fits, "
        "excluded-layout discrepancy, and §4.6 arithmetic match the current manuscript)."
        if ok
        else "FAIL",
    )
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
