#!/usr/bin/env python3
"""Back-of-envelope model of a printed PVDF element read by an oscilloscope.

Companion to the blog post "Printing PVDF Ultrasonic Sensors on a Desktop
Inkjet" (https://maxkopptech.com/printing-pvdf-ultrasonic-sensors-on-a-desktop-inkjet/).
Every parameter below is an ILLUSTRATIVE assumption (typical datasheet-order
values for PVDF), not a measurement of a device in this project. Edit the
constants to see how the conclusions move.

Model:
  * The element is a parallel-plate capacitor Cs = eps0 * eps_r * A / t that
    also generates a voltage when strained.
  * The cable (Cc) and the instrument input (Rin || Cin) load it. The voltage
    seen by the instrument is the open-circuit voltage times the capacitive
    divider Cs / (Cs + Cc + Cin); the high-pass corner is
    1 / (2 pi Rin (Cs + Cc + Cin)).
  * For a film much thinner than the wavelength bonded to a surface, the film
    follows the surface strain. Open-circuit voltage V = g31 * T * t, where
    T = E * strain is the stress along the film and strain = k * displacement
    for a travelling wave (k = 2 pi / wavelength).
  * A sensor of length L averages the strain over its length: factor
    sin(kL/2) / (kL/2).
  * Surface acceleration of a sinusoidal displacement is omega^2 * displacement
    (relevant to a contact-separation, triboelectric element).
"""

from __future__ import annotations

import math

EPS0 = 8.8541878128e-12  # F/m

# --- illustrative assumptions (from the blog post) -------------------------
T_FILM = 28e-6        # film thickness, m
EPS_R = 12.0          # relative permittivity of PVDF
SIDE = 10e-3          # electrode overlap, m (square)
C_CABLE = 100e-12     # ~1 m coax, F
R_IN = 1e6            # instrument input resistance, ohm
C_IN = 15e-12         # instrument input capacitance, F
FREQ = 50e3           # illustrative drive frequency, Hz
SPEED = 5000.0        # illustrative wave speed, m/s
DISPLACEMENT = 1e-9   # illustrative surface displacement amplitude, m
G31 = 0.22            # V m / N
YOUNG = 3e9           # Pa
SHEET_R = 2.0         # ohm / square after sintering (illustrative)
TRACE_W = 0.5e-3      # m
TRACE_L = 50e-3       # m


def capacitance(side: float, t: float = T_FILM, eps_r: float = EPS_R) -> float:
    return EPS0 * eps_r * side * side / t


def divider(cs: float, cc: float = C_CABLE, cin: float = C_IN) -> float:
    return cs / (cs + cc + cin)


def corner_hz(cs: float, cc: float = C_CABLE, cin: float = C_IN, rin: float = R_IN) -> float:
    return 1.0 / (2.0 * math.pi * rin * (cs + cc + cin))


def reactance(c: float, f: float = FREQ) -> float:
    return 1.0 / (2.0 * math.pi * f * c)


def open_circuit_voltage(disp: float = DISPLACEMENT, f: float = FREQ, u: float = SPEED,
                         t: float = T_FILM, g31: float = G31, young: float = YOUNG) -> float:
    wavelength = u / f
    k = 2.0 * math.pi / wavelength
    strain = k * disp
    stress = young * strain
    return g31 * stress * t


def aperture_factor(length: float, f: float = FREQ, u: float = SPEED) -> float:
    k = 2.0 * math.pi / (u / f)
    x = k * length / 2.0
    return math.sin(x) / x


def surface_acceleration(disp: float = DISPLACEMENT, f: float = FREQ) -> float:
    return (2.0 * math.pi * f) ** 2 * disp


def main() -> None:
    cs = capacitance(SIDE)
    print("Printed PVDF element, illustrative values")
    print(f"film {T_FILM * 1e6:.0f} um, eps_r {EPS_R}, overlap {SIDE * 1e3:.0f} x {SIDE * 1e3:.0f} mm")
    print(f"Cs = {cs * 1e12:.0f} pF; reactance at {FREQ / 1e3:.0f} kHz = {reactance(cs) / 1e3:.1f} kOhm")
    print(f"divider with {C_CABLE * 1e12:.0f} pF cable and {C_IN * 1e12:.0f} pF input = {divider(cs):.2f}")
    print(f"high-pass corner = {corner_hz(cs):.0f} Hz")
    cs5 = capacitance(5e-3)
    print(f"5 x 5 mm overlap: Cs = {cs5 * 1e12:.0f} pF, divider = {divider(cs5):.2f}")
    print()
    voc = open_circuit_voltage()
    print(f"wavelength = {SPEED / FREQ * 1e3:.0f} mm; strain for {DISPLACEMENT * 1e9:.0f} nm = {2 * math.pi / (SPEED / FREQ) * DISPLACEMENT:.2e}")
    print(f"open-circuit voltage = {voc * 1e3:.2f} mV; at the instrument = {voc * divider(cs) * 1e3:.2f} mV")
    print(f"aperture factor for L = {SIDE * 1e3:.0f} mm: {aperture_factor(SIDE):.3f}; "
          f"for a 10 mm wavelength (L = 10 mm): {math.sin(math.pi) / math.pi:.3f}")
    a = surface_acceleration()
    print(f"surface acceleration = {a:.0f} m/s^2 = {a / 9.81:.1f} g")
    squares = TRACE_L / TRACE_W
    r_trace = SHEET_R * squares
    print(f"trace: {squares:.0f} squares -> {r_trace:.0f} Ohm = {r_trace / reactance(cs) * 100:.1f}% of the element reactance")


if __name__ == "__main__":
    main()
