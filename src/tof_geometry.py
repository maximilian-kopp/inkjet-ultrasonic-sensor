#!/usr/bin/env python3
"""Time-of-flight localization geometry for a source and two receivers.

Illustrative worked example behind the blog post "How Ultrasonic Echoes Locate
a Defect in a Plate"
(https://maxkopptech.com/ultrasonic-defect-localization-time-of-flight/).

The geometry below is arbitrary and is NOT an experimental layout. It exists
to show (1) how three timing measurements fix a defect position, (2) how a
timing error is amplified into a position error depending on where the defect
is, and (3) how a Gauss-Newton solver recovers the position. No measured data
are used.

Model. A source S emits a pulse. A receiver R hears the direct pulse after
|SR|/u and the echo from a defect D after (|SD| + |DR|)/u. The measured
quantities are
    pulse-echo path at the source:   r0 = 2 |SD|
    excess path at receiver i:       ri = |SD| + |D Ri| - |S Ri|
(delay = path / wave speed u). Each ri = const is an ellipse with foci S and Ri;
r0 = const is a circle about S. The defect is where they cross.

Position uncertainty. For independent path-length errors of size sigma, the
covariance of the position estimate is sigma^2 (J^T J)^-1, with J the matrix of
gradients of (r0, r1, r2) with respect to D. The geometry factor
    g(D) = sqrt(trace((J^T J)^-1))
is the position error (same length unit) per unit of path error.

Usage:
    python src/tof_geometry.py            # print the worked example
    python src/tof_geometry.py --plot     # also write figures/derived/*.png
"""

from __future__ import annotations

import argparse
import os

import numpy as np

# --- illustrative geometry (mm), from the blog post ------------------------
PLATE = (300.0, 200.0)
S = np.array([150.0, 10.0])
R = np.array([[10.0, 110.0], [292.0, 120.0]])
D_TRUE = np.array([196.0, 128.0])
U_MM_PER_US = 5.0  # 5.0 km/s = 5.0 mm/us (round number of the right order for aluminum)


def paths(d: np.ndarray, s: np.ndarray = S, receivers: np.ndarray = R) -> np.ndarray:
    """Return [r0, r1, r2] (mm) for a defect at d."""
    sd = np.linalg.norm(d - s)
    out = [2.0 * sd]
    for r in receivers:
        out.append(sd + np.linalg.norm(d - r) - np.linalg.norm(s - r))
    return np.array(out)


def jacobian(d: np.ndarray, s: np.ndarray = S, receivers: np.ndarray = R) -> np.ndarray:
    """Gradient of each path equation with respect to the defect position, shape (3, 2)."""
    u_s = (d - s) / np.linalg.norm(d - s)
    rows = [2.0 * u_s]
    for r in receivers:
        rows.append(u_s + (d - r) / np.linalg.norm(d - r))
    return np.array(rows)


def geometry_factor(d: np.ndarray) -> float:
    j = jacobian(d)
    return float(np.sqrt(np.trace(np.linalg.inv(j.T @ j))))


def solve(measured: np.ndarray, guess: np.ndarray, iters: int = 50, tol: float = 1e-9):
    """Gauss-Newton solution for the defect position from [r0, r1, r2].

    Returns (position, converged, condition number of J at the solution).
    """
    d = np.array(guess, float)
    for _ in range(iters):
        res = measured - paths(d)
        j = jacobian(d)
        step, *_ = np.linalg.lstsq(j, res, rcond=None)
        d = d + step
        if np.linalg.norm(step) < tol:
            return d, True, float(np.linalg.cond(jacobian(d)))
    return d, False, float(np.linalg.cond(jacobian(d)))


def geometry_factor_map(nx: int = 301, ny: int = 201):
    xs = np.linspace(1.0, PLATE[0] - 1.0, nx)
    ys = np.linspace(1.0, PLATE[1] - 1.0, ny)
    g = np.full((ny, nx), np.nan)
    for iy, y in enumerate(ys):
        for ix, x in enumerate(xs):
            d = np.array([x, y])
            # skip points that sit (almost) on a source or receiver
            if min(np.linalg.norm(d - p) for p in [S, *R]) < 2.0:
                continue
            try:
                g[iy, ix] = geometry_factor(d)
            except np.linalg.LinAlgError:
                pass
    return xs, ys, g


def timing_jitter_us(freq_khz: float, amplitude_to_noise: float) -> float:
    """RMS jitter of one zero-crossing time: sigma / (2 pi f A) = 1 / (2 pi f * A/sigma)."""
    return 1.0 / (2.0 * np.pi * freq_khz * 1e3 * amplitude_to_noise) * 1e6


def main(plot: bool = False) -> None:
    r = paths(D_TRUE)
    t = r / U_MM_PER_US
    print("Illustrative geometry (mm): plate 300 x 200, S = (150, 10), R1 = (10, 110), R2 = (292, 120), D = (196, 128)")
    print(f"wave speed u = {U_MM_PER_US} mm/us")
    print(f"|SD| = {r[0] / 2:.1f} mm; pulse-echo delay at the source = {t[0]:.1f} us")
    print(f"excess delay at R1 = {t[1]:.1f} us, at R2 = {t[2]:.1f} us")

    pos, ok, cond = solve(r, guess=np.array([150.0, 100.0]))
    print(f"Gauss-Newton from (150, 100): ({pos[0]:.3f}, {pos[1]:.3f}) mm, converged={ok}, cond(J) = {cond:.2f}")

    xs, ys, g = geometry_factor_map()
    valid = g[np.isfinite(g)]
    print()
    print("Geometry factor g (mm of position error per mm of path error)")
    print(f"  range over the plate: {valid.min():.2f} to {valid.max():.2f}")
    print(f"  5th-95th percentile:  {np.percentile(valid, 5):.2f} to {np.percentile(valid, 95):.2f}")
    print(f"  median:               {np.median(valid):.2f}")
    print(f"  at the defect:        {geometry_factor(D_TRUE):.2f}")

    print()
    print("Timing jitter of one zero crossing, sigma / (2 pi f A)")
    print(f"  1/(2 pi f) at 50 kHz = {timing_jitter_us(50, 1):.2f} us")
    print(f"  amplitude-to-noise 16 (24 dB) -> {timing_jitter_us(50, 16):.2f} us")
    sigma_path_mm = 0.2 * U_MM_PER_US
    print(f"  0.2 us at {U_MM_PER_US} mm/us = {sigma_path_mm:.1f} mm of path; "
          f"position error ~ g * sigma = {geometry_factor(D_TRUE) * sigma_path_mm:.1f} mm at the defect")

    if plot:
        make_plots(xs, ys, g)


def make_plots(xs, ys, g, outdir: str = None) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Ellipse, Circle, Rectangle

    outdir = outdir or os.path.join(os.path.dirname(__file__), "..", "figures", "derived")
    os.makedirs(outdir, exist_ok=True)

    # geometry-factor map
    fig, ax = plt.subplots(figsize=(8, 5.6), dpi=150)
    im = ax.imshow(g, origin="lower", extent=[xs[0], xs[-1], ys[0], ys[-1]], vmin=0.8, vmax=2.4, cmap="viridis")
    ax.plot(*S, "s", color="white", mec="k", ms=9, label="source S")
    ax.plot(R[:, 0], R[:, 1], "o", color="white", mec="k", ms=9, label="receivers R1, R2")
    ax.plot(*D_TRUE, "x", color="red", ms=10, mew=2.5, label="defect D")
    ax.set_xlabel("x (mm)")
    ax.set_ylabel("y (mm)")
    ax.set_title("Position error per unit path error (illustrative geometry)")
    ax.legend(loc="upper left", fontsize=8, framealpha=0.9)
    fig.colorbar(im, ax=ax, label="geometry factor g")
    fig.text(0.01, 0.01, "Calculated by src/tof_geometry.py from the Jacobian of the three path equations. Not measured data.",
             fontsize=7, color="#555")
    fig.savefig(os.path.join(outdir, "calculated-geometry-factor-map.png"))
    plt.close(fig)

    # ellipse / circle schematic
    r = paths(D_TRUE)
    fig, ax = plt.subplots(figsize=(8, 5.6), dpi=150)
    ax.add_patch(Rectangle((0, 0), *PLATE, fill=False, ec="#1f3a5f", lw=2))
    for ri, ridx in zip(r[1:], range(2)):
        f1, f2 = S, R[ridx]
        c = (f1 + f2) / 2
        a = (ri + np.linalg.norm(f1 - f2)) / 2          # semi-major: |SD|+|DR| = 2a
        sum_path = ri + np.linalg.norm(f1 - f2)
        a = sum_path / 2
        cdist = np.linalg.norm(f1 - f2) / 2
        b = np.sqrt(a ** 2 - cdist ** 2)
        angle = np.degrees(np.arctan2(*(f2 - f1)[::-1]))
        ax.add_patch(Ellipse(c, 2 * a, 2 * b, angle=angle, fill=False, ls="--", ec="#5b6770", lw=1.5))
    ax.add_patch(Circle(S, r[0] / 2, fill=False, ls=":", ec="#b5483a", lw=1.5))
    ax.plot(*S, "s", color="#b5483a", ms=9)
    ax.annotate("S", S, (S[0] + 6, S[1] + 6))
    for i, p in enumerate(R):
        ax.plot(*p, "o", color="#1f3a5f", ms=9)
        ax.annotate(f"R{i + 1}", p, (p[0] + 6, p[1] + 6))
    ax.plot(*D_TRUE, "o", mfc="white", mec="k", ms=10, mew=2)
    ax.annotate("D", D_TRUE, (D_TRUE[0] + 6, D_TRUE[1] + 6))
    ax.set_xlim(-20, PLATE[0] + 20)
    ax.set_ylim(-20, PLATE[1] + 20)
    ax.set_aspect("equal")
    ax.set_title("One echo, one ellipse: illustrative geometry")
    ax.set_xlabel("x (mm)")
    ax.set_ylabel("y (mm)")
    fig.text(0.01, 0.01, "Dashed: ellipses with foci S and Ri through D. Dotted: circle about S through D. Schematic; not an experimental layout.",
             fontsize=7, color="#555")
    fig.savefig(os.path.join(outdir, "schematic-ellipse-intersection.png"))
    plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--plot", action="store_true", help="write figures to figures/derived/")
    main(ap.parse_args().plot)
