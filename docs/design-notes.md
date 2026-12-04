# Design notes: a printed PVDF receiver

Scope: methods, simple models and literature. Measured results of the project are in the manuscript (under review) and are not repeated here. All numbers in the circuit model are **illustrative assumptions** (typical datasheet-order values), reproduced by `src/printed_element_model.py`.

## Why print a sensor

A catalogue ultrasonic transducer is bulky, senses at a single point and is rigid, so it does not follow a curved wall. The aim is an array of sensors laid onto a surface where a defect is likely, such as a joint or a weld, and made when needed. An inkjet deposits a pattern wherever the file says, on a flat sheet today and, in principle, on something curved later.

## What is printed and what is bought

- **Printed:** silver-nanoparticle electrodes (Mitsubishi Paper Mills ink) with an Epson R230 desktop inkjet printer, on polymer film.
- **Bought:** the PVDF film that carries the piezoelectric property. Other groups print the piezoelectric layer too (for example Thuau et al. 2017, [doi:10.1039/C7TC02558K](https://doi.org/10.1039/C7TC02558K); White et al. 2024, [doi:10.1088/1361-665X/ad3d16](https://doi.org/10.1088/1361-665X/ad3d16); Yoo et al. 2010, [doi:10.1088/0964-1726/19/7/075017](https://doi.org/10.1088/0964-1726/19/7/075017)). The present devices are printed electrodes on a purchased piezoelectric film.

Two reasons for the printer and ink: the R230 print head is itself piezoelectric, so it ejects ink drop by drop without heating it, which is gentler on a heat-sensitive film; and a nanoparticle ink is stable and can be formulated for the viscosity and surface tension a household printer is built for. PVDF's response comes from a poled crystalline phase and datasheets typically limit its use to roughly 80–100 °C, so an ink that needs a hot sintering step competes with the film's own temperature limit. How much a given process degrades the response should be measured, not assumed.

## A printed element is a capacitor

![Equivalent circuit of a printed piezoelectric element](../figures/derived/schematic-printed-element-equivalent-circuit.png)

*Equivalent circuit with illustrative values. Schematic and arithmetic by the author; no measured data.*

With a 28 µm film, relative permittivity 12 and a 10 × 10 mm electrode overlap:

| Quantity | Result | Note |
|----------|--------|------|
| Capacitance Cs = ε₀ε_rA/t | ≈ 380 pF | |
| Reactance at 50 kHz | ≈ 8.4 kΩ | high-impedance source |
| Divider Cs/(Cs + Cc + Cin) with a 100 pF cable and a 1 MΩ‖15 pF input | ≈ 0.77 | the cable costs about a quarter of the signal |
| High-pass corner | ≈ 320 Hz | far below the ultrasonic band |
| Divider for a 5 × 5 mm overlap | ≈ 0.45 | a small pixel on a long lead loses more than half its signal |

The open-circuit voltage of a piezoelectric film does not depend on its area, but the voltage a reader sees does, as soon as the cable capacitance is comparable to the sensor's. A printed sensor and its first amplifier are therefore one design: the preamplifier should sit close to the electrode.

## Signal per nanometre

For a film much thinner than the wavelength and bonded to a surface, the film follows the surface strain. With g₃₁ = 0.22 V·m/N, E = 3 GPa, a 1 nm surface displacement at 50 kHz and 5 km/s (wavelength 100 mm): strain ≈ 6 × 10⁻⁸, stress ≈ 190 Pa, open-circuit voltage ≈ 1.2 mV (the script prints 1.16 mV; the blog post rounds to "about 1.1 mV"), about 0.9 mV at the instrument after the divider. A nanometre of surface motion gives roughly a millivolt, so sub-nanometre signals need a preamplifier, averaging, or both.

A sensor of length L averages the strain over its length, attenuating the response by sin(kL/2)/(kL/2): 0.98 for L = 10 mm and a 100 mm wavelength, but zero if the wavelength equals the electrode length.

## Two ways to make a sensor

The stacked-polymer triboelectric version works by contact and separation. At 50 kHz, a 1 nm surface displacement is an acceleration of about 100 m/s² (≈ 10 g), so a lightly preloaded layer can be thrown off the surface by motion that small; a contact–separation sensor at ultrasonic frequencies depends strongly on preload and coupling. A piezoelectric film converts strain to charge with no moving interface, which should make it easier to model and repeat. That is a hypothesis drawn from the physics, to be tested with a controlled preload, not a comparison I have made.

## Line width is a printing question

Assume a sheet resistance of 2 Ω/square after sintering. A 0.5 mm wide, 50 mm long trace is 100 squares ≈ 200 Ω, about 2% of the element's 8.4 kΩ reactance. Conductor loss is negligible for a high-impedance source, so trace width is set by how reliably the printer can lay it down. The way to find the narrowest continuous line on PVDF is a ladder of test patterns at a series of widths, because wetting of ink on a low-surface-energy polymer, drop spacing and cure all decide it.

## Reproduce

```bash
python src/printed_element_model.py
python -m unittest discover -s tests
```
