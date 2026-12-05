# Inkjet-Printed Ultrasonic Sensor for Structural Health Monitoring

**Printed PVDF receivers for ultrasonic time-of-flight defect localization**

[![Status](https://img.shields.io/badge/Manuscript-under_review_(Meas._Sci._Technol.)-lightgrey)]()
[![Navy Award](https://img.shields.io/badge/U.S._Navy-Environmental_Science_Award-blue)]()
[![Air Force](https://img.shields.io/badge/U.S._Air_Force-STEM_Recognition-blue)]()

## Overview

This project develops flexible ultrasonic receivers by printing silver-nanoparticle electrodes onto commercial poly(vinylidene fluoride) (PVDF) film with an unmodified consumer desktop inkjet printer. The receivers were evaluated in a time-of-flight measurement on metal structures, as described in the author's manuscript (under review at *Measurement Science and Technology*). The work is at the laboratory stage. Only the electrodes are printed; the PVDF film was used as supplied.

## Where to start

| If you want… | Go to |
|--------------|-------|
| the design reasoning behind a printed PVDF receiver (circuit model, loading, signal per nanometre) | [docs/design-notes.md](docs/design-notes.md) |
| how timing measurements become a position, and what sets the error | [docs/localization-notes.md](docs/localization-notes.md) |
| runnable code for the worked examples | `src/tof_geometry.py`, `src/printed_element_model.py` |
| what I would test next | [docs/roadmap.md](docs/roadmap.md) |

## Key Results

Numbers below are taken from the author's current manuscript, *Desktop-inkjet-printed PVDF receivers for ultrasonic time-of-flight defect localization on metal plates and curved walls* (under review, *Meas. Sci. Technol.*).

### Plate localization experiments (§4.2, Table 2)

Localization tests used an aluminium plate 203.2 mm × 304.8 mm (8 in × 12 in) with a drilled hole at its nominal centre (0, −101.6) mm. A commercial 60 kHz ultrasonic transmitter was placed near one long edge, printed PVDF receivers were placed at the plate edges, and a digital oscilloscope recorded the source and receiver channels. The wave speed was taken as a nominal 5000 m s<sup>−1</sup>. The source emitted a pulse of approximately 33 µs.

From one pulse–echo delay and two scattered-echo delays per layout, a least-squares time-of-flight estimate placed the hole 1.31 mm and 1.44 mm from its nominal centre in two plate layouts, approximately 1 % of the 101.6 mm source–hole distance (~1%), with root-mean-square delay residuals of 0.07–0.10 µs:

| Layout | Fitted position (mm) | Distance from nominal centre | RMS residual |
|--------|----------------------|------------------------------|--------------|
| A | (−1.00, −100.75) | 1.31 mm | 0.10 µs |
| 1 | (0.50, −100.25) | 1.44 mm | 0.07 µs |

Coordinates are as reported (rounded); the distances were calculated before rounding. One of these fits (layout A) uses a delay annotation that could not be checked against its time axis. In layouts 2 and 3, one receiver delay was inconsistent with the recorded geometry (Sensor 2 recorded 25.80 and 26.10 µs versus a predicted 46.79 µs, a discrepancy of approximately 21 µs). Those two layouts were excluded from the position estimates.

Recorded geometries and delays, and model predictions at the nominal hole centre, are given in Table 2 of the manuscript and in [`data/inkjet-table2-plate-localization.csv`](data/inkjet-table2-plate-localization.csv).

### Sensor responses (§4.1)

| Quantity | Value | Source |
|----------|-------|--------|
| PVDF piezoelectric output | up to approximately 0.25 V | §4.1 / Figure 8 |
| PDMS/PI triboelectric FFT peak | 58.0 kHz | §4.1 / Figure 9 |
| PVDF piezoelectric FFT peak | 59.9 kHz | abstract and §4.1 / Figure 9 |
| Excitation frequency | 60 kHz | §3.3, §4.1 |
| Printed sensor size | approximately 10 mm (0.4 in) across | §3.1 |

Printed triboelectric sensors (PDMS/PI, PDMS/PET, and PET/PI) were tested for comparison. PVDF receivers were selected for localization because the direct arrival and echo were easier to distinguish in the recorded waveforms. These voltages describe the response under the test conditions and depend on excitation, coupling and sensor position.

### Curved tank demonstration (§4.3)

The same receivers recorded echoes on the inner wall of a cylindrical metal tank about 584 mm (23 in) in diameter and 864 mm (34 in) high (a 55-gallon tank). The plotted annotations indicate nominal delays of 102 µs at the source and 120 and 128 µs at the receivers. The traces illustrate echo acquisition on the curved wall. The current manuscript does not report a quantified defect position on the tank.

### Finite-element simulation (§4.4)

A transient finite-element simulation in COMSOL Multiphysics illustrates scattering in a cylindrical geometry. The model tube was 254 mm in diameter and 800.1 mm high with a 5.08 mm hole, assigned titanium-alloy material properties and meshed at 0.127 mm resolution. The input was a Gaussian pulse with a centre frequency of 60 kHz and a duration of 16.7 µs. The model is treated as a qualitative illustration of scattering.

### Comparison with published sensors (Table 3)

Table 3 of the manuscript places the printed receivers alongside published printed, sprayed and conformal ultrasonic sensors for structural health monitoring. The present receivers print only the electrodes, on a commercial PVDF film, with a consumer desktop printer. The entry for this work reports a 60 kHz operating frequency (peak 59.9 kHz), a hole located 1.31 and 1.44 mm from the nominal centre (~1 % of the source–hole distance), and curved-wall echoes.

### Limitations (§4.6)

The localization figures are conditional on the nominal wave speed of 5000 m s<sup>−1</sup>; the propagating mode and its group velocity were not measured independently. Changing the assumed speed by ±5 % moves the layout A and 1 estimates by 3.8–6.4 mm. The pulse–echo delays of layouts 2 and 3 correspond to 5.07–5.09 mm µs<sup>−1</sup> at the nominal hole position. Each configuration was measured once and the delays were read manually; layouts that share a source position (A and 1, 2 and 3) gave pulse–echo delays that differ by 0.1 and 0.3 µs. The approximately 33 µs source pulse is longer than the receiver echo delays, so the direct and scattered arrivals overlap. No calibrated reference transducer was tested under the same conditions, so the output voltages do not establish receiver sensitivity, and durability and environmental performance were not examined.

## Methods summary (from the manuscript, §3)

- Electrodes were inkjet-printed with an Epson R230 desktop printer and a silver-nanoparticle ink (Mitsubishi Paper Mills) on polymer films. Printed lines were 50–60 µm wide. The ink viscosity and surface tension (12–15 cP and 30–35 mN/m) are compatible with consumer print heads. Many published inkjet-printed sensors rely on research printers costing more than US$40,000; this work used an unmodified household printer.
- For piezoelectric arrays, electrodes were printed directly on both faces of a commercial PVDF film used as supplied; only the electrodes were printed. For triboelectric arrays, two flexible polymer films were selected from PE, PDMS, PS, PI and PET, and were stacked with the electrodes facing outward.
- Response tests were performed on an aluminium plate. A commercial 60 kHz ultrasonic transmitter was placed in contact with the plate through a thin layer of ultrasonic couplant, and the printed sensor was attached 12.7 mm (0.5 in) from the source. Voltage signals were recorded with a digital oscilloscope, and spectra were obtained by FFT.
- Plate localization used the 203.2 mm × 304.8 mm aluminium plate described above. The coordinate origin was at the midpoint of the long edge. Positions were estimated by Gauss–Newton least squares (Appendix A).
- The curved-wall test used the cylindrical metal tank described above, with printed PVDF sensors taped to the inner wall.

## Figures

Photographs and figures below are from [maxkopptech.com/space-monitoring](https://maxkopptech.com/space-monitoring/) unless noted. Captions describe only what is visible. Concept stills are labeled as illustrations. The 200 g plot is a printed pressure-sensor trace as labeled on the figure; it is not a plot of the ~1% localization result stated above.

![Printed sensors on a drum wall, wired to an oscilloscope](figures/lab-sensors-on-drum-wall.jpg)

*Laboratory photograph: printed sensor elements taped to the inner wall of a metal drum and wired to an oscilloscope.*

![Metal plate with printed sensors and oscilloscope](figures/lab-plate-sensors-and-oscilloscope.jpg)

*Laboratory bench: a metal plate with printed electrode pads and a central transducer, wired to an oscilloscope, with an inkjet printer at the top of the frame.*

![Desktop inkjet printer with refillable cartridges](figures/lab-inkjet-printer-cartridges.jpg)

*Laboratory photograph of a desktop inkjet printer with refillable ink cartridges (highlighted in the original image).*

![Laboratory bench with printer, oscilloscope, and test plate](figures/lab-bench-with-printer-scope-and-plate.jpg)

*Laboratory bench photograph showing an inkjet printer, oscilloscope, microscope, a wired metal plate, and a metal drum beside the desk.*

![JSHS talk on inkjet-printed ultrasonic sensors](figures/jshs-talk-inkjet-ultrasonic-sensors.jpg)

*Photograph of Maximilian B. Kopp presenting a talk titled "Inkjet-Printed, Deployable Ultrasonic Sensors for Real-Time Structural Health Monitoring in Deep-Space Missions," with JSHS and Temple University College of Science and Technology marks on the slide. From the maxkopptech.com media library.*

![Printed pressure-sensor figure with 200 g resistance trace](figures/printed-pressure-sensor-response-200g.jpg)

*Figure from the site labeled "Figure 2 Structure of the fully printed pressure sensor components," with a resistance (kΩ) versus time (s) trace marked "200 g," plus a render of a flexible sheet of gold electrode patterns. This figure shows a printed pressure-sensor response under 200 g; it does not itself display the ~1% localization result.*

![Illustration of a proposed on-orbit printer kit](figures/concept-on-orbit-printer-kit-illustration.jpg)

*Illustration (3D concept still) of a proposed on-orbit inkjet-printing kit, labeled on the image: piezoelectric film, nanoparticle ink, inkjet printer, "Electronic Clipper," and cable.*

![Illustration of localization rings on a spacecraft model](figures/concept-spacecraft-localization-illustration.jpg)

*Illustration (3D concept still) of concentric localization rings overlaid on a spacecraft model.*

## Figures from the manuscript

The photographs in the previous section are from the author's site. The figures below are taken from the inkjet SHM manuscript. File names still use the earlier figure numbers; the captions use the numbering in the current manuscript (Figures 1–14). A full mapping and captions are in [`figures/paper/README.md`](figures/paper/README.md).

*From Kopp, M. B., Desktop-inkjet-printed PVDF receivers for ultrasonic time-of-flight defect localization on metal plates and curved walls (manuscript under review, Meas. Sci. Technol.).*

![Printed sensor test setup, current manuscript Figure 5](figures/paper/fig07-printed-sensor-test-setup.jpg)

*Manuscript Figure 5: Test setup for the printed sensors: ultrasonic source and printed sensor on an aluminium plate, with the oscilloscope used for acquisition. File: `fig07-printed-sensor-test-setup.jpg`.*

![FFT spectra of triboelectric and PVDF sensors, current manuscript Figure 9](figures/paper/fig09-fft-spectra-pdms-pi-and-pvdf.png)

*Manuscript Figure 9: FFT spectra of (a) a PDMS/PI triboelectric sensor, peak at 58.0 kHz, and (b) a PVDF piezoelectric sensor, peak at 59.9 kHz. Point values were not digitized. File: `fig09-fft-spectra-pdms-pi-and-pvdf.png`.*

![Plate defect localization setup, current manuscript Figure 6](figures/paper/fig10-plate-defect-localization-setup.jpg)

*Manuscript Figure 6: Multi-sensor measurement setup for defect localization: printed PVDF sensors attached to the aluminium plate, the ultrasonic source and the oscilloscope. File: `fig10-plate-defect-localization-setup.jpg`. The current manuscript crops this figure to the setup panel; the file in this repository may still show a wider frame.*

![Tank test setup, current manuscript Figure 7](figures/paper/fig14-tank-test-setup.jpg)

*Manuscript Figure 7: Curved-wall test on a 55-gallon metal tank, with printed sensors on the inner wall. File: `fig14-tank-test-setup.jpg`.*

![Cylindrical simulation geometry, current manuscript Figure 12](figures/paper/fig01-comsol-tube-simulation-model.jpg)

*Manuscript Figure 12: Cylindrical simulation geometry and input. Tube 254 mm in diameter, 800.1 mm high, with a 5.08 mm hole; Gaussian excitation pulse (60 kHz centre frequency, 16.7 µs duration). File: `fig01-comsol-tube-simulation-model.jpg`.*

## Awards & Recognition

- **U.S. Navy Environmental Science Award** (2025)
- **Air Force Certificate of Achievement** (2025)
- **W.L. Gore & Associates Engineering First Award** (2025)
- Presented findings to the **Chief of Naval Research**; commended by ONR and AFRL leadership

## Patent Applications

This work is covered by one of three U.S. patent applications (inkjet-printed ultrasonic sensors for structural health monitoring).

## Worked examples (illustrative geometry and values)

The two figures below are generated by `src/tof_geometry.py --plot` from an arbitrary 300 × 200 mm plate and a 5.0 km/s wave speed chosen to show the physics. They are not an experimental layout and not measured data; see [docs/localization-notes.md](docs/localization-notes.md).

![Two ellipses and a circle crossing at the defect](figures/derived/schematic-ellipse-intersection.png)

*Each excess delay places the defect on an ellipse with the source and a receiver as foci; the source's pulse-echo delay places it on a circle. Illustrative geometry.*

![Calculated geometry factor over the plate](figures/derived/calculated-geometry-factor-map.png)

*Position error per unit path-length error, calculated from the Jacobian of the three path equations. It is lowest in the open middle and highest along the lines from the source to each receiver.*

## Limitations

- Laboratory-stage research. Quantitative localization results are from bench tests on an aluminium plate; the tank test demonstrates echo acquisition on a curved metal wall.
- Not yet validated on flight hardware or in service conditions; the manuscript is under peer review.
- Values in this repository that are presented as manuscript results follow the current manuscript. Earlier-draft tables that the current manuscript no longer supports are kept in `data/` with a superseded header and should not be cited as current results.
- Plots were not digitized.

## Tools & Technologies

- **Simulation:** COMSOL Multiphysics (wave-propagation illustration)
- **Signal processing:** MATLAB (Appendix A of the manuscript), Python
- **Fabrication:** Inkjet printing of silver-nanoparticle electrodes on commercial PVDF film

## How to reproduce

```bash
python src/reproduce_inkjet_results.py
```

The script loads the current-manuscript tables and checks:

- Table 1: characteristic impedances equal ρ × c<sub>L</sub> at the reported rounding.
- Table 2: predicted delays at the nominal hole centre, the layout A and 1 least-squares positions (1.31 mm and 1.44 mm from the centre; RMS residuals 0.10 µs and 0.07 µs), and the Sensor 2 inconsistency that excludes layouts 2 and 3.

The worked-example scripts are separate and use no manuscript data:

```bash
python src/tof_geometry.py          # illustrative time-of-flight geometry, solver, error map
python src/printed_element_model.py # illustrative circuit model of a printed PVDF element
python -m unittest discover -s tests
```

## Repository Structure

```
inkjet-ultrasonic-sensor/
├── data/               # Numbers and tables stated in the current manuscript (plus flagged earlier-draft files)
├── docs/               # Design notes, localization notes, roadmap
├── figures/            # Site photographs, figures/paper/ from the manuscript, figures/derived/ (illustrative)
├── src/                # lamb_wave.py, reproduce_inkjet_results.py, tof_geometry.py, printed_element_model.py
├── tests/              # Unit tests for the worked-example scripts and Table 2 checks
├── README.md
├── requirements.txt
└── LICENSE
```

## License

This project is licensed under the MIT License. See [LICENSE](LICENSE) for details.

## Related reading

[How ultrasonic echoes locate a defect in a plate](https://maxkopptech.com/ultrasonic-defect-localization-time-of-flight/) · [Printing PVDF ultrasonic sensors on a desktop inkjet](https://maxkopptech.com/printing-pvdf-ultrasonic-sensors-on-a-desktop-inkjet/) · [Next experiments for my printed ultrasonic sensors](https://maxkopptech.com/next-experiments-printed-ultrasonic-sensors/)

## Contact

**Maximilian Kopp** — [maxkopp2030@gmail.com](mailto:maxkopp2030@gmail.com) | mbk6@rice.edu | [maxkopptech.com](https://www.maxkopptech.com) | [ORCID](https://orcid.org/0009-0008-6431-8137) | [Google Scholar](https://scholar.google.com/citations?user=TrKuDMsAAAAJ) | [LinkedIn](https://www.linkedin.com/in/maxkopp)
