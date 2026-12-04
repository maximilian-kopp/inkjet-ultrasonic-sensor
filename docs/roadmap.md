# Roadmap: printed ultrasonic receivers

These are experiments I would run next, in the order I would run them. They are proposals. None is a result. For each item I note the outcome that would change the plan. Scope: laboratory plates and a tank.

The first two can be done on the existing plate in a short time. The defect series and the reference transducer need new parts. The curved-wall and environmental work are longer projects, and the places where collaboration with a lab that has the facilities would help most.

## 1. Measure the wave speed in place

Every distance in a time-of-flight method is proportional to the assumed wave speed. A piezoelectric film works in both directions, so a printed element can be driven as a transmitter: send a pulse from one sensor to another along a path of known length, and the speed follows from the transit time. Repeat it often, since temperature changes the speed. *Plan changes if:* the localization error does not fall toward the floor set by timing noise after the speed is calibrated in place, which would mean the arrival-time pick, not the speed, dominates.

## 2. A blind trial with a fixed picking rule

A colleague chooses one of a set of candidate positions and makes the defect there; I locate it without seeing the choice. The arrival-time rule (envelope threshold, cross-correlation or a particular zero crossing) is written down before looking at any answer. Report the median and the 90th percentile over as many positions as the plate allows, at several temperatures. *Plan changes if:* the 90th-percentile error is several times the median, which means a single headline figure hides a heavy tail.

![Proposed blind validation](../figures/derived/schematic-proposed-blind-validation.png)

*Proposed experiment (schematic). Not yet performed. Schematic drawn by the author.*

## 3. A defect series, not only a hole

A drilled hole is a compact scatterer that sends some of the pulse toward every sensor. A cut long compared with the wavelength reflects mostly in one direction; a defect small compared with the wavelength scatters weakly in all directions. Replace the hole with saw cuts of increasing length at several orientations and record echo amplitude at each sensor; report a probability-of-detection curve against size.

![Why a hole is the easy defect](../figures/derived/schematic-hole-vs-cut-scattering.png)

*Illustrative schematic drawn by the author; no data.*

## 4. A reference transducer on the same plate

Put a commercial transducer of the same frequency class in the same place on the same plate, drive both with the same source and read both with the same electronics. Compare output per unit of surface displacement, bandwidth and noise floor. *Plan changes if:* the printed sensor's output per unit of surface motion is much lower once loading is matched, in which case the design needs a preamplifier close to the electrode.

## 5. Curved walls

On a cylinder, waves travel around the circumference as well as along the axis and the paths can arrive at similar times; seams and welds also reflect. Questions: how does localization error depend on the defect position relative to the sensors on a curved wall, and is a pristine-structure baseline enough to separate a defect echo from the structure's own reflections? Finite-element models are a good partner. *Plan changes if:* the baseline changes between visits by more than a defect echo does.

## 6. From the bench to other environments

Nothing in the laboratory experiments addresses microgravity, vacuum, radiation or thermal cycling, or how long a printed electrode stays attached. Each is its own experiment with its own pass–fail criterion. Start with the ones that can be done on the ground: adhesion under repeated flexing, and the combined effect of temperature on the film, the ink and the wave speed.
