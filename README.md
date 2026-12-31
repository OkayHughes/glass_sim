# glass_fem

Quasi-static viscous glassblowing simulator. The design is in `Glassblowing simulator handoff.md`.

```
uv sync
uv run pytest -n 6
```

The code also runs on JAX 0.4.25 with NumPy 1.26, the newest JAX that can be built for CUDA 11. It uses the
processor unless `GLASS_FEM_PLATFORMS=cuda,cpu` is set; as it stands a graphics card does not make it faster.

## Status

| Stage 1 task | State |
| --- | --- |
| 1. Scaffold, materials, state, snapshots | Done |
| 2. Solid r-z Stokes step, surface tension, cavities, swirl | Done: V1, V2, V3, V4 and V9 pass |
| 3. r-z remeshing and transfers | Done for one glass and one chart in a single boundary loop |
| 8. Failure monitors | Done: Tier A, Tier B stress, Weibull risk and event detectors; V7 passes |
| 4. Heat: conduction, two-band radiation, environments, cavity gas | Done: V6 passes |
| 5. Tools: marver, jacks, block, paddle | Done: jacking with remeshing, no penetration |
| 6. Shell of revolution and comparison with the solid | Done: V5 passes; report in `notebook/shell_vs_solid.tex` |
| 7. Reference map, color and Blender render | Done: V2 and V8 pass; frame in `notebook/figures/cane_vessel.png` |
| 9. Scripted demo | Done: `pieces/vase.toml` runs from gather to flat-based vase and meets its five goal curves |
| After stage 1: cooling | `pieces/vase_annealed.toml` cracks the vase off and anneals it; see "Off the pipe and into the annealer" |

Remeshing is on when `advance` gets `remesh=RemeshOptions(h_max=...)`. Without it, long runs end when
elements degenerate. It raises `NotImplementedError` for several glasses or charts, and for closed
bubbles that do not touch the axis. A surface that crosses itself, or the face of the pipe, ends the run
with `SelfContact`. Contact between two parts of the piece is not modeled, and the pipe has no body
beyond its face. That is deliberate for now: glass that passes well beyond the moil early in blowing is
a failed piece in practice, so the run ends there instead of draping the glass on the pipe.

Glass running off the pipe is a presumed failure too. The measure is the distance from the pipe's face to
the far end of the piece, over the diameter of the sphere that holds what the outer surface encloses: 1.0
to 1.3 through the vase, with no scale of its own. Past 3.0 (PROVISIONAL) the monitor logs a `runaway`
event and the run carries on; a scheduled run is stopped with `RunAway` at 4.5, because glass that is
running away outruns any time step. The solver alone stops only if `RemeshOptions.max_reach` is set, so
a drawn thread is not a failure there. Flow off a pipe or punty that ends in a break, as when a bit is
applied and pulled away, is 3D work for later.

## Decisions

- **Volume.** The step constrains end-of-step volume, `det F = 1` tested against each linear pressure
  function, not the divergence of the velocity. Quadrature is exact, so total volume holds to solver tolerance.
- **Mesher.** Shewchuk's Triangle, through the `triangle` package. The library restricts commercial use.
- **Remeshing.** Full rebuild when quality or resolution degrades, not local edits. The boundary is
  resampled through cubic splines and offset along its normal to restore glass and cavity volumes.
- **Transfers.** Reference map and twist: fourth order (local RBF with cubic polynomials). Temperature:
  quadratic, limited to the old element's range, not exactly heat-conserving. Freeze record: nearest node.
- **Semi-transparent band.** P1 approximation, one extra field on the same mesh. It covers thin walls and
  thick gathers without a switch. Within 8 C of discrete-ordinates transport over about 260 C of cooling (V6).
  Refraction and internal reflection are ignored, which overstates losses from thin walls.
- **Thermal numbers are all PROVISIONAL:** conductivity, heat capacity, absorption (30 per m for clear),
  band edge (2.8 um), emissivity, and every environment preset. For absorption, start from Rubin (1985),
  tabulated by the Pilon group at UCLA.
- **Cavities.** Walls see each other through their mean radiosity and exchange no net radiation with the gas.
  Gas temperature is solved with the glass; breath enters at `Environment.breath_T`.
- **Pipe contact.** Gripped (`BONDED`) edges are insulated.
- **Tools are rings.** `fraction` is the share of the circumference really touched. It scales friction and
  heat exchange; the normal force acts on the full ring. A marver or paddle here only sets the profile and
  draws heat. Their other job, restoring axial symmetry, cannot be represented before 3D.
- **Contact.** Log barrier starting 0.2 mm from the tool (`reach`), so firm contact sits up to that far off
  the tool surface. A step that ends with a contact point inside a tool is rejected.
- **Friction and conductance** switch on with contact pressure (half strength at 100 Pa). Tools held still
  drag against `Controls.omega` and twist the glass; a rolling marver (`roll=1`) does not.
- **Tool numbers** (slip, conductance, temperature, fraction) are PROVISIONAL. Only poses are controlled,
  not forces. Tools act on the outer surface, not inside cavities.
- **Shell.** `shell.make_shell` builds a `ShellState`; `advance` accepts it with the same controls. The
  meridian is a cubic Hermite curve on a material surface inside the wall, and each quadrature point keeps its
  inner and outer glass volume forever, so total volume is exact.
- **Shell dissipation.** `LAYERED` (default) sums over material layers, each keeping its volume, and is exact
  for uniformly inflating spheres. `BASIC` is the moment form of Batty et al. (2012) and Ribe (2002). It
  misjudges a chilled skin on a curved wall: by up to 27% at wall/radius 0.2 with a 300 C colder outer skin.
  Layers fall back to moments where curvature times half thickness nears the point where they would fold.
- **Shell sources.** Batty et al. and its supplement were read in full. Ribe (2002) is paywalled; its equations
  were taken from section 8.1 of Ribe's *Theoretical Mantle Dynamics* (HAL hal-02401681), which follows it.
- **Shell heat.** Columns of 9 levels, clustered at both faces, solved together with conduction along the wall
  and the solid model's radiation. This is one coupled sparse solve, not separate tridiagonal solves.
- **Shell or solid.** Shell error becomes visible (1% of radius in outline, 5% in thickness) at wall/radius 0.11
  under jacks and 0.20 under a paddle, and at 0.33 or more away from tools. Rerun with
  `uv run python studies/shell_vs_solid.py run DIR/main.npz main`, likewise `steps`, `mesh` and `grip`, then
  `report DIR`.
- **Reference map.** `refmap.RefMap` runs both ways: current glass to where it was born, and back. Twist is
  kept as a separate angle, so many turns do not strain the map and no re-anchoring is done. V8's edge stays
  within 5% of its exact width after 20 turns and 20 rebuilds, at three mesh sizes.
- **Color, two paths.** Canes and other bounded inclusions are closed meshes carried through the map, sharp at any
  zoom. Gradients and cast patterns are absorption grids (OpenVDB), one per color channel. They can be combined.
  This replaces the handoff's surface attributes, which cannot show color at depth.
- **Local volume.** The solver conserves volume in patches of elements, so the map wobbles locally: thin canes gain
  or lose 1-4% of their volume (1-2% of radius) in the vessel, less on finer meshes. On an exact map the
  exporter itself is within 0.3%.
- **Rendering.** `studies/cane_vessel.py` simulates and renders. Shadow rays pass straight through the glass
  surface: lamps light the canes cleanly, but there are no bright caustics. One refractive index throughout.
  Set `BLENDER` to use another Blender than `/Applications/Blender4.3.app`.
- **Render limits.** Solid model only, one chart. Color absorption values are invented, not measured glasses.
- **Shell limits.** The meridian is not remeshed; one glass and one cavity; no tension on a cut rim. The
  effect of thickness gradients on face area and through-wall shear is neglected.
- **Stress (Tier B).** Accumulated step by step on the solid mesh, one elastic solve per step while any glass is
  stiff. The handoff's freeze-in temperature record cannot give permanent stress: in one glass it is the same
  everywhere, so an evenly cold piece would always read zero. Stress relaxes with temperature instead of
  switching at a threshold, which covers the core of the handoff's Tier C.
- **Relaxation times.** Stress is carried by six Maxwell modes whose times span 5e4 to 1, as soda-lime glass
  relaxes. Their mean time is `eta(T) / G`, so the viscosity they imply is the flow model's own. With one mode,
  1% of a stress is left after 4.6 mean times; with six, after 10.3, which is why an annealer has to soak.
  The six stiffnesses and times are PROVISIONAL AND UNCHECKED: they are the tempering-model values of Carre and
  Daudeville (1999) as remembered, because the papers could not be fetched. Check `tier_b._SODA_LIME` against
  the paper before trusting a kiln schedule. `State.stress_fast` holds the faster modes' parts; snapshots from
  before load with all of their stress in the slowest.
- **Stress limits.** The whole stress relaxes with the shear spectrum. No structural relaxation: the glass's
  volume follows temperature at once, so this is not a model of temper stress, and stress left by a fast ramp is
  too low. Liquid glass has the solid's expansion coefficient. No shear from twisting. The pipe holds the glass
  axially but does not resist its shrinking, so stress at the pipe joint is missing. Solid model only.
- **Crack risk.** Weibull over free and cavity surfaces, summed over principal stresses: 50 MPa, m = 7,
  10 cm^2, all PROVISIONAL. Risk 0.5 logs a crack.
- **Events.** `events.Monitor(params)` is a callback for `advance`: it records smooth margins every step and logs
  cracks, blowouts, drop-offs and collapses, and the run carries on. Do not trust shapes after a likely crack.
  `Rupture` still stops a run whose wall is too thin to simulate.
- **Virtual polariscope.** `render/polariscope.py` shows stress as polarized light would: crossed polarizers,
  circular polarizers, or a full-wave tint plate. `studies/polariscope.py OUT.png SNAPSHOT.npz ...` views saved
  pieces; `studies/cooling.py` makes two to try. For judging by eye, not for counting fringes. Rays are straight,
  as in an index-matched tank. Stress-optic constant 2.62e-12 /Pa, converted from Pilkington's float-glass
  bulletin ATS-129 and the same at all wavelengths. Which way tension shifts the tint colors is ASSUMED.
  It inherits the gaps in the stress model: no cane or color mismatch, no pipe joint, no cold twisting.
- **Rupture.** `advance` raises `Rupture` when a wall or neck radius is below `min_thickness`
  (default 0.1 mm, a placeholder to calibrate).
- **Annealing-point viscosity.** 10^12.0 Pa.s, not the handoff's 10^12.4. No VFT curve fits all three
  fixpoints within +-6 C at 12.4. This is the commonly cited value, not checked against ASTM C336.
- **Working point.** 960 C at 10^3 Pa.s is a PROVISIONAL estimate. It sets every forming speed.
- **Viscosity cap.** Harmonic, `1 / (1/eta + 1/cap)`, so it stays smooth for later gradients. The cap is
  10^8 Pa.s for steps up to 0.1 s and grows in proportion for longer ones, so capped glass strains no more in a
  long step than in a short one. With a fixed cap a cold vase hanging in an annealer crept 1 mm in 20 minutes.
- **V4 reference.** `20 gamma / (19 eta R)`, the large viscosity-ratio limit of the small-deformation drop
  result usually credited to Rallison (1984). Quoted from memory; check it against the paper.
- **V9 reference.** Slender theory without surface tension or a wall layer. Only the abstract of
  Stokes, Tuck and Schwartz (2000) was consulted.

## Making a piece

    uv run python studies/make_piece.py pieces/vase.toml OUT_DIR

This writes a figure and one snapshot per stage. The control layer (`glass_fem/control/`) has three parts, so that
each can be replaced alone:

| Layer | Says | Where |
| --- | --- | --- |
| Problem | Per stage, a goal curve with tolerances, and a strategy: which primitives, in sequence or in parallel, for how long. Discrete, not differentiable | TOML files in `pieces/` |
| Primitive | What to do and its regime of validity: "jack to 24 mm, 85% of the way up, glass between these viscosities" | `control/primitives.py` |
| Controller | How: a pure function of the state, returning tool acceleration, breath and place for one interval | `control/primitives.py`, one or more per primitive |

- **Primitives now:** marver, jack, paddle, blow, reheat, wait, rest, crack off, kiln. Each has an open-loop and a closed-loop controller,
  except wait.
- **Leaving a regime** is reported, not stopped, like the failure events.
- **Goal error** is the largest distance from the goal curve to the outer face. A goal may also give the wall at
  the points of its curve (`goal.wall`, with `goal.wall_tolerance` in percent), because an outline can be met with
  the wall far off. It may limit the mean difference in direction between outline and curve
  (`goal.turning_tolerance`, degrees), which is the transport distance between their curvatures. The direction is
  reported for every goal. The vase's last stage gives its wall. Temperature is not part of goals yet.
- **Blowing** seals the air in. Breath expands about fourfold as the glass heats it, and the guided controller
  stops early to allow for it.
- **Reachable sets.** `studies/reachable.py` samples one strategy, jack then blow, over three settings from one
  starting bubble (96 runs), and builds a fast estimate of the final outline and of where the strategy fails.
  Unseen outlines are off by 0.17 mm (median) and 1.8 mm (worst). For five hand-drawn goals it called all five
  right, in reach or not, within 2 mm. The estimate holds for that one starting shape and temperature only.
  Results: `notebook/figures/reachable.png`. No optimizer or gradient exists yet.
- **When a strategy applies.** `studies/applicability.py` tests ways of judging a starting piece before
  simulating it. One strategy (jack then blow), one goal, and flawed versions of one bubble. Ground truth is the
  best result a simulator search over the settings could find (35 to 49 runs per piece).
  - *First experiment* (`notebook/figures/applicability.png`): twelve pieces, outline goal.
    - The outline can be met with the wall far off, so goals now take a wall.
    - A piece 40 K cooler or warmer all over is harmless: pressure and time make up for it. What hurts is a
      change in the pattern of stiffness along the piece, sharp (a cold spot) or smooth (a tip-to-pipe gradient).
    - Least viscous work over all flows (`control/transport.py`) does not predict trouble. Work is not scarce
      (0.1 to 0.4 s needed, 10 s available), and its cheapest plan slides cold glass along the wall, which no
      tool can do.
  - *Second experiment* (`notebook/figures/applicability2.png`): the goal also asks for the wall within 20%.
    Eighteen new pieces were chosen before any was simulated, and every score of them was filed before any
    result was read.
    - With the wall judged, 15 of the 18 miss the goal (7 of 15 in the first set, searched again). A tip-to-pipe
      gradient of 25 K already puts the wall off by a factor of 1.35. Smooth errors are not safer than sharp ones.
    - Uniform offsets have a limit: 80 K warmer is fine, 80 K cooler runs into the load limits and misses by 3.9
      tolerances. A 15 s reheat first does not rescue it (3.1).
    - A hot spot is as bad as a cold one. A spot 150 K colder misses wherever it sits, least near the pipe.
    - An uneven first blow (tip 60 K hotter or cooler when blown) is the worst flaw: wall off by a factor of 2.8 to 6.8.
  - *Drivable flow* is the score that came out of this (`control/drive.py`, `step.flow_response`). Each tool's
    effect on the starting piece is one linear solve: the flow per Pa of air, and per N of jack at each allowed
    height. The piece can then be driven to (start + loads x effects), with loads up to the primitives' limits.
    That is a first-order estimate of the strategy's reachable set from that piece, and its distance from the goal
    is a predicted miss in the goal's own tolerances. The nominal piece is known to reach the goal, so the
    estimate's error there is carried over as a correction. Nothing in it is specific to axial symmetry.
    - It was built on the first set (rank agreement 0.96) and then fixed. On the second set: rank agreement 0.80
      (90% interval 0.56 to 0.92 over resampled cases), within one tolerance of the simulator for 14 of 18, on the
      wrong side of the tolerance for 3 of 18. A check takes a few seconds against some 35 simulations.
    - Next best on the second set is the stiffness pattern, 0.55 (0.13 to 0.85). It cannot see that a uniformly
      cold piece runs out of load. No other score carried over (0.44 or less). Drivable flow beats the stiffness
      pattern in 95% of resamples, which is suggestive, not settled.
    - It overrates flaws of shape alone (grooves, a small first blow) by 0.7 to 0.9 tolerances: real blowing
      smooths them out, and a first-order estimate cannot. It underrates the worst misses (9.4 called 3.9).
  - Limits of all this: one strategy, one goal, one nominal piece, and the estimate needs a nominal run that
    reaches the goal. Only 3 of the 18 new pieces met the goal, so yes-or-no counts say little there. Ground truth
    is the best result found, so true misses may be somewhat smaller.
  - Transport distance between curvatures (the difference of tangent direction along the outline) sees only
    shape, so it cannot judge a starting piece's temperature. As a measure of how well a result matches its
    goal it tracked both the miss and the wall error.
- **Not written yet:** a grammar for composing primitives, or primitives such as tap-trim and paper-blow.

### Off the pipe and into the annealer

    uv run python studies/make_piece.py pieces/vase_annealed.toml OUT_DIR
    uv run python studies/annealing.py run          # then: table, figure

![Tension while the vase cools, and what nine ways of cooling leave](notebook/figures/annealing.png)

`pieces/vase_annealed.toml` carries on after `vase.toml`: the vase stiffens on the bench, is cracked off at the
neck, soaks 30 minutes at 510 C, ramps to 370 C in an hour and to room temperature in another. It ends with
0.3 MPa of tension, against a goal of 2.

- **Carrying on.** A problem file with `after = "other.toml"` has no gather; its stages follow that file's.
- **New primitives.** `rest` keeps turning with the pipe open, so the bubble stays at the room's pressure
  while its air cools (with the pipe capped, 60 s of cooling sucks the vase's base in by 5 mm). `crack off`
  cuts the piece at a height and discards the pipe's side. `kiln` holds a temperature or ramps evenly to another.
- **Cracking off** is a cut along a level line (`mesh/cut.py`): the outline below it is meshed afresh and the
  fields are carried over. Each face must cross the line once. The rim is left as cut: no fire polish.
  Its regime is stiff glass, 10^8 Pa.s or more on average over the surface. PROVISIONAL.
- **Standing.** Off the pipe the piece stands on its base on a plate, under gravity, open at the top. The
  plate is at the annealer's temperature, or the bench's, with a contact conductance of 100 W/m^2/K
  (PROVISIONAL). The inner face stays a cavity face at the room's pressure. It still exchanges heat as an
  enclosure does, which suits a narrow neck and overstates how well a wide bowl holds its heat inside.
  Only `wait` and `kiln` are allowed from then on, and their inputs are held a minute at a time.
- **A goal may be a stress**: `goal.stress = 2` judges the largest tension anywhere in the glass, in MPa, at the
  end of the stage, with or without a curve. Temporary stress counts if the piece is still cooling.
- **What the ways of cooling leave** (`studies/annealing.py`), largest tension in the cold glass:

  | Way of cooling | Tension left, MPa | Shape |
  | --- | --- | --- |
  | Annealed | 0.3 | |
  | Cold before the annealer (400 s on the bench), full soak | 0.3 | |
  | Put away soft (15 s on the bench, 704 C) | 0.3 | 0.7 mm shorter |
  | Annealer at 600 C | 0.3 | 0.7 mm shorter |
  | Cold before the annealer, soak 3 minutes | 1.7 | |
  | Ramp from 510 to 370 C in 3 minutes | 1.8 | |
  | Taken out at 510 C | 6.1 | |
  | Annealer at 420 C | 9.8 | |
  | Left on the bench | 22.6 | |

  The soak matters only for a piece that arrives with stress in it; the ramp and the annealer's own
  temperature matter for every piece. None of these reaches a crack risk of 0.5 with the provisional strength.
- **Cost.** Three hours of cooling take about 300 solver steps. A whole way of cooling runs in 40 to 100 s,
  most of it the minute on the bench before the cut.

## A library of mistakes

`glass_fem/mistakes` is an opt-in library of 100 flawed pieces for testing frameworks with: distance measures,
applicability checks, controllers that must recover. Nothing else depends on it.

    from glass_fem import mistakes
    ex = mistakes.load("blew with a hot tip")
    ex.state, ex.nominal, ex.next, ex.goal      # the flawed piece, its nominal twin, the next stage and its goal

- **What an example is.** The nominal vase with one common mistake made on the way, handed over at a station:
  the gather, or the end of one of the vase's five stages. `catalog.toml` says what the glassblower did and how
  the process is changed to do it. 82 are made by running the changed process. 18 are written into the piece's
  fields, for what no tool here can do (a torch, a wet tool, lost air); the figure marks them.
- **Built pieces** are in `library/mistakes`: one snapshot per example, the nominal piece at each station, and
  the piece each example becomes if the rest of the vase is made regardless (`carried/`). `index.json` holds
  everything measured. `studies/mistakes.py build`, `carry`, `norms`, `choose` and `figure` remake it (25 minutes).
- **Norms.** `mistakes/norms.py` measures each example against its nominal twin 23 ways: temperature (mean,
  spread, peak, pattern, slope, tip-to-pipe tilt, skin), outline, length, width, direction, wall (largest, spread,
  mean, tilt), glass, stiffness (level and pattern), viscous work, stress, air and pressure. Each has a unit, about
  what a glassblower would notice. The units are provisional judgments.
  - The same process on a slightly different mesh is at most 0.54 of a unit off in any norm. That needed fields
    read on 20 rings along the wall, not 60: with 60 the temperature slope was 4 units off and the wall 2.
  - Examples are told apart by their largest difference in any norm. Every kept example is at least 1.46 units
    from the others at its station (median 3.25).
  - No example moves `stress`: every station is in the hot shop. Cooling mistakes are a gap.
  - `T tilt` and `wall tilt` were added because nothing else saw where along the piece a flaw sits: a cold band
    on the shoulder and one near the tip were the same example.
- **How the 100 were chosen.** 125 candidates were written before any was built. Of those, 3 destroy the piece
  (a reheat with the pipe tilted up ruptures it; pipe down, it runs off the pipe), 7 are too faint to notice, 6 are
  within a unit of another example in every norm, and 9 were the nearest to others once 100 were kept.
  `library/mistakes/dropped.json` lists them with reasons.
- **What the mistakes cost** if the rest of the vase is made regardless, judged by the nominal vase's outline
  (2 mm) and wall (20%): 28 still make the vase, 67 miss by up to 18 tolerances, and 5 cannot be finished (the
  next tool refuses a piece outside its limits, the piece ruptures, or the run fails).
  - Size at hand-over says little about cost: over the 81 examples handed over before the last stage, no norm's
    rank agreement with the final miss is above 0.44. A bubble that lost 30% of its air is 60 units off in pressure
    and still makes the vase. A gather 40 K hotter at the tip and 40 K cooler at the pipe is under 2 units off and misses by 8 tolerances.
- **What building it turned up in the simulator.**
  - Glass that runs off the pipe was not an event: the mesh grew without bound (a gather held pipe-down for 5 s
    is 370 mm long after 2.9 s), and the build had to stop such runs itself. It is now a `runaway` event, and a
    scheduled run stops with `RunAway` (that gather at 2.7 s, 127 mm long).
  - Carrying on from "held the gather pipe-up" failed in the remesher with a `KeyError`. The glass had run over
    the end of the pipe and its surface crossed the pipe's face, which the simulator did not notice. It now
    stops with `SelfContact` when that happens.
- Figures: `notebook/figures/mistakes.png` (every example against every norm) and `mistakes_gallery.png`.

## Open items

### Differences between glasses

For now every piece is treated as one glass, and colors are assumed fully compatible: they change only how the
result looks. This should eventually be modeled systematically. Industrial glass modeling tracks these differences
closely, so there is literature to draw on; art-focused simulators, as far as we know, neglect them, and some of the
most interesting effects in studio work come from them.

| Property that differs | Effect to capture |
| --- | --- |
| Viscosity at a given temperature | Stiff colors stand proud or resist blowing; soft ones thin, spread and bleed |
| Expansion, and the temperature where it sets | Permanent stress around canes and overlays; checks and delayed cracks; bends in bi-material canes |
| Absorption and emission | Dark colors heat and cool faster, so they move differently in the glory hole |
| Surface tension | Spreading or beading of one glass on another, as in reactive and lace patterns |
| Density | Slow sinking or floating in long, hot holds |

Where the code stands: `Glasses` already holds these properties per glass ID, and the solid flow, heat and stress
kernels read them per element. What assumes a single glass:

- `mesh/remesh.py`: no internal interfaces are kept, and stress and temperature would smear across one.
- `refmap.py` and `render/`: one chart; canes are drawn afterward and do not act on the flow.
- `shell.py` and `thermal/shell.py`: one glass per shell, with no glass layers through the wall.
- No interfacial tension between glasses, and no canes too thin for the mesh. Those need an averaged
  (homogenized) law, with viscosity and thermal strain that depend on the cane direction. Twisted canes also
  break the r-z symmetry of the stress, so their full effect needs 3D.

## Conventions

- SI units, temperatures in deg C, gas temperatures in K. Coordinates are `(r, z)`.
- Boundary edges run with the glass on their left. Edge tags: `BONDED`, `FREE`, `CAVITY + k`.
- Close a cavity with the axis or a plane of constant z. Neither needs edges.
- `Controls.gauge[k]` is the pressure of an open cavity above ambient. NaN seals it as an ideal gas.
- `Controls.env` is a thermal `Environment`; None holds temperatures fixed. Its two zones, split at
  `z_edge`, represent partial insertion in the glory hole. `RemeshOptions.h_surface` resolves chilled skins.
- `Controls.tools = toolset(jacks(...), ...)`: up to 4 rows. Position is `at` plus `velocity` within the window
  `during`, in simulation time. Give marvers a `length` so they do not run into the gripped glass.
- `step(state, controls, params)` is pure. If it fails it returns the input fields with
  `diag.converged = False`. `advance` adapts dt and raises `StepFailure` with the last good state.
- State arrays have their true size. Padding to size buckets happens at the JIT boundary in `step.py`.
