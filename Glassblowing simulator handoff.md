# Glassblowing simulator: handoff

Dec 28, 2026 · @okay

## Purpose and priorities

This document hands off the design of `glass_fem` (working name), a simulator for artistic glassblowing that runs on a Mac laptop with 24 GB of unified memory. Stage 1 is an axisymmetric prototype. The 3D code follows the same architecture.

Priorities, in order:

1. Artistic fidelity: shape, wall thickness and color pattern look right.
2. Numerical stability: a step never blows up, and it degrades gracefully when it struggles.
3. Computational efficiency on one laptop.
4. Control readiness: the simulator can sit inside trajectory optimization for tool control, and it flags trajectories that crack or break the piece.

Non-goals: exact mass or energy conservation, quantitative residual stress after quenching or annealing, and meshing the surrounding air.

### Open items

- [ ] Second point of additional information: the request announced two points and one arrived (tool control and crack detection). Fold the second in when it is provided.
- [ ] Confirm the default glass: a COE 96 studio soda-lime.
- [ ] Confirm the package name.
- [ ] Decide whether the constitutive code in `glass_mpm` is reused for the Tier C crack diagnostic.
- [ ] Confirm or drop the optional linearized m = 1 balance model (stage 1c).

## Physics model

The glass is an incompressible Newtonian fluid with temperature-dependent viscosity, in quasi-static force balance. Inertia is dropped: the Reynolds number is roughly 10⁻⁴ to 10⁻² across the working range.

| Effect | Treatment | Reason |
| --- | --- | --- |
| Viscosity | Vogel–Fulcher–Tammann fit per glass ID, log₁₀ η = A + B / (T − T₀) | One smooth law from gather to frozen glass |
| Viscosity cap | η ≤ about 10⁸ Pa·s in the flow solve | At 10⁸ a 10 cm piece sags at about 2.5 × 10⁻⁵ s⁻¹; the cap bounds conditioning |
| Gravity | Body force, rotating in the pipe frame | Sag is the main thing the blower fights |
| Pipe rotation | Centrifugal potential only | Coriolis is an inertial term; revisit for fast spinning of very hot glass |
| Surface tension | γ ≈ 0.3 N/m (approximate), implicit area energy | Capillary time ηL/γ is about 30 s at 10³ Pa·s and 1 cm |
| Cavity gas | Ideal gas per enclosed cavity | Blowing, and inflation from a capped pipe |
| Elasticity | Absent from the flow solve | Appears only in the crack diagnostic, on frozen glass |

### Default material

The default glass is a COE 96 studio soda-lime, with expansion coefficient 96 × 10⁻⁷ K⁻¹ by definition of the label. Published fixpoints for Spectrum System 96 transparents are below ([source](https://glasstips.blogspot.com/2012/11/characteristics-of-some-glasses.html), which calls its figures a guide only).

| Fixpoint | Temperature | Viscosity at the fixpoint |
| --- | --- | --- |
| Strain point | 476 ± 6 °C | 10¹³·⁵ Pa·s |
| Annealing point | 513 ± 6 °C | 10¹²·⁴ Pa·s |
| Softening point | 680 ± 6 °C | 10⁶·⁶⁵ Pa·s |

Fixpoint viscosities follow the [Lehigh glass-processing lecture on annealing](https://www.lehigh.edu/imi/teched/GlassProcess/Lectures/Lecture09_Hubert_Annealing%20and%20Tempering.pdf). Do not fit the viscosity law to these three points alone: the extrapolation to working temperatures is poor. Add at least one manufacturer datum near 10³ Pa·s.

Other properties are approximate soda-lime values to be replaced with data: density 2500 kg/m³, Young’s modulus 70 GPa, Poisson ratio 0.22.

## Time integration

Each time step minimizes one scalar function of the end-of-step node positions, so stability comes from a line search and not from a time-step limit.

```latex
x^{n+1} = \arg\min_x \; \Delta t\,\Psi\!\left(\frac{x - x^n}{\Delta t};\, x^n, \eta^n\right) + E_g(x) + \gamma A(x) + \sum_c E_c\big(V_c(x)\big) + B_{\mathrm{tools}}(x)
```

- Ψ is the Rayleigh dissipation function. For a solid element it is the volume integral of η D:D, with the velocity divergence-free.
- E\_g is the gravity plus centrifugal potential.
- γA is the surface energy of the free surface at the end of the step.
- E\_c is the gas energy of cavity c. For an isothermal ideal gas, E\_c = −n R T ln V + p\_atm V.
- B\_tools is a smooth barrier on the signed distance to each tool, plus a dissipation term on slip velocity.

By the Stokes–Rayleigh analogy, the step is an elasticity solve whose rest shape is the start-of-step shape. [Discrete Viscous Sheets](https://www.cs.columbia.edu/cg/DVS) builds its viscous forces this way from an elastic shell model.

Solver rules:

- Projected Newton with backtracking line search. Element Hessians come from automatic differentiation and are projected to positive semi-definite before assembly.
- A first implementation may take one Newton iteration per step, which is a semi-implicit linear Stokes solve. Full line-searched Newton is the target.
- Operator splitting per step: flow, then heat, then viscosity update, then failure monitors.
- The time step adapts to the Newton iteration count and to a cap of about 10% strain increment per step.

## Discretization and meshing

The 3D code is shell-first: a triangle surface mesh with a material column through the thickness at every vertex. Rods and solid elements attach through shared nodes, and every element type contributes a term to the same step function.

| Element | Used for | Incompressibility |
| --- | --- | --- |
| Viscous shell: triangles with hinge bending | Blown walls | Kinematic: thickness follows from area change, so no pressure unknown |
| Through-thickness column: K layers in a material coordinate ζ | Temperature, color layers, viscosity moments | Not applicable |
| Prism thick shell, extruded from the same surface mesh | Gathers around a bubble, thick bottoms | Per-prism volume constraint or mixed pressure |
| Viscous rod | Trails, stems, handles, cane | Kinematic: radius follows from stretch |
| Tetrahedra, quadratic velocity and linear pressure | Solid blobs and joints | Mixed pressure |

A gather with a bubble is topologically a shell, so thick walls use prisms on the extruded mesh. Tetrahedra are needed only for true solid blobs and stay coarse.

### Shell with a column

The shell sees the temperature profile through viscosity moments of each column.

```latex
\mu_k = \int_{-h/2}^{h/2} \eta\big(T(z)\big)\, z^k \, dz, \qquad k = 0, 1, 2
```

- μ₀ weights membrane dissipation, μ₂ weights bending dissipation, and μ₁ couples them when the viscosity is asymmetric through the thickness.
- Verify the exact dissipation densities against Batty et al. (2012) and Ribe (2002) before coding. Do not take them from this document.
- Sheet stretching is uniform through the thickness to leading order, so layers thin in proportion and ζ stays a material coordinate. A chilled skin enters through the moments.

### Remeshing

- Local edge split, collapse and flip on the surface mesh, driven by edge-length and curvature targets.
- Transfers: thickness conservatively, temperature per layer, reference map at cubic order or better.
- Joining two pieces of glass is an explicit weld operation at first, not emergent self-contact.
- A wall thinner than a set minimum is a rupture event, not a remeshing problem.

### Order of accuracy

Simulation elements stay low-order, and smoothness is added where the eye needs it. The render surface is the Loop subdivision limit of the simulation mesh, because refraction exposes normal discontinuities. Subdivision-shell elements (Cirak, Ortiz and Schröder 2000) are the upgrade if faceting still shows.

## Color

Color is a material label, so the code advects a smooth reference map and evaluates color only at render time. Colorant diffusion is negligible on working timescales, which makes Lagrangian transport exact and leaves remeshing as the only source of error.

- **State.** Each node and column level carries a chart ID and reference coordinates X in the chart where that glass was born.
- **Remeshing.** X is as smooth as the deformation even when the pattern is sharp. Interpolating it at cubic order or better gives a small geometric distortion and no blur. The high-order transport requirement lands here.
- **Evaluation.** Color is a texture or procedural function of X at any resolution. Pattern resolution is independent of mesh resolution.
- **Depth.** Layers sit in the column coordinate ζ, so overlays and encased color thin with the wall. The renderer applies Beer–Lambert absorption through the layers.
- **Material coupling.** The chart gives a glass ID, which selects per-color viscosity and absorption coefficients.
- **New glass.** A gather, bit, wrap or frit pickup creates a new chart.
- **Sub-mesh features.** Frit grains and the trapped bubbles of reticello are procedural detail in the chart, not simulated geometry.
- **Large twist.** Re-anchor a chart by composing maps when the gradient of X passes a threshold. Alternatively, run cane pulling as its own stage whose output cross-section becomes a new chart. [Virtual Glass](https://core.ac.uk/download/19880129.pdf) is prior art for cane design.

## Heat transfer

Heat is solved per column with implicit 1D conduction, plus lateral conduction along the surface and a two-band radiation model. The columns move with the material, so there is no advection term.

- **Column.** Start with 5 to 8 layers, clustered toward both surfaces. Each column is a backward-Euler tridiagonal solve, batched over vertices.
- **Lateral conduction.** A surface Laplacian per layer. With a diffusivity near 4 × 10⁻⁷ m²/s (approximate), heat spreads about 5 mm in 60 s, which matters at jack lines and necks.
- **Opaque band.** At long wavelengths glass emits and absorbs at its surface. Use surface exchange with the environment temperature, linearized implicitly.
- **Semi-transparent band.** Blown walls are optically thin to intermediate, so each layer emits and absorbs volumetrically with a per-color absorption coefficient. Rosseland diffusion is valid only inside thick gathers.
- **Environment.** Environment temperature and convection coefficient depend on where the piece is: bench, glory hole or annealer. View factors replace this later.
- **Tool contact.** A contact conductance times the tool-to-surface temperature difference, active where the contact barrier is active.

The band edge and the absorption coefficients are inputs. Take them from the soda-lime literature before trusting cooling rates. Per-color absorption is the mechanism by which dark colors heat faster in the glory hole.

## Tools, cavities and the air interface

Tools are rigid bodies with prescribed motion, each a signed-distance function with a slip coefficient, a contact conductance and a tool temperature. The air is never meshed.

| Tool | Shape | Tangential behavior |
| --- | --- | --- |
| Blowpipe or punty | Cylinder | Bonded; carries the rotation |
| Marver | Plane | Near no-slip (rolling) |
| Jacks | Two blades | Partial slip |
| Wet wooden block | Spherical cup | Near free-slip, on a steam layer |
| Paddle | Plane | Partial slip |
| Optic or dip mold (3D only) | Signed distance from a mesh | Near no-slip |
| Shears | Plane pair | Not contact: an explicit cut operation |

- Normal contact is a smooth barrier on signed distance inside the step function. Tangential contact is a dissipation term on slip velocity, so the step stays variational.
- A tool is a parameter vector plus a pose trajectory. Control code can then treat poses or forces as inputs.
- The slip values in the table are starting assumptions to calibrate against video of real work.

### Air

- Each enclosed cavity is an object with gas amount, temperature and volume, which give its pressure. Breath adds gas. A capped pipe inflates as the gas heats.
- The exterior is ambient pressure, a radiative environment and a convection coefficient.
- The systematic upgrade is view-factor radiation: glory-hole geometry, self-shadowing and exchange inside cavities.

## Failure detection: cracking and breaking

Temperature alone gives a safe-side constraint but cannot predict cracks. An elastic stress solve on the frozen part of the piece can, and neither needs viscoelasticity in the flow solver.

### Why flow and stress decouple

Glass stores stress only where its relaxation time, viscosity over shear modulus, is long compared with the process. With a shear modulus near 29 GPa:

- At the flow-solve cap of 10⁸ Pa·s the relaxation time is about 3 ms. Everything that flows is stress-free.
- At the annealing point a single-mode estimate gives about 90 s. Real stress relief there takes about 15 minutes, and about 15 hours at the strain point ([Lehigh lecture](https://www.lehigh.edu/imi/teched/GlassProcess/Lectures/Lecture09_Hubert_Annealing%20and%20Tempering.pdf)).
- The transition band where relaxation takes seconds to hours is therefore narrow: about 475 to 575 °C for System 96 transparents. This is an estimate; compute it from the viscosity fit.

Glass above the band cannot crack. Glass below it is rigid in the flow solve. The stress model is therefore a one-way diagnostic driven by the temperature history, with strains near 10⁻³ that never feed back on shape.

### Three tiers

| Tier | Model | Cost per step | Captures | Misses |
| --- | --- | --- | --- | --- |
| A | Temperature fields only | None | Necessary conditions: which glass is frozen, and how far it is from its freeze-in temperature | Geometry and constraint, so it raises false alarms |
| B | Instant-freeze thermoelastic | One sparse symmetric solve on the frozen subdomain | Thermal mismatch, gravity and tool loads on cold glass, cold joints, expansion mismatch between colors, deliberate crack-off | Relaxation inside the band, so it overestimates stress there |
| C | Tier B plus Maxwell relaxation in the band | Internal variables per quadrature point | Healing on reheat, rate dependence near the band | Structural relaxation, needed only for quantitative temper stress |

### Tier A: temperature only

- A frozen mask: temperature below the bottom of the band.
- A stress index: E α / (1 − ν) times the departure from the freeze-in temperature. The prefactor is about 0.86 MPa/K for a COE 96 glass.
- A fully constrained departure of about 60 K reaches roughly 50 MPa, a few tens of MPa being the usual practical strength of handled glass (approximate).
- Real tolerance is often far higher. One study measured a critical difference of 254 °C for raw soda-lime under an air jet at Biot number 0.3 ([Springer abstract](https://link.springer.com/article/10.1134/S1087659620060048)). The gap is constraint and cooling rate, which Tier A cannot see.
- Use in control: a hard state constraint that protected regions stay above the band. Sacrificial zones such as the moil and the punty are exempt.

### Tier B: instant-freeze thermoelastic

- Each point records its temperature when it cools through the band and forgets it when reheated above the band. The eigenstrain is α times the departure from that record.
- In a shell the through-thickness part is analytic per column. For a free plate, with θ the departure from the freeze-in temperature:

```latex
\sigma(z) = \frac{E\,\alpha}{1-\nu}\left[-\theta(z) + \frac{1}{h}\int_{-h/2}^{h/2}\theta\,dz + \frac{12\,z}{h^{3}}\int_{-h/2}^{h/2}\theta\,z\,dz\right]
```

- The mean and moment terms are restrained by the surrounding shell. They enter one global shell solve on the frozen region as force and moment resultants.
- Mechanical loads on cold glass (the cantilevered weight at a punty, jacking a cold neck) come from the same solve. The capped-viscosity flow stress is a first estimate of them, because rigid Stokes flow and incompressible elasticity share equations.
- Stress acquired below the strain point is temporary and stress frozen in from above it is permanent; the freeze-in record covers both cases.

### Failure criterion

Strength is dominated by surface flaws and tool marks, so the criterion is probabilistic. A Weibull risk over the frozen surface is smooth and differentiable, which makes it usable as a control cost.

```latex
P_f = 1 - \exp\left[-\int_{A}\left(\frac{\langle\sigma_1\rangle_{+}}{\sigma_0}\right)^{m}\frac{dA}{A_0}\right]
```

The scale σ₀ and modulus m are calibration inputs. Because strength scatter is large, fidelity beyond Tier B or C buys little.

### Tier C: relaxation in the band

`glass_mpm` already has a Prony-series Maxwell model with a thermorheological shift and a Markovsky–Soules fictive-temperature update, following Nielsen et al. (2010). A small-strain version on the frozen sub-mesh is Tier C. Structural relaxation stays off by default.

### Breaks that are not cracks

| Event | Detector |
| --- | --- |
| Blowout | Wall thickness below a minimum under cavity pressure |
| Drop-off | Neck radius below a minimum, or no bounded step exists |
| Collapse | Cavity volume near zero, or self-contact |
| Off-axis runaway | Center of mass beyond a recoverable offset (3D or the m = 1 model) |

Each detector returns a time, a location and a type, plus a smooth margin for optimization.

### Rollout

Tier A runs from the first stage 1 commit. Tier B is built and validated on the stage 1 solid model. Tier C waits until Tier B false alarms near the band are shown to matter.

## Control readiness

The simulator is a pure function, `step(state, controls, params) -> state`, so trajectory optimization can wrap it later without a refactor. The control algorithm itself is out of scope for this handoff.

| Control goal | Inputs it needs | Observable the simulator must expose |
| --- | --- | --- |
| Keep the piece balanced | Pipe rotation rate, pipe axis orientation | Center-of-mass offset from the pipe axis, and its moment |
| Distribute heat | Location (bench or glory hole), exposure time, tool contact | Temperature statistics per named region; distance of each region from the transition band |
| Shape the glass | Tool poses or forces, breath added to each cavity | Signed-distance error and thickness error against a target |
| Avoid cracking and breaking | All of the above | Tier A constraint, Weibull risk, event margins |

Design rules that follow:

- No hidden global state, and deterministic steps.
- Tools, environments and cavities are parameter vectors, never hard-coded scripts.
- Fixed-size padded arrays, so a controls sweep does not recompile.
- Every failure monitor returns a smooth margin as well as a flag.

### Gradients

Each step is a minimization, so the adjoint of a step is one extra back-substitution with the Hessian factor the step already computed. Within one gradient evaluation, remeshing is a fixed linear transfer operator. Barriers keep contact smooth.

### Balance needs a non-axisymmetric mode

The axisymmetric prototype cannot represent off-axis sag. The cheapest balance model is a linearized m = 1 azimuthal mode about the axisymmetric base state, where modes decouple. It is optional stage 1c and is listed under open items.

## Software stack and hardware

The solve runs in float64 on the CPU. The Metal GPU is for rendering and, later, for batched column physics in float32.

| Concern | Choice | Reason |
| --- | --- | --- |
| Precision | float64 | Viscosity contrast of 10⁵ or more; Metal has no float64, as the [jax-mps](https://pypi.org/project/jax-mps/) notes state |
| Element energies and derivatives | JAX on CPU with x64, `vmap` and autodiff Hessians | New energy terms cost a few lines |
| Linear solver | Sparse Cholesky or LDLᵀ (CHOLMOD or Apple Accelerate); SciPy SuperLU is enough for stage 1 | Surface-mesh sparsity is 2D, so direct factorization is cheap |
| Recompilation | Padded arrays in size buckets, with masks | Remeshing changes array shapes |
| Remeshing | Outside JIT, in NumPy or a C++ library | Connectivity edits do not trace |
| Other GPU frameworks | None for the solve | [Warp](https://nvidia.github.io/warp/v1.20/user_guide/compatibility.html) is CPU-only on macOS |
| Rendering | Headless Blender, Cycles on Metal | Subdivision surface plus reference-map attributes; the shader evaluates charts and absorption |
| State I/O | Snapshots of mesh, fields and tool state | Restart and rendering are decoupled from the run |
| Tests | pytest; every verification test in this document is automated | Agentic changes need a regression net |

The factorization time at 10⁵ shell vertices is expected to be near one second. That figure is an estimate and has not been benchmarked.

### Repository layout

```
glass_fem/
  materials.py      viscosity law, cap, per-glass properties
  state.py          state pytree, padding buckets, snapshots
  energies/         dissipation (solid, shell, rod), gravity, surface, cavity, contact
  step.py           incremental-potential Newton step
  thermal/          column solve, lateral conduction, radiation, environments
  mesh/             r-z triangles, meridian curve, remeshing, transfers
  refmap.py         charts, reference coordinates, re-anchoring
  tools/            signed-distance primitives, pose trajectories
  failure/          Tier A fields, Tier B solve, event detectors, Weibull risk
  control/          controls schema and observables (interfaces only)
  render/           Blender export and scripts
tests/              verification tests V1 to V9
notebook/           git-tracked LaTeX lab notebook with figures
```

## Stage 1 work plan

Stage 1 builds two axisymmetric models of the same piece, a solid r–z reference and a shell of revolution, and measures where the shell model fails. That measurement decides where the 3D code needs prism elements.

Axisymmetry assumes the pipe turns fast compared with sag. Transverse gravity then averages out, and the axial component and the centrifugal term remain.

| # | Task | Done when |
| --- | --- | --- |
| 1 | Scaffold: repository, state pytree, materials with viscosity law and cap, snapshots | Viscosity reproduces the fixpoint table; a snapshot round-trips |
| 2 | Solid r–z Stokes: quadratic-velocity, linear-pressure triangles with axisymmetric weights; step function with gravity, surface tension and one cavity; decoupled swirl solve | V1 to V4 and V9 pass |
| 3 | r–z remeshing: boundary resampling, interior remesh, field transfers | Volume drift below 0.1% over a full blow |
| 4 | Heat: 2D conduction in the solid model, two-band radiation, environments | V6 passes |
| 5 | Axisymmetric tools: marver, jacks, block and paddle as obstacles with slip and conductance | A jack-line necking run completes with no penetration |
| 6 | Shell of revolution: meridian curve, thickness, columns, viscosity moments, same energy terms | V5 passes; comparison report against the solid model for thickness-to-radius ratios from 0.02 to 0.5 |
| 7 | Reference map and render path: revolve to 3D, carry twist in the map, export to Blender | V2 and V8 pass; one rendered frame of a twisted-cane vessel |
| 8 | Failure monitors: Tier A always on, Tier B on the solid model, event detectors | V7 passes; a chilled cold neck flags and a uniformly hot piece does not |
| 9 | Scripted demo from a controls file: gather, marver, blow, jack, reheat | Runs end to end and writes notebook figures |

Implementation decisions that this document leaves open go to the owner before code is written, with the options and their trade-offs stated.

### Exit gate

The task 6 report states the thickness-to-radius ratio above which shell error is visible in shape or thickness. Stage 3 uses that ratio as the switch from shell to prism elements.

## Verification tests

Nine automated tests gate stage 1, each against a closed form or a fine-grid reference.

| ID | Test | Reference |
| --- | --- | --- |
| V1 | Uniaxial extension of a thread and of a sheet at uniform viscosity | Extensional viscosity of 3η for the thread and 4η for the sheet |
| V2 | Twist forward N turns, then back | Geometry and reference map return to the start |
| V3 | Inflation of a thick spherical shell at uniform viscosity | Closed form below |
| V4 | Capillary relaxation of a slightly perturbed viscous sphere | Analytic decay rate from the literature; look it up, do not derive it ad hoc |
| V5 | V3 in the thin limit, run with the shell model | Ṙ/R = pR / (12 η h), before surface tension |
| V6 | Slab cooling by conduction and two-band radiation | Fine-grid 1D reference |
| V7 | Free plate with a prescribed through-thickness temperature profile | Plate formula in the failure section |
| V8 | Width of a color edge after 20 twists with remeshing on | Independent of mesh size |
| V9 | Extensional sag of a hanging gob | Published slender-drop solutions; check Stokes, Tuck and Schwartz (2000) |

The V3 reference, with inner and outer radii R\_i and R\_o and pressures p\_i and p\_o:

```latex
p_i - p_o = 4\eta\,\frac{\dot R_i}{R_i}\left(1 - \frac{R_i^{3}}{R_o^{3}}\right) + 2\gamma\left(\frac{1}{R_i} + \frac{1}{R_o}\right)
```

It follows from the radial flow u = Ṙ\_i R\_i² / r² and the normal-stress balance on both surfaces. V3 and V5 together bracket the shell model between its thick and thin limits.

## Later stages

Five stages follow the prototype, the first of them optional, each gated on the one before.

1. **Stage 1c (optional): balance model.** Linearized m = 1 mode on the axisymmetric base state. Gate: off-axis sag of a tilted gob matches a small 3D check.
2. **Stage 2: 3D shell with columns.** Triangle shell, signed-distance tools in 3D, local remeshing, reference maps, Blender pipeline. Gate: reproduces the stage 1 shell results on axisymmetric cases, then shows sag under slow rotation.
3. **Stage 3: mixed dimensions.** Prism thick shells above the stage 1 thickness ratio, rods for trails and stems, the weld operation, new charts for added glass. Gate: a goblet assembled from bowl, stem and foot.
4. **Stage 4: solids and exchange.** Tetrahedra for solid blobs, self-contact, view-factor radiation, Tier C diagnostics. Gate: a piece with applied bits survives a reheat cycle without spurious crack flags.
5. **Stage 5: control.** Step adjoints, then trajectory optimization on the stage 1 model, then on 3D. Gate: an optimized reheat-and-turn schedule keeps the Tier A constraint and the balance margin on a case where a naive schedule fails.

The main technical risk is stage 3. Shell theory is wrong in thick regions by an amount that is not known until the stage 1 comparison report exists.

## References

Web sources (the Lehigh, glass-characteristics and Springer pages were read in full; the others from search excerpts):

- [Discrete Viscous Sheets](https://www.cs.columbia.edu/cg/DVS), Batty, Uribe, Audoly and Grinspun, ACM Transactions on Graphics 31(4), 2012. The shell template.
- [Virtual Glass thesis](https://core.ac.uk/download/19880129.pdf). Cane-pulling design software.
- [Giannopapa and Groot, level-set finite elements for container blowing](https://scite.ai/authors/jawm-hans-groot-Kgn8g8). The Eulerian alternative that avoids remeshing.
- [Lehigh lecture 9, annealing and tempering](https://www.lehigh.edu/imi/teched/GlassProcess/Lectures/Lecture09_Hubert_Annealing%20and%20Tempering.pdf). Fixpoint viscosities and stress-relief times.
- [Characteristics of some glasses](https://glasstips.blogspot.com/2012/11/characteristics-of-some-glasses.html). System 96 fixpoints; a guide, not manufacturer data.
- [Thermal shock of ion-exchanged soda-lime glass](https://link.springer.com/article/10.1134/S1087659620060048). Critical temperature difference under an air jet.
- [Warp compatibility](https://nvidia.github.io/warp/v1.20/user_guide/compatibility.html) and [jax-mps](https://pypi.org/project/jax-mps/). Platform limits on macOS.

Cited from memory; verify details before relying on them:

- Bergou, Audoly, Vouga, Wardetzky and Grinspun, Discrete viscous threads, 2010. The rod template.
- Ribe, A general theory for the dynamics of thin viscous sheets, 2002. Shell dissipation with through-thickness structure.
- Li, Kaufman and Jiang, Codimensional incremental potential contact, 2021. Mixing rods, shells and volumes in one step function.
- Cirak, Ortiz and Schröder, Subdivision surfaces: a new paradigm for thin-shell finite-element analysis, 2000.
- Nielsen, Olesen, Poulsen and Stang, Finite element implementation of a glass tempering model in three dimensions, 2010. Basis of the Tier C model in `glass_mpm`.
- Kaus, Mühlhaus and May, A stabilization algorithm for geodynamic numerical simulations with a free surface, 2010. Free-surface stability if the semi-implicit step is used.
- Stokes, Tuck and Schwartz, Extensional fall of a very viscous fluid drop, 2000. Reference for V9.
