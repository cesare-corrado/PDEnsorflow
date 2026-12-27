# Physics

This sub-module of `gpuSolve` defines the Physics of the problems as classes.   
These classes are designed to handle data and matrix assembly of a specific problem and to advance one time step.   
It contains the following modules:

* `HeatSolver`: Solves the heat equation (parabolic solver)
* `MonodomainSolver`: Solves the heat monodomain Problem. In inherints from HeatSolver for the solution of the diffusion.

* `ElasticitySolver`: a hyperelastic solid in large deformations, at rest or in motion (see below).
* `NavierStokesSolver`: incompressible flow, viscous (Navier-Stokes) or not (Euler) (see below).
* `PressureCorrectionSolver`: the same flows in time, velocity and pressure one after the other (see below).

`HeatSolver` and `MonodomainSolver` can save and resume their state:

* `checkpoint()` returns `{'ionic_model', 'time', 'num_nodes', 'Vm', 'state_variables'}` at `ctime()`, every nodal array in the user's node order, so it does not depend on the renumbering setting.
* `restore_checkpoint(checkpoint)` sets the potential, the cell-model state and `ctime()`, before or after `finalize_for_run()`. It refuses a checkpoint from another mesh or cell model. The CG warm-start history is not restored, so a resumed run agrees with an uninterrupted one to within the CG tolerance.

`MonodomainSolver` also gives what a binary state file of the reference simulator holds besides the state: `ionic_current()`, the Iion of the last step (minus the cell model's dV/dt, uA/uF), and `cell_parameter(pname)`, a cell or plugin parameter at every node; both in the user's node order.

It also contains two monitoring / conditioning classes:

* `LatDetector`: records local activation times during a run, the equivalent of the reference simulator's LAT detection (user guide 22.1/22.2/22.8). The caller feeds it `check(vm, t)` once per step; the parameter-file front end builds one per `lats[]` entry and does that itself (`num_LATs`, `LAT_ID`, `lats[].method/.threshold/.mode/.all/.start/.ID`). Only Vm is measured: `measurand = 1` (Phie) needs an extracellular solve this library does not perform, so such an entry is reported and dropped. Two execution knobs exist, both off by default. `set_use_graph_check(True)` runs one step as a single compiled graph, traced once in `init()`: it writes a byte-identical activation file and roughly halves the cost of a step on an idle RTX 5090 at every size from 63k to 4M nodes (e.g. at 1M nodes, `all = 0`: 1418 us against 625 us). Switch it on for a run of any length; it is off by default only because a caller that steps a handful of times never amortises the trace. `set_use_deferred_count(True)` keeps the per-step activation count on the device, so `check()` answers with a scalar tensor and no host wait: it measured **slower** in all sixteen configurations tried (by 100 to 220 us per step, 63k to 4M nodes), because the read-back also paces the eager queue, so it is for a caller that must never block rather than for speed. `Tests/DEVTESTS/LAT/lat_detector_scaling.py` reproduces both measurements, and needs an idle GPU to mean anything.
* `Prepacer`: conditions the cell models *before* a run, the equivalent of the reference simulator's `prepacing_*` parameters (user guide 22.3&ndash;22.7). It paces single cells for `beats` beats at `bcl` and hands every node the state of its cell at the moment matching the node's place in the activation sequence, read from a per-node activation-time file (the one `LatDetector.write()` writes with `all = 0`). It must run after the initial condition and before `finalize_for_run()`, and it writes its result through `restore_checkpoint()`.

`Prepacer` paces **one cell per mesh region** by default, which is what the reference does and costs a single cell on a homogeneous mesh. `set_group_by_region(False)` paces one cell per node instead: the same ODEs with the conductivity switched off, needed once a cell parameter varies *within* a region. The two agree to the bit when the parameters are uniform. Left unset, the choice is automatic: one cell per node as soon as a cell parameter was registered as a per-node (`'nodal'`) property, one per region otherwise.

## Nonlinear problems

`ElasticitySolver` and `NavierStokesSolver` derive from `NonlinearPhysics`: the mesh, the imposed values (`impose(select, value, components)`), the Newton or Broyden solver, GMRES and its preconditioner (`'preconditioner': 'amg'` or `'lu'`). `ElasticitySolver` takes `'fused_kernels': True` for the XLA kernels of `NonlinearAssembler` (default False), and `'warm_columns': True` to start the solves of the columns of the cavities from the last ones (default False; on the four-chamber heart 5 GMRES iterations per column instead of 51). `'device_arrays': True` keeps the element arrays of the assembler on the device (default False; 14% faster on the four-chamber heart, the same results). With `fused_kernels`, `stretch()` (the fibre stretch that the active tension reads at every step) runs in an XLA kernel too: 15 times faster on a ventricle of 86,016 tetrahedra, the same to 7e-16. With it, the places of the Jacobian entries kept on the device and the surface loads of a cavity kept for the last displacement (`CavityVolume`), the four-chamber heart takes 443 s instead of 540 s for loading + 100 ms, the same cavities (0.0 difference) and the same linear solves. `'predictor': 'linear'` starts the Newton method of a time step from the extrapolation of the last two steps, u_n + (u_n - u_n-1) dt/dt_prev, and the cavity pressures alike (default `'constant'`: the last solution); the relative tolerance keeps multiplying the residual of the last solution (`set_reference_residual` of the nonlinear solvers), so the target is the usual one and the better start saves iterations instead of buying accuracy (four-chamber heart, loading + 100 ms: 540 s instead of 611 s, the same cavities). Not with the generalized-alpha method. `U()`, `field(number)` and `reaction(select)` give the results.

### ElasticitySolver
Sub-module `mechanics`: `HyperelasticForm`, `PressureLoad` (a pressure that follows the deformed surface) and the materials `NeoHooke`, `MooneyRivlin`, `Guccione`, `HolzapfelOgden`. The default formulation has two fields, displacement (order 2) and pressure (order 1), and includes the incompressible limit (`'kappa': None`). `solve(load)` increases the loads in steps, shorter after a failure. The fibres are one vector per element, or one per quadrature point (`FunctionSpace.quadrature_points`): use the second where they turn fast, see `Tests/FEM/Elasticity`. A new material derives from `AbstractMaterial` and gives its energy and the two derivatives of it. `volume_law` chooses the energy of the change of volume, `'quadratic'` (default) or `'logarithmic'`. The constants of `Guccione` (`c`, `bf`, `bt`, `bfs`) and of `NeoHooke` (`mu`) are numbers or one value per element. `RegionMaterial({'materials': [...], 'index': ...})` puts a different law in each part of the body (e.g. Guccione in the myocardium of a heart, neo-Hooke in its valve planes): every law is evaluated on every element and masked, so prefer one law with values per element to one material per region with the same law.

```python
solver = ElasticitySolver({'kappa': None})
solver.set_mesh(box_mesh((20, 4, 4), (10.0, 1.0, 1.0)))
solver.set_material(NeoHooke({'mu': 2.0}))
solver.impose(lambda x: x[:, 0] < 1.0e-9)
solver.add_pressure(lambda x: x[:, 2] < 1.0e-9, 0.004)
solver.solve()
u = solver.displacement()
```

#### Motion, viscosity and surrounding tissue
`advance(dt)` goes on in time. `solve()` finds a state of rest, with none of the terms below, and sets the velocity to zero.

```python
solver = ElasticitySolver({'kappa': None, 'rho': 1.0, 'viscosity': 100.0})   # g/cm^3, kPa ms (mm, ms, kPa)
solver.add_support(epicardium, {'normal_stiffness': 0.1, 'normal_damping': 5.0e-3})  # kPa/mm, kPa ms/mm
solver.advance(1.0, load=1.0)
```

* `rho` is the density at rest, in the units of the rest: with mm, ms and kPa it is in kPa ms^2/mm^2, that is g/cm^3, and with m, s and Pa in kg/m^3. With 0, the default, every step is an equilibrium. The scheme is the one of Wood, Bossak and Zienkiewicz, of second order for the displacement and the velocity: all the forces, and J = 1 for an incompressible solid, hold at the end of the step. `rho_inf` (default 0.5) is the factor of the fastest vibrations at each step: 1 keeps them, 0 removes them. `time_scheme` `'generalized_alpha'` (opt-in) is the method of Chung and Hulbert: the stress, the loads, the dashpots and the active tension hold at w = (1 - af) u_new + af u_old, af = rho_inf/(rho_inf + 1). For the same `rho_inf` it damps the slow vibrations less (oscillator, 10 steps per period, 200 steps, rho_inf = 0.5: 37% of the amplitude lost against 78%). With `rho_inf` 1 it is the implicit mid-point rule of the reference code of Chapelle, Moireau and coworkers: it keeps the angular momentum of a free hyperelastic body, and a viscosity removes exactly the energy that it dissipates; fast vibrations started by initial data that are not exactly incompressible are not damped, so that the velocity is noisy. The displacement is that of the end of the step, the pressure that of w.
* `viscosity` adds the stress `viscosity dE/dt` to the second Piola-Kirchhoff stress, E being the Green-Lagrange strain.
* `add_cavity(select, pressure)` returns a `CavityVolume` (which keeps the surface loads of the last displacement: a Newton iteration asks three times for the same ones): the volume that a lining encloses, V = 1/3 int x.n da on its deformed facets of order 2, and a cavity pressure that does the work `pressure dV`. Each opening of the lining (a valve, a vein) is closed by its own cap, the cone from the edges of the opening to the mean of its vertices; one apex for all of them would add the volume of cones across the cavity. The closed surface is made of facets whose nodes are mesh nodes or means of them, so that dV/du = int N_a n da is exact (checked against differences), and the force of the pressure on the cap goes to the nodes of the opening; its derivative joins all of them and the GMRES products include it (Newton: 4 iterations on an inflated ventricle, 9 without it). `cavity_volumes()` returns the volumes. Meshes with valve planes as part of the tissue (four-chamber hearts) select closed linings and need no cap.
* `set_circulation(model)` joins the cavities of `add_cavity` to a model of zero dimension (`gpuSolve.physics.circulation`): their pressures become unknowns of `advance`, found with the displacement by `BorderedNewton`, with the equation V(u_new) - V(u_old) + dt Q(p_new) = 0 for each cavity, Q being the mean flow out of the cavity in the step. With both valves closed Q = 0: the volume stays the same and the pressure is the multiplier that keeps it so (to 1e-10 of the volume). `Windkessel` gives each cavity an atrium at a given pressure and a three-element Windkessel through two ideal valves; a step is solved with given states of the valves, and solved again when the pressures disagree with them; `advance` returns False if no state agrees. The load factor multiplies the cavity pressures: give `load=1` to `advance`. Units: resistances in kPa ms/mm^3, compliances in mm^3/kPa.
  `CircAdapt` is the closed circulation of CircAdapt (version 2015, the equations of Augustin et al. 2021, Appendix A): four chambers, aorta, pulmonary artery, venae cavae and pulmonary veins, six valves with inertia and two peripheral beds; the cavities of the solid replace some of its chambers (`{'cavities': ['LV']}`), the others are spheres whose wall is a sarcomere. No septum (TriSeg) and no pericardium. The blood is conserved exactly. Its valves close smoothly, so a step is never solved again. Alone (`cavities: []`, `advance`), after 30 beats it agrees with the circulation tool of the reference simulator run with the same parameters on the left ventricle (peak pressure -0.5%, stroke volume -1.7%) and on the aorta (-1%), less on the right ventricle (-7.5%) and on the atria (-20%). The defaults are those of that tool, in SI units; the shortening velocity (14 um/s) and the activation time (0.15 s) of the atria were measured on its output. Every valve has the same length in its inertance (`valve_length`, default the square root of 500 mm^2): with the square root of the area of each valve, the flow through the tricuspid valve differs from the tool by up to 38.9 mL/s, with one length by 7.5 mL/s. The chambers that are cavities take the volumes of the solid at the first step and after every `solve` (such as the loading of the cavities): their areas set the inertance and the Bernoulli loss of their valves. Before this fix the chambers kept the volumes at rest through the loading (the left atrium of the four-chamber heart 60.2 mL against 78.9 mL in the solid), and the flows through the open venous orifices were wrong (pulmonary up to 23 mL/s from the reference). With the fix, over a full beat of that heart the largest pressure gap to the reference falls from 1.11 to 0.28 mmHg in the LA, 0.40 to 0.23 in the RV and 0.37 to 0.23 in the RA. The LV gap (1.03 mmHg) is a lag of the reference: it solves the state at t_n+1 with the tension at t_n (one mechanics step); moved by 1 ms, the gaps of the four cavities are 0.19 mmHg or less.
  BorderedNewton solves with the stiffness of the solid at a given pressure: a solid whose inflation has a largest pressure (neo-Hookean, about 1.24 mu h / R) cannot pass it, though the coupled problem can. Use a stiffening law (Holzapfel-Ogden, Guccione) for a beat.
  Several cavities are joined together: their pressures are all unknowns of the same solve, and a wall between two cavities (a septum, or the plane of a valve meshed as tissue) carries both pressures. With closed cavities (`{'caps': False}`) no cap is needed. Checked on the four cavities of `FourChamberBox`: with all valves closed the volumes stay constant to 1e-9 and the solid under the pressures found keeps them without the circulation; with `CircAdapt` see `Tests/FEM/Elasticity/fourchamber.py`.
* `add_support` puts a viscoelastic tissue on a part of the surface: springs and dashpots in parallel, along the normal at rest (the solid slides), or in every direction. It is a Robin condition. The tissue has no memory other than that of the dashpots. `add_support(select, config, resettable=True)` lets `reset_supports()` move the rest of its normal springs to the present displacement and keep their force there as an `ElementPressure` (a pressure that follows the surface, one value per element behind it: p_e = k/A int u . cof(F) N dA). The reference simulator does this after the loading of a run with a circulation (`nspring_update` 1, its default, with `nspring_config` 1); the front end maps it. On the four-chamber heart this step raises the cavity pressures at fixed volume (LV 10.00 to 10.67 mmHg, the reference 10.68). Over the first 200 ms the largest gap to the reference falls from 2.5 to 1.0 mmHg in the LV and from 2.0 to 0.2 mmHg in the RV. Order 1 in 3D only.
* Without inertia the viscous terms use the backward Euler method, of first order.
* For an incompressible solid the iterations of GMRES grow when the shear wave crosses only a small part of an element in a step (about 180 per solve at worst, on 8 cells per side); with a finite `kappa` they do not.

* Damping of Rayleigh: `'mass_damping'` (1/ms, needs `rho`) and `'stiffness_damping'` (ms) add `mass_damping rho M v + stiffness_damping K v`. K is the stiffness of the volume (material and geometric, without the loads of the boundary) at the displacement of the beginning of the step: the term is linear in a step and its derivative is exact (two Newton iterations per step on a block). Without inertia every mode then relaxes with the time constant `stiffness_damping` (checked against the backward Euler formula to 1e-6 at small strain). In the mixed formulation (the default) only the block of the displacement is used: the equation of the pressure is not damped, so a mode does not relax with exactly `stiffness_damping`; the step matches the linear prediction `(J + stiffness_damping/dt K_uu) U1 = J U*` to 1.4e-6. Until 27 December 2026 this case failed at the first step.

#### Active contraction
`set_active_stress(ActiveStress(tension, {'fibres': ...}))` adds the stress of the contracting fibres to any material, and `advance(dt, calcium)` follows it in time, with one equilibrium per step and no inertia.

```python
solver.set_active_stress(ActiveStress(LandTension(), {'fibres': mesh.Fibres()}))
for calcium in trace:            # uM, one number or one value per point of the mesh
    solver.advance(1.0, calcium) # ms; False when there is no equilibrium
```

* `LandTension` computes the tension (kPa) from the calcium, with the human model of Land et al. (2017). `PrescribedTension` takes a known value. `TanhTension(nelem, {'activation': t_act, ...})` is a function of the time since the activation of each element (Niederer et al. 2011), with the parameters, the units and the defaults of the TanhStress plugin of the reference simulator; it agrees with a single cell of that plugin within 1e-5 kPa, with and without the length dependence (`ldOn`). `cycle` repeats the twitch. With k activation times per element (shape (nelem,k), such as the times of its nodes; the parameters may have k values too) the tension of an element is the mean of the k tensions, as in the reference, which computes the tension at the nodes and interpolates it to the element centre (`ldOn` 0 only). The front end uses it: on the four-chamber heart it halves the largest gap of the LV pressure to the reference in isovolumic contraction (5.1 to 2.5 mmHg). Another model derives from `AbstractTension`.
* `scaling` gives the second Piola-Kirchhoff stress from the tension `T` and the stretch `l` of the fibre: `'sqrt'` (default) `T/l`, `'scaled'` `T/l^2`, `'constant'` `T`. `fractions` adds a part of the tension along the sheets and their normals. There is no fibre dispersion.
* The tension depends on the stretch that the solver is computing. With a tension frozen during the equilibrium the contraction of a cube oscillates and fails, with steps of 2 and 0.5 ms.
* The coupling goes one way. The deformation changes neither the conduction nor the calcium, and the calcium bound to troponin is not taken from the cell.
* The calcium of the cell models is in mM: multiply it by 1000.

**Isometric tension of `LandTension` with the calcium of three cell models, 20th beat at 1 Hz, computed with the reference single-cell tool**

| Cell model | Largest calcium (uM) | Largest tension (kPa) | Time of the peak (ms) |
| --- | ---: | ---: | ---: |
| TenTusscherPanfilov | 0.60 | 25.4 | 87 |
| CourtemancheRamirezNattel (atrial) | 0.75 | 63.0 | 106 |
| Tomek | 0.38 | 2.2 | 117 |

The tension is very sensitive to the calcium, so the parameters must suit the cell model (`ca50` first). The cells must also be paced: from its published initial state, TenTusscherPanfilov gives a first transient of 0.15 uM.

### NavierStokesSolver
Sub-module `fluids`: `NavierStokesForm`, `SlipWall`, `PressureBoundary`, and `PCDSchur` with `InflowForm` for the preconditioner. Velocity of order 2 and pressure of order 1 (Taylor-Hood), on a fixed mesh. `step()` advances by `dt` (BDF2), `solve_steady()` finds the steady flow.

* Euler flow (`'mu': 0`): use slip walls, and give `graddiv` a value; add the Smagorinsky model (`cs`) when the mesh does not resolve the flow.
* Convective term (`convection`): `'skew'` (the default) creates no kinetic energy, `'conservative'` is div(u u) and creates no momentum, `'convective'` is (u . grad) u. All three give the same open boundary, zero stress: for div(u u) integrated by parts this means that rho (u . n) u is assembled there. Without that term the flux of momentum would be zero at the outlet, which feeds energy to the flow: the first step fails.
* Viscous term (`symmetric_stress`): `True` (the default) is div(mu (grad u + grad u^T)), `False` is div(mu grad u). Neither creates momentum inside the fluid, and with a constant mu the flow is the same; only the condition on an open boundary changes. Use `False` when a developed channel flow must leave without a disturbance.
* Given pressure on an inlet or an outlet: `impose_pressure(select, value, total)`. `total=True` (the default) gives p + rho |u|^2 / 2, `total=False` gives p. The value is a number or a function of the time, and the viscous stress is zero there. The velocity is free: impose its tangential components as zero for a flow at a right angle to the boundary.
* The `'amg'` preconditioner suits the time steps; the multigrid of the velocity chooses its smoother from the asymmetry of the matrix (`'auto'`, see `gpuSolve/linearsolvers`). Until 27 December 2026 it had always the Chebyshev one, and a channel at mu = 0.01 on 16 x 8 cells (a mesh Peclet number of about 3) failed its first step: GMRES stalled. It now takes the Jacobi one there, 36 to 39 GMRES iterations per solve (on 32 x 16 cells 39 to 43 instead of 48 to 53), and keeps the Chebyshev one in a steady cavity (41 iterations instead of 68 with Jacobi). For a steady flow where convection dominates use `'lu'`. For an obstacle in a much larger domain, in 2D, use `'direct'`, which factorises the whole matrix on the host.
* Flow in an unbounded domain: start from the stream (`set_initial_condition`), since Newton fails from a fluid at rest, and impose the velocity also where the stream runs along the outer boundary. The fluid must not enter through an open boundary: the steady problem can then have no solution. `Tests/FEM/NavierStokes/naca.py` is an example.

### PressureCorrectionSolver
Incremental pressure correction (the family of the Chorin-Temam method), BDF2, with the data and the conditions of `NavierStokesSolver`. Each sweep solves a linear problem for the velocity (GMRES with Jacobi) and a Poisson problem for the pressure correction (CG with multigrid). Forms: `MomentumForm` and `SlipMomentum`.

* Use it for 3D flows around an obstacle in a large domain, where no preconditioner of the monolithic solver works well. In 2D `NavierStokesSolver` with `'direct'` costs the same and has no error of splitting.
* `sweeps` (default 2) repeats the two problems in a step; many sweeps give the result of `NavierStokesSolver`. One sweep is the classical method: use it only if the fluid crosses less than about one of the smallest cells in a step. Beyond that the flow can be wrong without any failure.
* The first step starts from the pressure given to `set_initial_condition`, zero by default.
* With viscosity, a given pressure (`impose_pressure`) has the condition of `NavierStokesSolver`, on the normal stress: -p + c mu n . grad u . n = -P (c = 2 with the symmetric stress). The pressure at its points has two parts: the given one, P or P - rho |u|^2 / 2, that the correction brings at once, and the viscous one q, a force -q n on the velocity, that follows the rotational term. Until 27 December 2026 q was zero; with the symmetric stress the steady flow of a channel driven by a pressure drop then differed from the monolithic one by 3e-2 of a speed of 0.13, on 6, 12 and 24 cells along it (now 1e-9). On a ramped pressure drop the gap to the monolithic solver now falls with dt (1.9e-3, 8.9e-4, 4.0e-4 at dt 0.1, 0.05, 0.025), where before it stopped at 2.6e-3; the start of a channel without friction keeps its accuracy. Without viscosity (mu = 0) the normal stress is -p, and the points take P.
* There is no `solve_steady`: advance in time.

**Time per step of the two flow solvers (RTX A2000, GPU in use)**

| Flow | Unknowns | Pressure correction, 2 sweeps (s) | Monolithic (s) | Preconditioner of the monolithic solver |
|------|---------:|------:|------:|---|
| Cylinder, 2D | 16,688 | 0.33 | 0.22 | `'direct'` |
| Cylinder, 2D | 65,632 | 0.48 | 0.59 | `'direct'` |
| NACA 0012, 2D | 41,952 | 0.85 | 0.65 | `'direct'` |
| Sphere, 3D | 56,956 | 0.82 | 8.25 | `'amg'` (GMRES stops at its limit in the first steps) |
| Sphere, 3D | 120,368 | 1.51 | not run | |
| Sphere, 3D | 400,292 | 5.20 | not run | |

Examples: `Tests/FEM/Elasticity` and `Tests/FEM/NavierStokes`.
