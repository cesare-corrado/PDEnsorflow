# Tests/CICD/unit

Tier-1 continuous-integration tests: **fast, CPU-only** checks that run on every
push and pull request. `pytest` collects this folder by default
(`pytest.ini` `testpaths`).

## Current tests

### `test_basewriter.py` &mdash; `gpuSolve.IO.writers.BaseWriter`
Two scenarios (Python `unittest`, discovered by pytest) exercising the
variable-size GPU container that buffers the solution and flushes it in chunks:

* **iteration-based chunking (`every_N`)** &mdash; feeds `n` random tensors and
  checks that solutions stay in memory between flushes, a chunk is dumped only
  on exact multiples of `every_N`, and the final aggregated `.npy` matches the
  input exactly.
* **memory-based chunking (`max_chunk_mb`)** &mdash; with a tiny `1 MB`
  threshold, checks a dump is triggered as soon as the buffer exceeds it and
  that data is preserved across chunks.

The test is autonomous: it creates an isolated temporary directory in `setUp()`
and removes every artefact in `tearDown()`.

### `test_conjgrad.py` &mdash; `gpuSolve.linearsolvers.ConjGrad`
Assembles `A = M + K` on the coarse square mesh, prescribes a solution
(all ones, and a fixed random vector), and checks that the Jacobi-preconditioned
CG recovers it, once through the absolute tolerance and once through the
relative one (`toll = 0`, `toll_rel = 1e-6`), on both the eager per-iteration path
(the default) and the GPU-resident graph loop, and with traced as well as eager
execution. Also covers the **zero system**: a zero right-hand side from a zero
guess must leave X exactly 0 on both paths. That system has a residual of exactly 0, and an unguarded
step length `r.z / p.Ap` would be 0/0 and write NaN, which is what a
pure-diffusion run meets on its first step. With `toll = 0` too, that solve converges
in at most 5 iterations on both paths (the eager loop ran to `maxiter` and reported a failure).

### `test_gmres.py` &mdash; `gpuSolve.linearsolvers.GMRES`
Non-symmetric (convection-diffusion) and indefinite (saddle point) systems in
float32 and float64, with and without preconditioner, restarted and not, right
and flexible. The references do not come from the solver: the SciPy direct
solution, and the minimum of the residual over the Krylov space computed densely
at every iteration, which is the property that defines GMRES. Also covers the
exact breakdown, trivial systems, a singular system without a solution, failure
reporting, and one solver reused for systems of different size and precision, as
a Newton loop does.

### `test_precond.py` &mdash; `AMGPrecond` and `LUPrecond`
Multigrid: iterations that do not grow with the mesh, a symmetric positive
definite V-cycle (required by CG), elasticity with and without the rigid body
rotations, the properties of the aggregates and of the piecewise prolongator,
a pure Neumann problem, and an update with new matrix values, checked level by
level against dense Galerkin products and against a hierarchy built from
scratch. The Jacobi smoother on convection-diffusion matrices up to a mesh
Peclet number of 5, where the Chebyshev one stalls GMRES, and the `'auto'`
smoother, which takes the better of the two whatever the units of the matrix. LU: one GMRES
iteration on non-symmetric and saddle-point matrices, and the factors of a
nearby matrix reused. After a failed build (a zero on the diagonal) an update fails with the
same error (it inverted the fine matrix, dense).

### `test_nonlinear_assembly.py` &mdash; the nonlinear finite element core
Quadrature rules on every monomial, shape functions, numbering of `FunctionSpace`,
Jacobian against finite differences of the residual (two fields, boundary forms,
imposed values), and orders of convergence to a manufactured solution in 1D, 2D and
3D, order 1 and 2; `matrix()` keeps the indices of the pattern on the device and gives
the same matrix; a pattern whose set-up failed is built again (the next assembly failed); a fixed
unknown in no element is named (an AttributeError before).
Meshes and problems shared with the next files are in
`nonlinear_helpers.py`.

### `test_nonlinear_solvers.py` &mdash; `Newton` and `Broyden`
Order of convergence, `Broyden` against its textbook formula with a dense matrix,
line searches, reported failures, inexact solves and reuse of the preconditioner.
A solve from a guess that needs no iteration, first after a build of the preconditioner,
does not make the solves from zero that follow rebuild it, nor does a solve of a zero
right-hand side. A refresh for a growth of the iterations builds a new hierarchy (an update
kept the aggregates of the first matrix: 95 iterations against 13); with `precond_growth` 0
a solve that fails with the updated one is repeated with a new one. The linear tolerance
stays above 100 eps of the dtype.
A GMRES solve that stagnates before `maxiter` (an LU of another matrix with the same pattern)
is a failure: the preconditioner is rebuilt and the solve repeated. The retry builds a new
multigrid hierarchy (two anisotropic matrices of one pattern), is not made without a
preconditioner, a CG solve exact at its last iteration has not failed, the graph loop of CG sees
a preconditioner set up again, and `BorderedNewton` counts the failed solves of each solve.
With `precond_growth` 0 the solves of one Jacobian share one set-up (each set it up again), a
failed solve with an LU just factorised for its matrix is not repeated with the same factors,
and a zero right-hand side of CG (5 iterations of its batched test) is not the reference. The
counts of CG, multiples of 5, are not a growth (4 and 6 iterations counted 5 and 10), its graph
loop stops at `maxiter`, and it skips the preconditioner solve of ||M^-1 b|| when X0 is zero or
`toll_rel` is 0, in both loops; a Jacobian with a part outside the pattern and `ConjGrad` gives a
ValueError that names GMRES (an AttributeError before). A zero right-hand side from a guess
returns zero (it ran to maxiter as a failure), and the graph loop of CG without a preconditioner
traces once. With `warm_columns`, a column that waits for a set-up of the preconditioner starts
from zero (no set-up came after: 293 GMRES iterations per solve against 109, 557 against 294
with AMG); a failed LU or AMG update leaves no factors or levels (they solved with the old ones,
or with levels of two matrices); Jacobi takes a residual of another precision and CG a problem
of another size (both raised). A field in balance at the start with a border that is not
converges, with and without `adaptive_toll` (a division by zero, and a target of 0 that was
never met, also with a field in balance to round-off); an AMG with no hierarchy says so (an
IndexError); a float32 Jacobi on a float64 system works in the graph loop of CG for the next
matrices (its cast was a tensor of the first trace); GMRES drops the extra matrix of the last
system with a new matrix (it was added to the next one); Jacobi refuses a zero on the diagonal,
also one missing from the pattern (an infinite inverse or a zero row, and GMRES stopped at
once), sums entries given twice, and a solve that raises is not converged. After a set-up
that failed, CG (also its graph loop, which solved with the old preconditioner) and a block
preconditioner (applied half updated, 0.225 away) refuse to run; a solve that raised leaves no
reference residual to the next one (a target of 1e-7 where it is 1.8e-9), nor a bordered line
search a trial border. The graph loop of CG sees a preconditioner built again in place (146
iterations where 5 are enough), a Jacobi build that fails leaves no inverse, an error in any
Newton iteration gives the border of the start back, and a Jacobian addition has one value
per entry (a column broadcast to a square). Entries that do not fit leave nothing behind: a
block preconditioner given entries of different lengths is not ready (it solved with the old
matrix), fixed unknowns out of range are refused (a negative one fixed the last unknown), and
CG and GMRES refuse a solve with no matrix. Fixed unknowns given as a mask or as floats are
refused (a mask became the unknowns 0 and 1), also in `MassSchur` and `PCDSchur`, and so is
a negative one. An update of the element data that fails on the device is repaired by the next
one (a residual 25% away), and a set of fixed unknowns that fails leaves the old one whole; a
float32 assembler takes float64 values, Newton a float32 start, and a float32 MassSchur a
float64 residual; a boundary form or an update of the element data that fails leaves no group
half done, and a problem without `dtype()` takes a float32 start in its own precision, and the derivative of the
global terms keeps the free entries (the same values, without two diagonal products).

`set_reference_residual` makes the next solve stop at `toll_rel` times the given norm, once.

### `test_hyperelasticity.py` &mdash; materials, `HyperelasticForm`, `PressureLoad`
Stress and tangent against automatic differentiation of the energy, rigid rotation,
a block in closed form, manufactured solutions with one and two fields.

The material `HolzapfelOgden` has terms of C itself, not only of its part without change of
volume; both volume laws are checked, on the Jacobian and on a block under pressure. Its default switch is the step (the definition of the benchmark, whose tables use the smooth one with k = 100): the smooth one is not convex below I = 1, and a cantilever with it stops at a load of 0.39. At rest no fibre is stretched (f . C f - 1 is the rounding of the unit vector: the step took some fibres as stretched, others on the GPU, a stiffness 0.22 away).

`Guccione` and `NeoHooke` with values per element, and `RegionMaterial`: against the same
material with the number of each element, and a block of two halves solved both ways.

### `test_active_stress.py` &mdash; `ActiveStress`, `LandTension`, `PrescribedTension`
The tension model at rest, at full activation and against an ODE solver; the active stress
and its tangent; contraction under a prescribed tension; with inertia and the
generalized-alpha method, second order in time thanks to the tension between the two ends
of the step (first order with the tension of the end).

### `test_tanh_tension.py` &mdash; `TanhTension`
The tension against its formula (with and without length dependence, values per element),
its derivative against differences, a repeated twitch, the state, and a free cube that
shortens to the balance mu (l - 1/l^2) + T(l,t) = 0 at each time. Several times per
element: the mean of their tensions (above the tension at the mean time in the upstroke),
equal times give one time; length dependence and wrong shapes are refused.

### `test_cavity_volume.py` &mdash; `CavityVolume`, `add_cavity`
Volume of the ventricle and of its wall to round-off, convergence to the ellipsoid; dV/du
and the derivative of the force on the caps against differences (2D, 3D, orders 1 and 2);
a cube with three openings keeps its exact volume under affine maps, and the force of a
pressure has no resultant and no moment; closed surface and rigid motion; inflation of a
ventricle with the force on the cap. The loads kept for the last displacement give the
values of a new cavity, also when the caller changes its array in place.
Lids given as rims in order (two openings in one hole, either way round, order 1 and 2): two caps, the volume of the whole box with the hole flat, the derivative against differences; lids that do not close the lining, or are short, or out of order, are refused. In `test_mechanics_front_end.py`, `surfVols[].lid_vtx_file` gives the same volume as the openings found by the solver.

### `test_circadapt.py` &mdash; `CircAdapt`
TriSeg starts balanced at the junction with the strains and pressures of the reference's tool at t = 0, conserves the blood, and refuses a ventricle of the solid. The optional pericardium adds p_ref (V/V_ref)^k to the chambers of zero dimension only (1e-12), keeps the blood, and fills the chambers less.
The closed circulation alone conserves the blood (1e-12) and starts as the reference's
tool does (mitral valve closed, aortic valve open at 240-260 ms, blood back into the
pulmonary veins when the atrium contracts); the integration converges with the substep; a cavity given from outside with the
pressure of the chamber alone follows its volume (5e-6 of the stroke) and loses dt Q in a
step; the derivative of the flows against central differences; `state`/`set_state`; errors
(a leak area larger than its valve included); one valve length for all valves by default,
and a length per valve, given as a parameter, changes the flows; a cycle length scales the
activation of the ventricles, and the peak pressure of the left ventricle at 0.6 s is the one
of the reference's tool (113.5 against 114.1 mmHg); the resistance factors lower the flows
of the beds as in that tool (42.075 and 28.375 mL/s at the start with 2 and 1.5); the venous
orifices leak through their whole area, whatever it is.

### `test_circulation.py` &mdash; `Windkessel`, `CavityBorder`, `BorderedNewton`, `set_circulation`
The Windkessel against an ODE solver (second order), its flow derivative against
differences and its valves; the filling of a ventricle from the atrium towards the static
inflation, the volume gained equal to the integral of the inflow; an isovolumic
contraction with both time schemes, the volume constant to 1e-9, and with the mid-point rule
without oscillation of the pressure (1.198 -0.275 1.832 0.336 ... before, and a valve opened),
its reaction that of the equations of the step; the small ventricle as the
left ventricle of `CircAdapt`, its volume that of the chamber of the model to 1e-8; with the
mid-point rule the first step from load 0 gives the pressure 0.300 (0.599 before: the solid
felt the pressure at the load of w); a step that fails after a change of the valves keeps the
rates and the equations of the last step (a residual of 0.62 before); with one
flow of the circulation per Newton iteration (21 calls before, 12 now, the same volumes to
1e-13: two runs of the same code differ by one unit in the last place in some processes, from
the threaded CPU kernels of TensorFlow); an error after the circulation took the step keeps the
last one (a free residual of 1.34 before); the cavity keeps its geometry for the three shapes
of the displacement its callers give (34 computations, 18 now); a try of a load that fails
gives back the cavity pressures (the next try started from those of its last iterate), also
after a try from the linear prediction (0.880 where the step began at 0.705); a second
`finalize_for_run` leaves the circulation where the step left it (the rest volumes were put in
its chambers, 187 mm3 off) and a failed step after it keeps the pressures of w (a free residual
of 0.65). A set-up of a circulation that fails (cavities and circulation of different sizes,
Broyden) leaves the solver not ready (the next advance ran without the circulation); with a
constant load a failed try from the prediction is tried again from the last solution (the
step failed). With a circulation, `solve()` measures the energy in its line search (the residual
failed a bending cantilever). Loaded by
`solve` first, the chamber takes the volume of the cavity at the first step and the blood
of the model gains the inflation.
With AMG and `adaptive_toll`, the isovolumic contraction gives the same pressures (1e-6)
in fewer linear iterations (323 against 1324); with `warm_columns` too, the same pressures
in fewer iterations again (226), and no more rebuilds of the preconditioner.

With the linear predictor (start of each step extrapolated from the last two, displacement and
pressure) the small ventricle gives the same pressures in fewer Newton iterations (25 against 36).

### `test_four_chamber_box.py` &mdash; `FourChamberBox`, several cavities in one solid
The four cavities are closed (no opening) and have the exact volumes of their boxes; the
regions and the fibres. The four cavities joined together to a circulation whose valves stay
closed, with only the left ventricle contracting: every volume constant to 1e-9, a pressure
in the other three cavities through the septum and the plates, and the solid under those
four pressures and the tension, solved without circulation, keeps the volumes at rest
(1e-8) and the same displacement (1e-6).

### `test_ellipsoid_ventricle.py` &mdash; `EllipsoidVentricle`, fibres at the quadrature points
Mesh, surfaces and volume of the ventricle, its directions against the derivatives of the
parametrisation; fibres per element and per quadrature point give the same residual.

### `test_fused_kernels.py` &mdash; `smallContraction`, the fused kernels of `NonlinearAssembler`
Every product of the mechanics kernels in the broadcast form against `tf.einsum` (and the
default form identical to it), `small_matmul` with each transposition, the context that
chooses the form; the residual and the Jacobian of two materials by region, a tension,
inertia, viscosity, a pressure and a support, with and without XLA (P1 and P2-P1, to
1e-12); `ElasticitySolver` passes the choice on.
With the element arrays kept on the device (several batches per group), the residual and the
Jacobian are those of the batches sent at each assembly, also after the tension changes, and
`update_element_data` sends again only the element data that changed. `evaluate` in a
traced graph gives the eager values, with one trace per batch shape. Each group has its
own traced function, traced at most twice, and never again at the next assemblies.

### `test_elastodynamics.py` &mdash; `TimeScheme`, `TissueSupport`, inertia and viscosity
Order and damping of both schemes (Bossak and generalized-alpha) on an oscillator; the
generalized-alpha method damps the slow vibrations less, and with rho_inf = 1 (mid-point
rule) keeps the angular momentum of a free spinning square to round-off; the Jacobian; a
shear wave of finite amplitude in an incompressible solid (exact, displacement and velocity
of second order; only the displacement with rho_inf = 1); a block on a viscoelastic tissue
against the ODE; free flight; a failed step changes nothing; the acceleration of the
mid-point rule is the one of the equation at the middle of the step, of second order; the
reactions after a step are those of the equations it solved (both schemes, with and without
the damping of the stiffness, with an active tension that rises: with that of the end of the
step the free residual was 0.17 to 0.25), also after a failed step, and with a tension that
changes during the step (`TanhTension`: after a first step of implicit Euler the af of the
next step was used, 1.6e-2, and a failed step dropped the tension of the last one, 6.0e-2); a
new mesh drops the displacement, the load and the rest of the springs of the old one
(finalize_for_run failed), and its cavities take the pressures given to `add_cavity`.
`solve` sees a tension changed since the last step (a tip 0.26 where it is 0.70) and, with no
Newton iteration, its reaction is the static one; the reaction of a step keeps its
`PrescribedTension` after a `set_tension` (4.47 away before); an error in a step gives back the
last one (the tension stayed 2 ms ahead of the solid), also an interruption (Ctrl-C); with
Bossak or without inertia a failed step after a `set_tension` keeps the reaction of the last
step (a free residual of 3.0 before); an error in a solve in steps of the load gives back the
loads. A second `finalize_for_run` keeps the reaction of the step (it lost the inertia, a free
residual of 1.3e-2), and after a new active stress, or none, the reaction stays that of the
step (reaction() failed, then it mixed the rates of the step with the new tension), and so
after a pressure, a support or a new material after a solve (0.24 at the clamp), after a solve
and a step that fails or is interrupted (1.0), also after a step and `set_U`, and a new mesh,
or the same mesh again, given a state before its set-up has no reactions of the old one (0.005);
a solve that fails or is interrupted keeps the velocity and the reactions of before (0.35 to 0); a state given with `set_U` has no linear prediction (5 Newton
iterations instead of 4); a step given back leaves no interpolation of the tension in the
assembler (a tip -0.026487 where it is -0.026312). A pressure given with `set_pressure` at
each step is the changing load L(t) p0 also with the generalized-alpha method (w took the
value of the end of the step: first order, 1.05e-3 where it is 1.00e-4); the reaction of a
step keeps its pressures and its activation times and that of the same state given with
`set_U` (5.0e-3, 0.68 and 0.20 away), and an interrupted `reaction()` gives back the tension.
A solve stopped after some load steps is the start of the next steps (a tip 8% away at
rho_inf = 1); the reaction of a solve keeps its pressures (1.0e-2); a pressure added between
steps starts from 0 at w (1.17e-2); an interrupted `reset_supports` keeps the stiffness. A new
mesh starts the clock of `TanhTension` again (9.9 kPa where a new run has 2.1). A first step
that fails leaves the tension model at rest (it stayed started with the calcium of the failed
step: a tip 36 times that of a new run, and a solve() had its tension), and the solvers take a `mesh_file_name` (the
`__init__` of `ElasticitySolver` failed). Two openings of a lining that touch at a vertex
have one cap each (one cap for both was a volume 2.2% away): exact volume at rest, the
volume of the closed box when their nodes stay flat, and the derivative against differences,
for order 1 and 2.
Second order of Bossak and of the generalized-alpha method with steps of dt and dt/2 in turn, and a step started twice is not moved twice.
Damping of Rayleigh: the mass damping in the Jacobian, the stiffness of the volume against
differences, a free flight slowed as the scalar ODE with the same scheme (a translation is
not damped by the stiffness term), and the relaxation with the time constant
stiffness_damping without inertia.
In the mixed form, a damped step against the linear prediction
(J + stiffness_damping/dt K_uu) U1 = J U*.

### `test_support_reset.py` &mdash; `ElementPressure`, `reset_supports`
One value in every element is `PressureLoad` (force and tangent); the tangent with a value
per element against differences; a block moved along the normal of its tissue is held as
before by the element pressure k d after the reset, there and further on; a uniform
dilation gives p_e = k s (1 + s)^2 (the pressure follows the deformed area); a second
reset in the same place changes nothing, one after a further dilation adds the new stretch; without resettable supports nothing changes.

### `test_navierstokes.py` &mdash; `NavierStokesForm`, `SlipWall`
Jacobian, conservation of the kinetic energy (skew form) and of the momentum
(conservative form) by the convection, Poiseuille flow,
orders of convergence in space and in time, and a Stokes flow along a slip wall, exact
in the space, found to round-off with both viscous terms. That flow is found with any
penalty; the penalty of the advice of `SlipWall`, 15 c mu/h, keeps the viscous block of a
channel positive (its smallest eigenvalue), 3 c mu/h does not. An error in the continuation of
`solve_steady` gives back the viscosity (the raised one stayed in the form), and the continuation
scales the slip penalty with mu; a steady solve that fails keeps the present state (the flow of a
larger viscosity stayed, 1.09 away). The first step after a steady flow sets its preconditioner up
anew (640 GMRES iterations with the steady one, 40), and an unknown preconditioner is refused.

### `test_pressure_boundary.py` &mdash; `PressureBoundary`, `DynamicPressure`, `impose_pressure`
With both flow solvers: the tangents against finite differences, the start of a
frictionless channel from rest against U = c tanh(c t / 2L) (second order in time), and
Poiseuille flow between two static pressures.

### `test_pressure_correction.py` &mdash; `PressureCorrectionSolver`, `MomentumForm`, `SlipMomentum`, `BlockForm`
The linear momentum equation is the one of `NavierStokesForm` with the convecting
velocity frozen; second order in time on an exact moving vortex; the difference from the
monolithic solver vanishes with the step; exact steady channel flow with an open end;
Euler flow with both kinds of slip wall; a failed linear solve leaves the state unchanged;
a fluid at rest stays at rest and its steps succeed (the mass solve of zero failed); after a
failed step `reaction()` is that of the last one, in both solvers (it moved by 2%: the given
pressures stayed at t + dt, and the monolithic solver kept the old states of the failed step),
also after an error raised in a step or an interruption (KeyboardInterrupt); the pressure
correction refuses rho = 0 (each step failed with no reason). A second `finalize_for_run` keeps
the flow, the equations of the last step (`reaction()` moved by 3.9%) and the history of the
pressure correction (the next step was 3e-2 away); a new mesh starts at rest, also one with as
many unknowns, and a set-up that fails after it does not keep the old history (the next step
failed). A set-up that fails and is tried again keeps the equations of the last step (4.2% away
before); a new mesh of as many unknowns with `set_U` takes neither the equations nor the history
of the old one (a step 60% away); a new initial condition has the equations of a start at rest at
its time. A state given with `set_U` starts with no history (BDF2 took the old velocity: a step
118% away, 10 times the flow in the pressure correction); a selection that takes no facet is
refused (every later set-up failed), as is a velocity condition that selects no node, also
before the first set-up and after a new mesh; sweeps 0 or 2.5 and time_order 3 are refused
(they failed in a step); a pressure of the wrong size leaves the state as it was, and a state of
the wrong size is refused (it became zeros). In the pressure correction a
running flow given a static pressure of 0 where the outlet was open stays on it (1.8e-2 away),
also right after a restart with a pressure (1.7e-2); two given pressures on the same facets are
refused (a third flow, 1.3e-2 away), and so are a given pressure on a slip wall (5.7e-2) and
two of different values that meet at an open point (0.5 of the speed at a corner; at the
set-up, where the later one is dropped so that the next set-up runs, or when given in a run;
two that meet at a wall point only are accepted), also when given before the mesh; with mu = 0
and graddiv > 0 the given pressures have the part of the rotational term (1.7e-2 before); the
points of a given pressure are those of its open facets (a selection with wall facets took the
corner of another pressure: refused, or 0.60 of the speed); a set-up that fails keeps the
equations of the last step (reaction() 1.8% away), also without a pressure that it dropped
(2.8%) and, for a state given with `set_U`, at the present time (11.5%), also when an initial
condition dropped it, and a state given to a solver that is not ready starts at rest at once
(4e-4 away); a set-up that drops a total pressure drops its coupling too (4.6% of the speed);
the error of a failed initial condition is not hidden by the given state that comes back; a
derived class with no `__init__` reads `mesh_file_name`; `device_arrays` (off by default)
keeps the element arrays on the device with the same results; a cavity whose set-up failed
refuses a volume and the other results (it had the caps of the old mesh); a closed lining in 2D
is set up; an error in the set-up of the circulation, or in any second set-up, leaves the
solver not ready (a tip 21% away); a component above the dimension is refused by `impose`;
a selection that takes nothing is refused, or dropped at the set-up or by set_mesh (every set-up
failed); a material outside its region that overflows gives no NaN; a function of time gives
one value per component; a condition of a function of x only, of no node or not finite is
refused or dropped;
a mesh moved by set_Pts drops the selections that take nothing; a function turned the
wrong way with as many nodes as components is refused;
one value per component on as many nodes as components goes to the components; the fluid
solvers drop the old nodes after set_Pts;
Newton gives back the tolerances of the linear solver; a function of a table of its own nodes is
accepted; one value per node from such a table is refused; the same border given
again keeps its warm columns; amg_dtype 'float32' gives the solution of float64; one build of AMG counts one set-up; a NaN\nright-hand side is not taken as zero; with the linear predictor the Newton target
of a step under a ramp of the load is that of the step without it (12% away); a pressure refused at the set-up
(on the facets of another, or of a slip wall) is dropped, and so is a selection that takes no
facet of a new mesh (they made every set-up fail); a derived class with its own `__init__`
reads `mesh_file_name` once built (`LoadsMeshAfterInit`), with a state given before its set-up
kept; a component above the dimension is dropped with an error, and conditions given as nodes
of the old mesh by set_mesh; the opt-in `pcd_pinned` saves GMRES iterations of an enclosed flow
with the same flow; a condition of a wrong shape or on nodes out of range is dropped at the
set-up with an error, a mask of nodes or repeated components refused; with nothing to solve, a
sweep has 0 velocity iterations; reaction() has the
force of a slip wall (a fluid at rest on a slip floor: 0 where its weight is 1); mu = 0 and
graddiv = 0 with an open boundary warn; wall facets in a selection change nothing (2.4e-2); an initial condition takes
the place of a state of the wrong size, and one that fails keeps the state given with `set_U`
(as `set_U` gives it to a ready solver) or, without one, the state of its set-up.
A channel driven by given pressures, static and total, with the symmetric stress reaches
the steady flow of the monolithic solver, and a restart from that flow stays on it. The
rotational term of the symmetric stress is 2 mu div u (a rising pressure drop, against the
monolithic solver). The standard form with an open end prints a warning.

### `test_nonlinear_physics.py` &mdash; `ElasticitySolver`, `NavierStokesSolver`, `BlockPrecond`
The same beam with every solver, imposed displacements, load stepping, GMRES
iterations that do not grow with the mesh, inflow and open boundaries, Euler vortex,
and a channel where convection dominates with the default preconditioner. The
`layout` of a condition table (per node or per component) is checked on as many nodes
as components and through a step.

### `test_matrices.py` &mdash; `gpuSolve.matrices.assemble_matrices_dict`
Assembles the mass and stiffness matrices of uniform 1D edge meshes and checks
them entry by entry against their closed tridiagonal forms, plus symmetry,
total mass, zero row sums and positive semi-definiteness. The element entries
are summed on the host, so three more tests pin what that path promises: two
identical assemblies agree **to the bit** (the device sum it replaced did
not), the RCM-renumbered matrix is the plain one with rows and columns
permuted, to the bit, and an element entry missing from the sparsity pattern
raises instead of being summed into a neighbouring entry.

### `test_matrix_cache.py` &mdash; `gpuSolve.matrices.MatrixCache`
The cache that lets several runs on the same mesh assemble the matrices once.
Two things have to hold at the same time. What comes back must be what was
assembled **to the bit**, and the matrices rebuilt from a file must have the
same indices and the same values as `assemble_matrices_dict` gives, which also
pins the host sort the cache needs: with the renumbering on, the pattern is
sorted in the original numbering and then permuted, so the stored order has to
reproduce what `tf.sparse.reorder` does on the device. And a file that does not
describe the problem at hand must **never** be used, so each field of the key
is perturbed on its own, along with the format version, a mesh file edited in
place at the same size, and a file that is not an archive at all; every one of
them must fall back to the assembly. A file the key accepted but whose arrays
do not fit the shape it states is the opposite case and must raise, because it
is a damaged cache rather than a stale one. Two `HeatSolver` runs, the first
writing the file and the second reading it, close the loop: they must take the
same step from the same initial condition, and the second must report neither a
connectivity nor an assembly.

### `test_mesh_setup.py` &mdash; connectivity, point region IDs, sparsity pattern
The set-up that precedes the assembly (`Triangulation.mesh_connectivity`,
`Triangulation.point_region_ids`, `compute_coo_pattern`) used to be Python loops
over every element or node and is now whole-array operations. The loops are
kept in the test as the reference, and on the coarse demo square (63001 nodes,
four regions) the new code must give the **same** result entry by entry and in
the same dtype. A three-node mesh pins the tie rule of the region IDs: a node
shared equally by two regions takes the smaller ID.

Also covers the **two region-ID rules** (`set_regionIDrule`) on a five-node star
whose centre meets one element of each region 1, 2, 3 and 4: `mostfrequent` (the
default, so the existing callers are unchanged) gives the centre 1, the smallest
of a four-way tie, while `carp_compatibility` gives it 4, the highest. With the
claimed set restricted to {1, 2, 3} the centre takes 3, the highest **claimed**
ID, and the node that only region 4 reaches falls to the `-1` sentinel; an empty
claimed set sends every node there, which is the assignment the reference makes
when a single region is defined. Both setters must release a stored assignment,
and an unknown rule name must be refused.

### `test_region_assignment_reference.py` &mdash; the assignment is the reference's
Giving a node its region is a purely combinatorial function of the element tags
and of the region ID lists: no floating point, no partitioning, no free
iteration order. So it is required to agree with the reference **exactly**, and
this module transcribes `region_mask(..., mask_elem=false)` from
`physics/ionics.cc` as its oracle: the tag-to-region map is built over the
regions **1..n only** ("region 0 is the implicit default"), a tag two regions
claim goes to the higher index, a node takes the **highest claimed tag** it
meets and then that tag's region, and a node no claimed tag reaches keeps region
0. Eleven scenarios are driven through both, on the nodal path and on the
element path that the conductivities take: one region, disjoint regions, a
region from 1 onwards that lists no ID, an unclaimed tag, a tag claimed twice, a
default region that lists IDs of its own, and a tag the mesh does not carry.
One of them exists to separate the tie rule from its plausible wrong twin: where
the highest tag belongs to a LOWER region index than a lower tag does, the
highest tag still wins, which is the rule the reference singles out as the one
that would otherwise make the assignment depend on the MPI partitioning.

The composition is what is compared, `point_region_ids()` mapped through
`tag_to_entry()`, not either half alone: gpuSolve carries an element tag plus
the no-region sentinel where the reference carries a resolved region index, and
it was the last step, tag to region, that one consumer performed and another did
not. Two further cases are pinned by name because they are the ones that bite: a
node meeting tags 1 and 3, where 3 is listed on `imp_region[0]` and 1 on
`imp_region[1]`, belongs to region **1** (an "every listed tag competes" rule
would say 0 and run the wrong cell model wherever an RV element meets a
border-zone element); and an `ID` slot the `num_IDs` counter promises but the
file never assigns, which holds `-1`, the same value as the no-region sentinel,
and must not let that region claim the whole default region. Two more pin the
places the resolution must live: `state_init_files()` must hand its consumer
node IDs with the sentinel already resolved, and a `num_IDs` smaller than the
assigned `ID[j]` list must not drop a tag. The default `mostfrequent` rule is
asserted untouched in the same module.

### `test_material_properties.py` &mdash; one value per element from `MaterialProperties`
`element_array` gives, for a uniform property, a property per region and one per element, the values of `ElementProperty` element by element; it reads regions of any shape flat; it refuses a missing property, a region missing from the map and a per-element property of the wrong length. `conductivity_tensors` (the batch tensor of the assembly) equals `conductivity_tensor` on every element to round-off, with fibres of 3 columns and with the sheets (6 columns, which failed before 27 December 2026). The batch stiffness follows the registered conductivity function: an orthotropic one was replaced by the transversely isotropic tensor (0.235 of the largest entry), and one different only in a region the check of three elements missed (0.78; float32 fibres hid it, they failed the check). The mass follows its function on every element too (one giving 7 where beta/beta_ref is 3 got 3, and one with no coefficient in its first region left the whole mass unweighted), and an empty element type assembles (the check asked for its element -1). The positions of the entries of the elements in the COO arrays, found by one search over all the rows, are those of a search in each row (the loop over the elements took 1.6 s of 1.7 s for 48k tetrahedra); removing a function or a property from an empty `MaterialProperties` does nothing (it raised). The batch takes a uniform or per-element conductivity, beta and beta_ref of float64 values and gives the matrices of the functions to the bit (they were called on every element: 0.53 s against 0.13 s on 48k tetrahedra, 3.2 s with beta_ref); those of float32 stay with the functions, which compute in float32. So do a float32 beta_ref
(the mass was 4e-9 away), a float32 property per region with a uniform one (2e-8), and a
per-element map given as a dictionary (it failed in the batch), a float32 value in a region
other than the first, and a float32 array per element.

### `test_beta_in_mass.py` &mdash; where beta enters the system
`beta`, the membrane surface area per unit tissue volume, belongs on the
membrane side of `beta (Cm dV/dt + I_ion) = div(sigma grad V)`. Dividing the
equation through by it, which is what this library did from the start, is exact
only while `beta` is uniform: `div((sigma/beta) grad V)` is not
`(1/beta) div(sigma grad V)`, the difference being a spurious term in
`grad(beta)`. So a varying `beta` stays where the equation puts it, as the
coefficient of the mass integral, and only a single reference value `beta_ref`
divides the conductivity, which is dividing by a constant and always allowed.

The tests pin both halves of that and the compatibility that matters: with a
**uniform** `beta`, registering `beta_ref` must leave both matrices equal **to
the bit**, since that is every existing run; with a varying `beta`, the mass
matrix is checked element by element against the closed form of a 1D cable,
with the interface node required to be the sum of its two half-elements each
weighted by its own `beta`, which is what a nodal `beta` could not produce; the
stiffness is checked to be divided by `beta_ref` **only**, since dividing by
the element's `beta` as well would count it twice; and the same problem is
assembled through both assembly paths, because the vectorised one builds the
mass matrix from the element measures and never called the material function,
so a coefficient it ignored would pass every test written against the
per-element path. **Every assembly check is parametrised over both paths**, and
the cable carries a fibre field for that reason: the vectorised path is taken
only when the mesh has one, which is every mesh of the reference's format, and
it divided the conductivity by the element's own `beta` while the per-element
function divided by the reference. The two halves of the fix then disagreed on
exactly the runs that matter, and a cable without fibres could not see it.

Four more: the vectorised mass must follow the **registered material
function**, so a problem that registers `beta` and `beta_ref` but asks for the
geometric mass gets the geometric mass (deciding from the property names gave
it a weighted one); a non-positive `beta` or `beta_ref` must stop the assembly
on both paths, rather than produce a mass matrix that is not positive definite
and quietly invalidate CG; `reference_beta()` is `imp_region[0]`'s
`cellSurfVolRatio * volFrac` when that region governs a tag and the smallest
`beta` of the map when it governs none, so a uniform `beta` is never rescaled;
and the run itself must register all three things (the `beta` map, `beta_ref`,
and the weighted mass function), recorded as `SimulationRunner.build()`
registers them, because the solver drops its element properties once the
matrices are assembled.

### `test_theta_scheme.py` &mdash; the theta method of the diffusion step
`(M + theta dt K) U^{n+1} = (M - (1 - theta) dt K) U*`. On a 21-node cable with
no forcing, the exact space-discrete solution `expm(-t M^-1 K) U0` (computed
densely) separates the time error from the space error: halving dt must cut the
error by the order of the scheme, 2 for Crank-Nicolson (`theta = 0.5`, the
default) and 1 for implicit Euler (`theta = 1`); Crank-Nicolson must be at least
ten times closer at dt = 0.1; and a theta outside (0, 1] is refused. With a
constant source on half the cable (a uniform one would be in the null space of
K), the exact solution comes from the exponential of the augmented matrix: the
unsplit form (`split_source = False`) keeps order 2, the split form (the
default, the reference's operator splitting) drops to order 1, and for
implicit Euler the two are the same scheme to the bit.
`test_mms_1d.py` keeps its physical-band check but allows the short start-up
overshoot Crank-Nicolson shows at the edge of its initial +20 mV block.

### `test_lat_detector.py` &mdash; `gpuSolve.physics.LatDetector`
Local activation time monitoring, the equivalent of the reference simulator's
LAT detection (user guide 22.2/22.8). Synthetic single- and few-node signals
with closed-form activation instants pin the sub-step interpolation to a number:
threshold crossing (method 1) on both slopes, maximum derivative (method 2) with
its two-step history warm-up, the start-time filter, the first-only (`all = 0`)
nodal vector, and the CARP-format `.dat` output. The downstroke case checks that
the crossing time stays inside the step, dropping the reference's sign factor
that would place it before the step. The two execution knobs are off by
default and must detect, count and record exactly what the default path does:
the **deferred per-step count** (`set_use_deferred_count`) in both recording
modes, and the **compiled step** (`set_use_graph_check`) in all eight
combinations of method, recording mode and slope, since each takes a different
branch through the step. The compiled step is also asserted to be traced
**once** over a run: passing the time or the warm-up flag as a Python value
instead of a tensor would retrace on every step, which would be far slower than
the eager path and would otherwise pass unnoticed.

### `test_user_node_order.py` &mdash; the node order the accessors report in
Regression tests for `U()` and `MonodomainSolver.ionic_state()` during the
set-up. Both undid the RCM permutation whenever renumbering was switched on,
without asking whether `finalize_for_run()` had applied it yet, so between
`assemble_matrices()` and `finalize_for_run()` they returned a scrambled array
&mdash; `U()` disagreeing with the initial condition just set and with
`checkpoint()['Vm']`, which was right &mdash; and before `assemble_matrices()`
they indexed a `None` permutation and raised. Pinned at all three moments on a
cable whose permutation is not the identity, with values that differ at every
node (a uniform array hides any permutation). All three checks fail without the
guard.

### `test_prepacing.py` &mdash; `gpuSolve.physics.Prepacer`
Single-cell prepacing, the equivalent of the reference simulator's `prepacing_*`
parameters (user guide 22.3&ndash;22.7). The save-time arithmetic is pinned on
numbers, because a sign error in it still produces a plausible looking state:
an early-activating node must take a *later* state of the paced cell than a late
one, shifting every activation time by one cycle length must leave the save
times unchanged, and a node that never activates must take the least prepaced
state of all. The distribution is then checked against a single cell integrated
independently inside the test with the same protocol, node by node.

Both strategies are covered: pacing one cell per mesh region (A, the default)
and one per node (B) must agree **to the bit** on a mesh whose cell parameters
are uniform, since they integrate the same ODEs; and the automatic choice
between them must follow how the cell parameters were registered &mdash; A
unless some parameter is a per-node (`'nodal'`) property, which is the only case
where a representative cell does not stand for its neighbours. Also: prepacing
that the train starts from the state the solver already holds rather than from
the model's rest state, which is what lets `imp_region[].im_sv_init` and
prepacing compose as they do in the reference (checked against a single cell
integrated from the same seeded state, and against a run seeded differently);
prepacing after `finalize_for_run()` is refused (it works in the user's node
order); the
`LatReader` layout and its refusal of a file written for another mesh, and the
five parameter-file keys with the notes that fire when prepacing is switched on
but cannot run.

### `test_im_sv_init.py` &mdash; `imp_region[].im_sv_init`
The parameter-file key that starts an ionic region from a single-cell state
file, and the class both front ends read such a file with
(`carp_compatibility.SvStateFile`). A two-region cable is built (not run: the
key acts while the run is built) with a file on the second region only, and the
checks are that the file's state variables and its potential reach every node of
that region and no node of the first, which stays at rest &mdash; a key that
conditioned the whole mesh, or nothing at all, would still produce a plausible
run. Also: a file written for another cell model stops the run, as it does in
the reference, whose reader refuses it ("IMPs do not match region"); a parameter
stored in the file is reported and **not** applied, because the parameters come
from the defaults and from `im_param`; and the mapper reads the key, with the
note that fires when the region governs no tag of the mesh.

Also covers **a file on `imp_region[0]`, the default region**, which is the case
every parameter file of the VT induction pipeline uses: the bulk of the mesh is
region 0 and carries the paced state, and a smaller region 1 carries the border
zone. Under the `carp_compatibility` rule those nodes hold the no-region
sentinel rather than the tag of their elements, because the reference builds its
nodal mask over the regions 1..n only, so matching the file on the declared IDs
alone finds no node and the file is dropped with nothing worse than a note. The
test pins the assignment (`-1` on the unclaimed half of the cable) and the state
that must follow it. This is a regression test: 1.13.0 shipped without it and
started 92 per cent of a 4 M-node mesh from the model's own defaults.

### `test_ionic.py` &mdash; `gpuSolve.ionic` cell models
One parametrised contract test over every model (finite, shape-preserving,
deterministic `differentiate()`; a quasi-stable resting state), plus, for the
dimensionless family (`MitchellSchaeffer2v`, `ModifiedMS2v`, `Fenton4v`):

* **[0, 1] rescaling** &mdash; `vmin` maps to 0, `vmax` to 1, and rest is an
  exact fixed point of the potential.
* **retuned range** &mdash; a `vmin`/`vmax` set *after* construction drives the
  rescaling, because the span is derived at every use instead of being cached.
  Guards the defect where a cached span mapped +40 mV to 1.25.
* **per-node range** &mdash; `vmin`/`vmax` may be `(npt, 1)` columns, as pushed
  by `assign_nodal_properties()`, and the span broadcasts.

Every model also declares its tunable parameters (`tunable_parameter_names()`,
what `singlecell --imp-info` lists): each name must be a parameter
`get_parameter()` knows, listed once, and not a state variable.

### `test_tomek.py` &mdash; the ToR-ORd cell model (`gpuSolve.ionic.tomek.Tomek`)
What is specific to this model beyond the generic contract of `test_ionic.py`.
Tests whose subject does not depend on the integration scheme use forward Euler:
the default tables (with the IKr step matrix on 200001 grid points) take about
2 s to build per model, the forward-Euler ones a fraction of a second. The
default schemes are tested where they are the subject, and through Tomek's
default in `test_ionic.py`, `test_savestate.py` and the parameter-file tests.

* **parameters** &mdash; `celltype` accepts 0 (ENDO), 1 (EPI) and 2 (MCELL) only,
  because a cell-type name is read as ENDO by the reference single-cell tool;
  a constant folded into the lookup tables (e.g. `KNa3`) cannot be set; the
  extracellular `Ko`, `Nao`, `Cao` take one value for the tissue (10 mM `Ko`
  depolarises a resting node; `Nao` set after initialisation rebuilds the table).
* **per-node composition** &mdash; an effective conductance is
  `Coef x cell-type factor x base` (`CoefCaL` acts on `PCa`); an ENDO/EPI/MCELL
  column follows, node by node, the uniform model of each type; one forward
  Euler step of `iF` on an EPI node uses the time constant scaled by
  `delta_epi(V)`, checked against the model equations.
* **physics hooks** &mdash; `GNa = 0` on a node removes its upstroke (both
  integration schemes), as a scar region needs.
* **units and singularities** &mdash; `Cai` is held in mM; the GHK terms, 0/0
  at 0 mV, return their exact limit (L'Hopital) at 0 and within the 1e-6 mV band
  around it, continuous with the formula 1e-3 mV away.
* **the IKr Markov chain** &mdash; in the default mode one step moves the five
  states by `exp(dt Q(V))`, checked against an eigen-decomposition at -80, +20
  and +150 mV; at +860 mV (eigenvalues near -1e17 /ms) the states stay
  nonnegative, keep their total and `O` settles monotonically near 1e-3, where
  forward Euler jumps between the clamps. All four cases fail with the
  forward-Euler chain.
* **forward Euler at high potentials** &mdash; above +300 mV `tm` is below
  1e-16 ms; a gate at its steady state (`m = mL = 1`) must stay there, as it does
  in the reference. Written as `A + B x`, the update cancelled to 0 at +330 mV.
* **front end** &mdash; `imp_region[].im = Tomek` selects the class, and
  `im_param = "celltype=1,GNa=0"` maps per region.
* **the cell type by name** &mdash; the constructor argument `cell_type` sets
  the uniform type (ENDO by default, as the reference model file declares), and
  `cell_type_default` returns the base value of every conductance, because this
  model applies the cell-type factors to the base values itself.

### `test_ionic_plugins.py` &mdash; ionic plugins (`gpuSolve.ionic.plugins`, `IonicModelWithPlugins`)
* **the plugin against the reference step** &mdash; the electroporation current
  and one forward-Euler step of the pore density `n` match a line-by-line NumPy
  transcription of the reference's generated C to 1e-12; `n` starts at its
  steady state for the initial potential.
* **singular points** &mdash; the pore conductance is 0/0 at V = 0 and at
  V = +-935 mV. At and around those points (inside the 1e-6 mV band) it must be
  finite, equal to the analytic limit at 0, and continuous with the formula
  1e-3 mV away. The points +-w0/(nn e/kT) move with the tunable `w0` and `nn`,
  so they are also checked with per-node non-default values, each node exactly
  on its own point (`nn = 0` has none). Removing the band makes these tests fail.
* **precision** &mdash; the plugin works in float64 with a float32 potential.
* **the wrapper** &mdash; `dU` is the model's `dU` minus the plugin current;
  names route to the model (bare) or the plugin (`<class>.<name>`); a plugin
  class is attached once; the per-node `.active` switch removes the current
  node by node while the state is still advanced; `dt` set on the wrapper
  reaches the model and the plugins on initialisation.
* **front end** &mdash; `imp_region[].plugins` (unknown and repeated names are
  refused, a plugin needs a cell model), `plug_param` per region with modifiers,
  the regional switch, malformed `plug_param` lists; a two-region cable run
  attaches the plugin to its region only.
* **checkpoints** &mdash; the checkpoint name is `ModifiedMS2v+<plugin>` and
  restores only into a run with the same plugins; the plugin state survives
  renumbering on a scrambled cable (this fails if the solver looks the state up
  with `getattr` instead of `state_variable()`).

### `test_defib_ashihara_trayanova.py` &mdash; the outward current Ia (`gpuSolve.ionic.plugins.DefibAshiharaTrayanova`)
* **two lower branches** &mdash; the default follows Cheng et al. (1999), Eq. 1,
  to 1e-12 and is continuous (with a continuous slope for `slopeFac = 1`) at
  `VtakeOff` = 100, 160 and 210 mV; the reference form (`set_use_reference_form(True)`)
  matches a NumPy transcription of the reference's generated C to 1e-12, jumps
  221-fold at `VtakeOff`, and equals the default for `VtakeOff = 100` mV.
* **range and precision** &mdash; finite up to 1e5 mV; float64 with a float32
  potential; per-node parameters.
* **interface** &mdash; no state variable (the reference's `Ki` is inert), only
  `VtakeOff` and `slopeFac` accepted; `dU` of the wrapper is the model's minus `Ia`.
* **front end** &mdash; `Defib_AshiharaTrayanova` next to the electroporation
  plugin, `plug_param` per region; a cable run, and a checkpoint named
  `ModifiedMS2v+DefibAshiharaTrayanova` holding only the model's state, which
  restores.

### `test_optionreader.py` &mdash; the `.par` lexer and the command line
Pure text handling, no mesh and no TensorFlow, so it runs in hundredths of a
second: comments inside and outside quotes, backslash continuations, quoted and
bare values, splitting on the first `=`, the indexed and aggregate tag-list
forms, the `-key` / `--key` / `--key=value` spellings, and `+Save` round-tripping
to an identical store. The central case is **resolution order**: a flag before
`+F` loses to the file and one after it wins, which is the format's rule and the
opposite of what "the command line overrides the file" would give.

### `test_parametermapper.py` &mdash; openCARP keys to gpuSolve settings
The three things that fail silently if they are wrong: the **defaults** (a key
that is absent means what that format says it means, except cell parameters,
which keep the gpuSolve class default); the **unit conversion**
`sigma = 1e5 g g_mult / (beta volFrac)` from S/m and micrometres to um^2/ms; and
the **conductivity rule**, since `bidm_eqv_mono` defaults to 1 and makes the
monodomain conductivity the half harmonic mean of the two domains rather than
`g_il`. The diffusion scheme: `parab_solve = 1` with `theta` (0.5 by default,
1.0 accepted with a note), and implicit Euler with a note for the schemes that
are not implemented (0 and 2). **Which region governs which tag** follows the
reference's `region_mask`: entry 0 is the implicit default and the IDs it lists
do not restrict it, an entry from 1 onwards claims exactly what it lists (so an
empty list claims nothing), a tag claimed twice goes to the higher index, and
every other tag takes entry 0's parameters rather than the library defaults.
The counter is resolved as the reference's parser resolves it, to the larger of
`num_IDs` and the highest `ID[j]` the file assigns, so a counter that is too
small does not silently drop a tag. Three notes are checked: a tag the mesh does
not carry, a tag claimed twice, and the tags that take the default region (the
last one silent when there is only one region, as the reference is). The first
is deliberately **louder** than the reference, which skips its tag checks
entirely when only one region is defined; it reports a typo that is inert in
both codes. Also covers cell-model selection by
`a_crit`, the cell-parameter modifiers (`tau_in*0.3`, `tau_in-10%` and the
other forms, resolved against the cell model default, and the malformed ones
that must raise), the `cg_norm_parab` stopping tests, stimulus defaults derived from
`tend`, and the errors: unknown key, counter that would drop an entry,
non-transmembrane electrode. The **legacy `stimulus[]` keys** must give the same
stimulus as the equivalent `stim[]` keys (box `p0 = x0 - (ctr_def ? xd/2 : 0)`,
`p1 = p0 + xd`), and mixing the two families is refused. The **`flags=` item of
`im_param`** selects the tenTusscherPanfilov or Tomek cell type of each region
(regions may differ; a combination, an unknown type, or a flag on a model
without cell types is refused), and `GKr` / `GKs` modifiers scale the default of
that cell type, also when a per-node value is pushed before the model is
initialised. Tomek is the counter-case that keeps the two model families apart:
its default is ENDO rather than EPI, and its modifiers scale base conductances
that do not depend on the cell type at all. `meshformat` is accepted and
reported as not acted upon.

A **cell-model alias** (`Tomek19`, a fork of the other simulator's `.model`
file that exposes the base conductances and drug-block factors this Tomek
already carries) selects the model it names, keeps that model's cell types
(ENDO by default, `flags=` still validated), resolves an `im_param` written for
the fork without translation, and is reported in the run banner. An unknown
model names the accepted aliases as well as the models.

The **`num_LATs` / `lats[]` family** turns into one `LatDetector` config per
entry: the defaults are the reference's (method 1, threshold -10 mV, upstroke,
every activation), `LAT_ID[0]` names an entry that carries no `ID` of its own,
and a member outside the values the format defines is refused. Two kinds of
entry are dropped with a note instead of being run, as the reference drops
them: `measurand = 1` (Phie needs the extracellular solve this front end does
not do) and `method <= 0` (the format's own switch for an inert entry).

### `test_stimulus_waveform.py` &mdash; the shape of a stimulus pulse
The pulse **waveform**, checked sample by sample against a trace the reference
simulator wrote itself (`-stim[].pulse.dumpTrace 1`): the monophasic truncated
exponential rises with `tau_edge`, creeps down with `tau_plateau` over its
plateau, and falls back over the last `5 tau_edge` of its duration, so it
delivers about 2.6% less charge than a square pulse of the same strength and
duration. Also: the shape is continuous where its two branches meet, every
pulse of a train carries it, `stimApp` and the call operator both scale by it,
and the **square pulse stays the class default**, so a script written before
the shape existed keeps its numerics. The `.par` front end is the caller that
selects the truncated exponential, because that is the reference's default in
both of its stimulus families; `stim[].pulse.shape = 0` selects the square one,
a sine or a pulse read from a file is refused, and so is the biphasic pulse
(`d1 < 1`), which reverses the current through an extracellular electrode.

### `test_carp_compatibility_run.py` &mdash; the front end end to end
One short run of `main()` on a 5 mm cable written as `.pts` / `.elem` / `.lon`
with `Ln` line elements, driving the whole chain from the parameter file to the
IGB output. Checks the exit status, that `+Save` wrote the resolved set, that the
IGB header matches the frames actually recorded, that the potential stays finite
and inside the model's band, and that the activation front travels in one
direction. The quantitative conduction-velocity check lives with the example in
`Tests/FEM/mMS_carp_compatibility`, where the mesh resolves the front.

The same run asks for **three LAT detectors**, which covers the file layouts of
`num_LATs` / `lats[]` end to end: `all = 0` writes one first-activation time per
node as `init_acts_<ID>.dat` (`-1` where a node never activated), `all = 1`
writes the node/time table `<ID>.dat`, and the `measurand = 1` entry writes
nothing. The times are checked against the recorded frames: a detector sees
every step, so its time for a node must fall inside the frame interval in which
that node crossed the threshold. The front end builds its detectors with the
compiled step switched on, so this test covers that path as well.

Also covers the **nodal region assignment** of a parameter-file run, which asks
for the `carp_compatibility` rule: on a cable whose halves carry tags 1 and 2,
with `imp_region[1].ID = 1` and nothing claiming tag 2, every node that an
element of tag 1 reaches must be governed by region 1 (the junction node
included, which meets both tags) and the rest must fall to `imp_region[0]`. The
assertion is on the per-node value of `tau_in`, which is where the assignment is
felt, and it also covers the parameter lookup of the nodes that carry the
no-region sentinel.

Also covers the **vertex-file electrode**: a short run whose `elec.vtx_file`
names five nodes must depolarise exactly those and leave the far end at rest
(over 2 ms the diffusion length is ~700 um, so the far end cannot be reached),
and an index outside the mesh must be refused rather than wrapping round.

Also covers the **mesh export** (`gridout_i = 1`) from both mesh formats: with
`meshname = cable` or `meshname = cable.pkl` the exported files must be
`cable.pts` / `.elem` / `.lon`, never `cable.pkl.pts`.

Also pins the **time grid**: frame k of the output holds the solution at
t = k*spacedt (the last frame is the state at tend, and frame 1 of a longer run
equals the last frame of a run that stops at spacedt), and the step count
reaches tend although dt is not exact in binary (100 ms at 0.02 ms is 5000
steps, not the 4999 that floor division gave).

A **pure-diffusion run** (no cell model) must stay finite: it starts from
`U = 0` with nothing driving it, so its output must stay exactly 0 rather than
turning into NaN on the first step.

### `test_mechanics_front_end.py` &mdash; `SurfReader`, `MechanicsMapper`, `MechanicsRunner`
On a block written in the three-file format (um): a static run equal to the solver built
by hand in mm (to the float32 rounding of `u.igb`); an active run whose activation is the
monodomain crossing of -60 mV (it travels from the stimulus, and each element has the
times of its nodes) and whose solid is the one of `TanhTension` at those times; a node
between two regions of TanhStress takes the parameters of the highest-numbered one (with
`ldOn` 1, the element its own, at the mean time of its nodes); two laws in
two regions (`RegionMaterial`, one bulk modulus); a ventricle open at its base, capped,
inflated by its `p0_cav`, with the `cvs_*` keys in CircAdapt; the normal springs of a
`mechanic_nbc` rest at the loaded shape after the loading with `nspring_config` and
`nspring_update` 1 and a circulation (a ventricle in its pericardium), not otherwise, and
`nspring_config` 2 is refused; what is not provided is refused; the header of `u.igb` gives
the frames the file holds when `spacedt` is not a multiple of `mechDT`; `cvs_sarc_v_max`
reaches the atria doubled, and the keys of the circulation that gpuSolve does not follow
are noted when the file keeps the reference defaults; a surface with a face inside the mesh
is refused, a lining before the activation run (it was after it), and the faces of a mesh of
more than 2.1 million nodes are not confused (their number overflowed int64).

### `test_ttp_per_node.py` &mdash; per-node ten Tusscher-Panfilov parameters
* **per-node conductances** &mdash; `GNa`, `GKr`, `GKs` set as `(n, 1)` columns
  reach `differentiate()` as `(n,)` vectors (no `(n, n)` broadcast), and each
  node's current equals that of a uniform model holding its values. `GNa` is a
  float32 tensor (the build of a per-region `GNa*0.0` failed on a Python float);
  a table parameter (`Ko`) refuses non-uniform values.
* **mixed cell types** &mdash; a model with nodes typed EPI, MCELL, ENDO follows
  the three uniform single-type models node by node over 15 ms (GKs, Gto and
  the S-gate time constant switch per node); per-region `flags=` put `celltype`
  first in the parameter map and `GKs*1.5` scales each region's own default.
* **scar end to end** &mdash; `main()` on a 4 mm two-region cable (ENDO half with
  `GNa*1.00,GKr*1.50,GKs*1.50,flags=ENDO`, EPI half with `GNa*0.0`): the build
  succeeds, the healthy half fires, the far millimetre of the scar stays below
  -40 mV, and in the control run (`GNa*1.0`) the same nodes fire.
* **`assign_nodal_properties`** &mdash; the vectorised version gives the same
  columns, values and dtype as the node-by-node loop it replaced, for
  `region`, `nodal` (array and dict) and `uniform` properties.

### `test_savestate.py` &mdash; checkpoints: saving and resuming a run
gpuSolve's own checkpoint (`state_format = pkl`); the reference's binary state
file is `test_roe_state.py`. A run of the paced cable saves its state half way
(`tsav`, file `state.3.0.pkl`: the reference's name, with this extension) and
every 2 ms (`chkpt_intv`), then a second run resumes from the half-way state with
renumbering switched on. The restarted output must start with the saved
potential, be recorded on the same steps, and match the uninterrupted run within
`1e-2` mV. It cannot match to round-off: the CG warm-start history `U^{n-1}` is
not in the file, so the first step after the restart starts CG from a different
guess.

Also covers: every tf.Variable that `differentiate()` changes is declared by
`state_variable_names()`, for all six cell models; a cell model compiled before
`finalize_for_run()` renumbers its state advances the renumbered variables, and
matches a run compiled afterwards; a ten Tusscher-Panfilov state
on a scrambled mesh survives the renumbering for every variable; a pure-diffusion
run saves and resumes; the file round-trips and a damaged one is refused; a
checkpoint from another cell model or mesh, one saved after `tend`, or a missing
file stops the run; and the `savestate` defaults and ranges of the parameters
(a tsav left unset is labelled `100.0`, `roe1` is the default `state_format`, an
unknown one is refused).

### `test_phys_region.py` &mdash; physics regions (`phys_region[]`)
The keys are optional, as in the reference. Without them nothing is checked, so
an older parameter file runs as before (elements without a fibre direction are
still solved on as tissue). With them, the intracellular regions (`ptype 0`)
say which elements are myocardium: the union of their IDs, or, when none lists
an ID, the elements with a fibre direction (the reference's rule). A
myocardium-only mesh gives the same potential as without the keys, bit for bit;
a tag outside every intracellular region, or an element without a fibre
direction under the fibre rule, is bath and is refused (it needs a bidomain
run). An extracellular region (`ptype 1`) is noted and ignored; eikonal, EMI,
hemodynamics (`ptype 3`), an unknown type, and physics regions with none
intracellular are refused. Type 2 is the eikonal without mechanics and the solid
with it (`mechDT > 0`), as the two references number it.

### `test_roe_state.py` &mdash; the reference's binary state files in a run
The paced cable in two ionic regions (tag 2 on its second half), saving with the
defaults: the files are `.roe`, format 1, named as the reference names them
(`state.3.0.roe`, `state.late.roe` from `tsav_ext`, `checkpoint.<t %.1f>.roe`),
saved on step `lround(t / dt)` (tsav = 4.31 ms is saved at 4.3 ms); the region
table says `mMS` twice, 72 bytes per node, and the mask puts the shared node with
the higher tag. A restart from the file named without its extension matches the
uninterrupted run within `1e-2` mV. A parameter changed in the parameter file
does not take effect on a restart (the stored value is used, as the reference
does) and is reported with a `WARNING`. Refused, each with its message: another
cell model, another number of regions, another region of a node, another plugin
set, and a `.roe` named `.pkl`. A plugin on one region writes its true record
size and restarts; `roe3` (fingerprints) and `pkl` select their files and
restart; `MitchellSchaeffer` with `a_crit` (run by ModifiedMS2v) is written
under its own name. The exchange with the reference itself is the nightly
`test_roe_reference_exchange.py`.

### `test_mesh_roundtrip.py` &mdash; the external mesh format
Writes a small strip through `Triangulation.exportCarpFormat` and reads it back.
Pins the line-element specifier: the writer emits `Ln`, which is what the
`.elem` format defines and what other readers of it expect, while the reader
still accepts the `Cx` this package used to write, so meshes already on disk
keep loading.

### `test_vtxreader.py` &mdash; `.vtx` vertex specification files
A `.vtx` file names a set of nodes outright: a count, an optional
`intra` / `extra` keyword, then one 0-based index per line. Covers the two
tolerances that make such a file portable (the keyword is neither counted nor
required; reading stops at the declared count so trailing content is ignored)
and the three refusals: a file shorter than it declares, one carrying a second
per-node column, and one with no count.

### `test_singlecell_options.py` &mdash; the `singlecell` command line
`SingleCellOptionReader` against the rules of the reference single-cell tool
(`bench`), checked on the installed binary: `--name value` and `--name=value`,
unique prefixes (`--bc`), an exact name winning over a longer one (`--dt`, not
`--dt-out`), grouped short flags and glued values (`-vB -a2`), an optional
argument taken only when glued (`--fout=run1`), and bench's own messages for an
option given twice, two modes (`--numstim` with `--stim-times`), two stimulus
types, a missing or non-numeric value, and an ambiguous prefix (with its
candidates in bench's order). Every bench option is recognised, and each one
not implemented yet is reported as such, not as unknown. Pins the deliberate
difference (a stray word is an error; bench drops it) and that reading the
options does not start TensorFlow, which must see the device and thread
settings first.

### `test_svfile.py` &mdash; single-cell state files (`.sv`)
`mMS` (ModifiedMS2v) has the nine fields of the reference's user model
`mMS.model`, under its own section; `MitchellSchaeffer` with `a_crit` keeps the
section `MitchellSchaeffer`.

`SvFileReader` on a file written by `bench --save-ini-file`, and
`SvFileWriter` + `SvFileReader` round-tripping values that a 6-digit `%g`
would round (the writer keeps full precision). The reference reads a file by
position, so each layout of `carp_compatibility.svlayouts` must list the
entries of the reference's state structure in its order, with its
single-precision gates; the expected orders are copied from its generated
headers. Every state variable of every model and plugin appears in its layout
exactly once, and every parameter entry exists. Malformed files are refused.

**Model aliases** (`IONIC_MODEL_ALIASES`) are checked here too, because they
only work if the two names really are one model: every alias must target a
provided model, must not shadow one, and must share its state list. A file
written under the alias heads its section with the alias and is read back under
it, while the canonical name refuses it, which is the interchange the alias
exists for.

### `test_roe_io.py` &mdash; binary ionic state files (`.roe`)
`RoeWriter` against bytes built field by field with `struct` from the layout of
the reference's `dump_state` (header, global vectors with `Vm` first, region
table, int8 mask, per-node records in canonical order). Record sizes match the
reference's files (Courtemanche 96 bytes in C layout, 92 packed;
tenTusscherPanfilov 136; Tomek 336; MitchellSchaeffer 72; the electroporation
plugin 8) and padding is zero. Write, read, write again is byte-identical in
formats 1, 2 and 3, with 32- and 64-bit node counts, and decodes to the values
given (gates rounded to float32). The release-19.0 plugin table (the model's
size stored for a plugin) is recovered from the file size and written back
unchanged; two unknown plugin sizes need `set_plugin_sizes`. Also: the float32
time, the FNV-1a fingerprint, the refusal of a foreign or truncated file, and
the reference's file names (`state.7.3.roe`, `checkpoint.10.0.roe`,
`exit.save.12.500.roe`). The comparison with files the reference writes, and
its restart from files written here, is
`Tests/DEVTESTS/IO/roe_reference_validation.py`.

### `test_singlecell_run.py` &mdash; the `singlecell` executable end to end
Short runs of `main()` on `MitchellSchaeffer` with the reference's parameters
(`V_min=0, V_max=1, tau_out=5`), compared with numbers from `bench`: a regular
train (2 stimuli, BCL 400 ms), and irregular stimuli given as diastolic
intervals with a delayed output start and the duration derived from the last
stimulus; the output times must be identical and the potential within 1e-5
(the model is float32, bench float64). A state file saved at 150 ms matches
bench's file and restarts the run exactly. Also: the `-v` binaries and header,
the `-u` list (comma separated; an unknown name stops the run), the stdout
table and modifier banner, the parameter warning of a state file (printed at
the start and at the end, and only when a value differs), the refusal of a file
for another model, of bench options not implemented yet, of `--num` other than
1, of an unknown target, model or parameter, and of a negative duration, and
the `--list-imps` / `--imp-info` listings.

### `test_ptxas_pin.py` &mdash; which `ptxas` XLA uses
`gpuSolve/__init__.py` points `--xla_gpu_cuda_data_dir` at the `cuda_nvcc` wheel
of the environment. Every cell model compiles `differentiate()` with XLA, and XLA
shells out to `ptxas`; it probes candidate CUDA roots and takes the first it
accepts, so a CUDA toolkit installed system-wide can win over the wheel and stop
the run (12.0 to 12.6.2 are rejected outright for a clamping miscompile). The
directory named by the flag is the first candidate probed. The selection logic is
pinned on a fake wheel layout under `tmp_path`, so it needs no GPU: the wheel is
found, a half-installed one (`bin/ptxas` without `nvvm/libdevice`) is skipped,
other `XLA_FLAGS` of the caller survive, and the pin is inert both when the caller
already named a data dir and when no wheel is installed.

## Adding tests
Drop a `test_*.py` file here. Keep it **fast and CPU-only** (no GPU assumption,
small problem sizes) so it fits the per-push budget. Heavier or GPU-dependent
regressions belong in `../nightly/`.
