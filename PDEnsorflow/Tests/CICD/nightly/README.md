# Tests/CICD/nightly

Tier-2 continuous-integration tests: **heavier, reduced-config** solver
regressions with numeric sanity checks (e.g. conduction velocity vs the analytic
front speed, finite solution fields, potential inside the physical band). These
run on a **scheduled** basis on a **self-hosted GPU runner** (see
`.github/workflows/nightly.yml`), not on every push.

These tests are added incrementally, typically by taking the profiling scripts in
`Tests/DEVTESTS` and the examples in `Tests/FD` / `Tests/FEM`, shrinking the
problem size / number of steps, and adding assertions.

`pytest` does **not** collect this folder by default (`pytest.ini` points
`testpaths` at `unit/` only); the nightly workflow selects it explicitly. On the
GPU box the whole suite (Tier-1 unit + Tier-2 nightly) is run together, so the
device-gated `csr_axpby` native-path cases that skip on the CPU build actually
execute:

```bash
# on the self-hosted GPU runner (conda env with the CUDA activate.d shim)
conda run -n <gpu-env> python -m pytest PDEnsorflow/Tests/CICD/unit PDEnsorflow/Tests/CICD/nightly -v
```

## Contents

- `test_assembly_memory.py` &mdash; device memory of the assembly of a Jacobian
  on 196,608 second-order tetrahedra: the peak must follow the entries of the
  matrix, not those of the elements. Marked `nightly` + `gpu`.
- `test_land_tension_reference.py` &mdash; a twitch of the calcium-driven
  tension (`LandTension`) against the reference single-cell tool, at two
  lengths. It skips where the tool is not installed, and needs no GPU.
- `test_naca_profile.py` &mdash; flow around NACA profiles in an unbounded domain:
  drag and lift at Reynolds 1000 against published values, and the lift without
  viscosity against the panel method. Needs no GPU.
- `test_pressure_correction_benchmarks.py` &mdash; `PressureCorrectionSolver`:
  vortex shedding behind a cylinder with a large time step against the monolithic
  solver, the drag of a sphere at Reynolds 100 against published values, and a
  nozzle without viscosity, driven by the total pressure, against the theorem of
  Bernoulli. Needs no GPU.
- `test_nonlinear_benchmarks.py` &mdash; the nonlinear problems at a useful size:
  drag, lift and pressure difference of the flow around a cylinder at Reynolds 20
  against the published values (benchmark 2D-1 of Schafer and Turek), and the
  three problems of Land et al. (2015), bending of a beam, inflation and
  contraction of a ventricle, against the values of a participant, and the first
  quarter of a heartbeat (Arostica et al., 2025) against the mean of the groups. Marked
  `nightly` + `gpu`.
- `test_pv_loop.py` &mdash; a beat of a small ventricle joined to an atrium and to a
  three-element Windkessel (`Tests/FEM/Elasticity/pvloop.py`) with both time schemes:
  the phases of a heartbeat in their order, a constant volume while both valves stay
  closed, the ejection, and the volume change equal to the integral of the flows.
  Marked `nightly` + `gpu`.
- `test_circadapt_reference.py` &mdash; `CircAdapt` alone for 30 beats against the
  circulation tool of the reference simulator (same parameters, no septum, no
  pericardium, blood conserved): left ventricle and aorta within 2-3%, right ventricle
  and left atrium within 3%, right atrium 5%, atrial strokes 4%, backward flow at the
  pulmonary venous orifice 15%. With TriSeg (the septum as a third wall, opt-in) the
  peak pressures of the four chambers within 3% and the strokes of the ventricles within
  3% of the tool run with TriSeg (measured: 2.2% at most). Marked `nightly`; needs no GPU
  (about 100 s, and 20 minutes with TriSeg).
- `test_parfile_mechanics.py` &mdash; the mechanics of a parameter file run as the
  PDEnsorflow executable runs it (`Tests/FEM/Elasticity/parfile.py`): a block activated
  by the monodomain and contracted by the TanhStress tension. The free end moves back
  steadily (-1155 um of 4000 at 60 ms). Marked `nightly` + `gpu` (about 60 s).
- `test_closed_loop.py` &mdash; a beat of the ventricle of the 2025 benchmark as the left
  ventricle of `CircAdapt` (`Tests/FEM/Elasticity/closedloop.py`): the phases of a beat,
  the volume of the cavity equal to that of the chamber of the model, the blood conserved.
  Marked `nightly` + `gpu`.
- `test_four_chambers.py` &mdash; a beat of the four closed cavities of `FourChamberBox` as
  the four chambers of `CircAdapt` (`Tests/FEM/Elasticity/fourchamber.py`): the phases of
  the left ventricle, its volume constant while its valves are closed, the right ventricle
  ejects, the four volumes equal to those of the chambers of the model, the blood conserved,
  and the measured volumes and pressures. About 12 minutes. Marked `nightly` + `gpu`.
- `test_mms_2d_regression.py` &mdash; 2-D modified Mitchell-Schaeffer monodomain
  regression on the real `Tests/data/triangulated_square.pkl` sheet (63001 nodes,
  RCM renumbering). A planar front is launched at one edge; two tests share a
  single module-scoped run and check (a) the front is unidirectional (per-x-column
  activation times increase monotonically, potential stays in `[-80, 20]` mV) and
  (b) the measured conduction velocity matches the analytic Nagumo speed
  `CV = 0.5 (1 - 2 u_crit) sqrt(2 sigma / tau_in)` within 10% (~2.0% at the tuned
  parameters with the default Crank-Nicolson step, ~4.2% with implicit Euler).
  Marked `nightly` + `gpu`.
- `test_carp_compatibility_2d_regression.py` &mdash; the same physics on the same
  sheet, driven through a **`.par` parameter file** and
  `gpuSolve.carp_compatibility.main` instead of the Python API. The fixture
  writes the sheet as `.pts` / `.elem` / `.lon` with coordinates in
  **micrometres** (the unit that format specifies) into a temporary directory,
  and the parameter file expresses everything in that format's units: `g_il` in
  S/m, `cellSurfVolRatio` in um^-1, `dt` in microseconds. The two tests check the
  front is unidirectional and that the conduction velocity matches the same
  analytic Nagumo speed within 10%. The unidirectionality is checked from
  `0.1 Lx` on: that run is paced by a stimulus, and the format's pulse shape
  (a truncated exponential) lets the paced strip reach the threshold after the
  pulse has ended, so the two columns either side of the strip edge activate
  0.03 ms out of order. There the activation time is set by the pulse and by
  the current sink next to it, not by propagation.

  It earns its GPU minutes because it covers layers a small cable cannot reach:
  the **vectorised assembly path**, which builds the diffusion tensor from the
  region maps *without* calling the material function and therefore has to apply
  `beta` itself; RCM renumbering of a real mesh; and the IGB writer's chunked
  flush. Two defects of exactly that kind were found by running the real example
  rather than the unit suite. Marked `nightly` + `gpu`.
- `test_tomek_regression.py` &mdash; one paced beat of the Tomek (ToR-ORd) model
  for ENDO, EPI and MCELL (three nodes of one model), with the default schemes
  (Rush-Larsen gates, matrix-exponential IKr chain) and with forward Euler (the
  reference's scheme), at `dt = 0.01` ms. Peak Vm, APD90 and the `Cai` peak are checked
  against the reference single-cell tool (`bench --imp Tomek`, same protocol;
  the command is in the module docstring) within 1 mV, 1 ms and 2%. The stepping
  loop is compiled with XLA, which brings the beat from about 20 minutes to
  about 15 seconds. Marked `nightly` + `gpu`.
- `test_electroporation_regression.py` &mdash; the electroporation plugin
  (`ElectroporationDeBruinKrassowska98`) attached through
  `IonicModelWithPlugins`, against the reference single-cell tool (`bench`, the
  commands are in the module docstring) at `dt = 0.01` ms: Tomek at rest for
  50 ms (the plugin's leak makes the cell fire at about 48 ms), and a passive
  membrane under a 1000 uA/uF shock that drives V to +470.9 mV. V and the pore
  density are checked at fixed times within 0.05 mV and 1e-6. The shock uses a
  passive parent so that it tests the plugin alone: above +222 mV (at
  `dt = 0.01` ms) forward Euler on Tomek's IKr Markov chain is unstable in both
  codes, so that part of a Tomek trajectory is a shared numerical artifact.
  Marked `nightly` + `gpu`.
- `test_roe_reference_exchange.py` &mdash; binary state files (`.roe`) exchanged
  with the reference simulator. The same parameter file is run by the reference
  and by the front end on a 525-node, two-region slab, each saving at 10 ms; the
  two files have the same name, format, region table and mask, and each
  simulator restarted from the other's file continues the run that wrote it
  within 0.05 mV over 10..20 ms (measured 0.008 mV Tomek, 0.005 mV
  tenTusscherPanfilov with the electroporation plugin, against 0.22 mV between
  the two simulators). An `mMS` case runs where the reference has that user
  model. The module **skips without an error** where `openCARP` or `mesher` is
  not installed. Marked `nightly` (it needs the reference, not a GPU).
- `_gpu_check.py` &mdash; GPU sanity gate for the workflow (imports gpuSolve, then
  fails if no physical GPU is visible). Not a test; the leading underscore keeps
  pytest from collecting it. Run it as a script, never via `python -c`.
