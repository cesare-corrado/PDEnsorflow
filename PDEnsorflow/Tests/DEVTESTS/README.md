# DEVTESTS

This folder contains tests for development and testing. They are useful to debug/improve performances.

## matrixAssembly
This test is used to profile the performances of matrix assembly

## GMRES
`gmres_convection_diffusion.py` measures the GMRES solver with the Jacobi
preconditioner on a non-symmetric system, in float32 and float64, with SciPy's
GMRES as the reference. It needs an **idle** GPU. On an RTX A2000 (restart 50,
relative tolerance 1e-4): 62,500 unknowns, 651 iterations, 1.36 s in float64
(SciPy on the CPU: 651 iterations, 2.26 s); 1,000,000 unknowns, 2238
iterations, 13.6 s in float64 and 7.3 s in float32.

## Nonlinear
`nonlinear_scaling.py` times every part of a nonlinear solve: an incompressible neo-Hooke block
(elasticity) and one time step of the flow in a 3D lid-driven cavity, P2-P1 tetrahedra, float64,
multigrid preconditioner. It needs an **idle** machine.

**Time and device memory of a nonlinear solve, RTX A2000 (12 GB) against a 24-core CPU**

| Problem | Unknowns | Jacobian | Newton iterations | GMRES iterations, largest | Solve, GPU | Solve, CPU | Peak memory, GPU |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Block  |  15,468 | 0.10 s | 4 | 20 |  2.2 s |  3.2 s | 0.3 GB |
| Block  | 112,724 | 0.67 s | 4 | 22 |  8.3 s | 14.0 s | 0.9 GB |
| Block  | 368,572 | 2.25 s | 4 | 23 | 25.9 s | not run | 2.8 GB |
| Block  | 859,812 | 5.83 s | 4 | 24 | 61.2 s | not run | 6.6 GB |
| Cavity |  15,468 | 0.07 s | 3 | 37 |  2.4 s |  3.7 s | 0.3 GB |
| Cavity | 112,724 | 0.52 s | 3 | 43 |  6.9 s | 14.7 s | 0.9 GB |
| Cavity | 368,572 | 1.75 s | 3 | 43 | 19.9 s | not run | 2.3 GB |
| Cavity | 859,812 | 4.76 s | 4 | 50 | 53.0 s | not run | 5.3 GB |

## ionic
Single-cell 100-beat pacing test for the ionic models (Fenton4v, ModifiedMS2v, CourtemancheRamirezNattel, TenTusscherPanfilov). Saves the last beat trace as numpy arrays. `tomek.py` paces the Tomek model (ENDO, EPI, MCELL) and can compare the last beat with the reference single-cell tool. `singlecell_vs_bench.py` compares the `singlecell` executable with the reference single-cell tool on every shared model, and swaps state files between the two.

## LAT
`lat_detector_scaling.py` measures what one step of `LatDetector` costs at
63k, 250k, 1M and 4M nodes, for both execution knobs
(`set_use_graph_check`, `set_use_deferred_count`) and both recording modes. It
needs an **idle** GPU: an earlier run on a card another process held at 99%
reversed the conclusion for `all = 0`. The numbers it produced on an RTX 5090
are in its docstring.

## betaJump
`beta_jump_cable.py` shows what the place of beta changes. On a 20 mm cable
whose second half has four times the membrane surface per unit volume, it runs
the same problem twice, once with beta dividing the conductivity (the
formulation before this change) and once with beta on the mass integral and the
conductivity divided by the single reference value, and prints the arrival time
of the front at both. Inside each half the two agree, because a constant beta
divides out exactly there; the whole difference is at the jump, where dividing
by a function of space is not an identity.

## IO
`roe_reference_validation.py` checks `RoeReader` and `RoeWriter` against the
reference simulator (`openCARP` and `mesher` on the PATH). It runs three
two-region cases on a 525-node slab (Courtemanche | tenTusscherPanfilov with
the electroporation plugin, Tomek, MitchellSchaeffer), and for every state file
the reference writes checks the name, Vm against `vm.igb`, that a copy is
byte-identical, and that the file rebuilt from decoded values is byte-identical
except for the creation time and the revision. The reference then restarts from
the rebuilt files and must reproduce the uninterrupted run bit for bit.
Usage: `python roe_reference_validation.py [work_dir]` (a temporary folder by
default).

The automated `BaseWriter` unit test (`test_basewriter.py`) is now part of the
continuous-integration suite at `Tests/CICD/unit/`, where it runs on every push
and pull request. See `Tests/CICD/README.md`.
