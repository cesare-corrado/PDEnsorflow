# Tests/FEM/Elasticity

`beam.py`: bending of a beam of myocardium under a pressure that follows its surface, problem 1 of S. Land et al., *Proc. R. Soc. A* 471:20150641 (2015). Incompressible Guccione material, displacement of order 2 and pressure of order 1.

Usage: `python beam.py [cells per mm]`. It prints the deformed position of the point (10, 0.5, 1).

**Deflection of the tip of the beam against the size of the mesh**

| Cells per mm | Unknowns | z of the tip (mm) |
|-------------:|---------:|------------------:|
| 1 |   611 | 4.0696 |
| 2 | 3,264 | 4.1411 |
| 4 | 20,708 | 4.1595 |
| Reference | 253,813 | 4.1695 |

The reference is the finest mesh, graded towards the clamped end, of S. Pezzuto, one of the participants ([numbers](https://bitbucket.org/peppu/mechbench)). The equations were also checked with scikit-fem: with the same mesh and quadrature, the solution of this library is in equilibrium there to round-off (relative residual below 3e-10).

## Ventricle

`ventricle.py`: problems 2 and 3 of the same paper. A ventricle between two ellipsoids, held at its base, is inflated (problem 2), or inflated while it contracts, with fibres that turn by 180 degrees across the wall (problem 3). Usage: `python ventricle.py [problem] [cells on a side of the square at the apex] [rings] [layers]`.

**Position z (mm) of the deformed apex against the size of the mesh**

| Cells | Unknowns | Problem 2, epicardium | Problem 2, endocardium | Problem 3, epicardium | Problem 3, endocardium |
|-------|---------:|--------:|--------:|--------:|--------:|
| 4 6 2 | 7,338 | -28.144 | -26.498 | -15.936 | -12.301 |
| 6 10 4 | 31,928 | not run | not run | -15.633 | -12.334 |
| 8 12 4 | 51,600 | -28.261 | -26.594 | -15.564 | -12.304 |
| 12 18 6 | 166,390 | -28.274 | -26.605 | -15.514 | -12.353 |
| Reference | | -28.279 | -26.612 | -15.452 | -12.347 |

The reference is the finest axisymmetric solution of the same participant. In problem 3 the fibres are evaluated at the quadrature points. With one direction per element the epicardial apex is at -17.27 with 2 layers of cells and at -16.36 with 4.

The mesh with 51,600 unknowns takes about one minute on an RTX A2000.

## Twitch driven by the electrical wave

`twitch.py`: a slab of 10 x 4 x 2 mm, held at one end. The action potential travels along the fibres, the calcium of every cell (ten Tusscher-Panfilov, after 20 beats at 1 Hz) drives the tension of Land et al. (2017), and the slab shortens. Incompressible Guccione material, 19,764 unknowns. The deformation does not act on the cells.

Usage: `python twitch.py [duration (ms)] [mechanical step (ms)]`. With the default values (300 and 2) it takes about 7 minutes on an RTX A2000: 107 s to pace the cell (on the CPU, which is about 8 times faster there), 99 s for the electrical steps and 186 s for 150 equilibria.

**Largest shortening of the slab against the mechanical time step**

| Step (ms) | Largest shortening (%) | Time (ms) | Shortening at 300 ms (%) |
|----------:|-----------------------:|----------:|-------------------------:|
| 4 | 17.01 | 112 | 3.54 |
| 2 | 16.75 | 112 | 3.46 |
| 1 | 16.57 | 112 | 3.41 |

The result has no published value to compare with. The parts were checked separately: the tension against the reference single-cell tool (differences below 0.006 kPa for a peak of 3.2 kPa), and the coupling of tension and shortening against an ODE solver, on a cube that contracts freely.

`pvloop.py`: a beat of a small ventricle (EllipsoidVentricle, 7338 unknowns) joined to an atrium at 0.3 kPa and to a three-element Windkessel through two valves that open and close, under a tension of the fibres that rises and falls in 200 ms. The cavity pressure is an unknown (`BorderedNewton`). With both time schemes: the phases in the order of a heartbeat (filling, isovolumic contraction, ejection, isovolumic relaxation, filling), 8.4% of the volume ejected, peak pressure 6.06 kPa, the volume constant to 1.3e-10 of itself while both valves stay closed, and the volume change equal to the integral of the flows to 1e-9; 4 Newton iterations per step, 128 s for 300 ms in steps of 5 ms on one GPU. Usage: `python pvloop.py [bossak|generalized_alpha] [time step (ms)] [end (ms)] [file.npz]`.

`closedloop.py`: the ventricle of `heartbeat.py` (Holzapfel-Ogden, 9354 unknowns with the default mesh) as the left ventricle of the closed circulation of CircAdapt; the other chambers, the vessels and the peripheral beds are of zero dimension, and the active stress of the benchmark repeats every 850 ms from the activation of the ventricles (160 ms). One beat in steps of 5 ms, 476 s on one GPU shared with other runs, 3 to 7 Newton iterations per step: the phases of a beat in their order, the cavity from 187.8 to 98.5 mL (ejection fraction 48%), up to 137.1 mmHg, aorta from 77.9 to 123.8 mmHg (with the smooth fibre switch, the default before 28 December 2026: 188.1 mL, 137.2 and 123.9 mmHg, 3 to 8 iterations), the blood conserved to 2e-12. A neo-Hookean ventricle does not get through the contraction: see the docstring. Usage: `python closedloop.py [beats] [time step (ms)] [bossak|generalized_alpha] [file.npz]`.

`fourchamber.py`: the four closed cavities of `FourChamberBox` (cells of 20 mm, 6807 unknowns, Holzapfel-Ogden) as the four chambers of `CircAdapt`, which keeps only the vessels, the peripheral beds and the valves. The planes of the valves are tissue: the plate between an atrium and its ventricle carries the difference of their pressures, and the septum makes the ventricles interact. Each region contracts with a sin^2 twitch (ventricles 160 to 560 ms, 90 and 80 kPa; atria 0 to 200 ms, 15 and 10 kPa). One beat in steps of 5 ms, 852 s on one GPU shared with other runs, 3 to 5 Newton iterations per step: the left ventricle goes through the phases of a beat in their order, from 110.7 to 90.3 mL, up to 93.2 mmHg, its volume constant to 5e-12 while both its valves are closed; the right ventricle ejects 8.5 mL at 15.4 mmHg (110.6 mL, 93.1 mmHg, 8.7 mL at 15.5 mmHg with the smooth fibre switch of before 28 December 2026; the agreements below were measured with it); the volumes of the solid and of the model agree to 1e-12 and the blood is conserved to 3e-15. The two time schemes agreed to 2.4e-4 of the volumes (measured before the venous orifices were opened both ways, 2026-12-22). The box is a test of the coupling, not a heart: its walls of one cell are stiff, so the right ventricle is weak (its two valves are open at the same time for a while, through the inertia of the inflow) and the ventricles do not refill to their first volume. Usage: `python fourchamber.py [beats] [time step (ms)] [cell (mm)]`.

In both examples the venous orifices (SO, PO) of CircAdapt pass blood both ways, as in the circulation tool of the reference simulator; before 2026-12-24 they closed against a backward flow (closed loop: 188.0 to 99.2 mL, 136.9 mmHg; four chambers: 117.2 to 92.5 mL, 94.2 mmHg).

`heartbeat.py`: one beat of a ventricle with inertia, viscosity and a viscoelastic support, the monoventricular problem of R. Arostica et al., "A software benchmark for cardiac elastodynamics", CMAME 435, 117485 (2025). Case 0A has the active stress alone, 0B the pressure alone, 1 both. Usage: `python heartbeat.py [case] [time step (ms)] [end (ms)] [cells on a side of the square at the apex] [rings] [layers] [file for the curves]`.

**Distance (mm) of the displacement of two points from the mean of the ten groups, root mean square over the beat**

| Mesh | Unknowns | Time step (ms) | Case | Point p0 | Point p1 | The groups themselves, p0 |
|------|---------:|---------------:|------|---------:|---------:|--------:|
| published | 94,256 | 10 | 0A | 0.31 | 0.29 | 0.21 to 0.87 |
| published | 94,256 | 5 | 0B | 0.82 | 0.66 | 0.36 to 2.01 |
| published | 94,256 | 10 | 1 | 0.38 | 0.38 | 0.24 to 0.95 |
| published | 94,256 | 5 | 1 | 0.37 | 0.37 | 0.24 to 0.95 |
| 4 8 2 | 9,354 | 10 | 1 | 4.28 | 3.32 | |
| 6 12 3 | 29,089 | 10 | 1 | 2.81 | 2.37 | |
| 8 16 4 | 66,064 | 10 | 1 | 1.67 | 1.43 | |

* The table was measured with the smooth fibre switch of `HolzapfelOgden` with k = 100, as in the tables of parameters of the benchmark (its Eq. 3 defines a step and calls the smooth switch a suggested approximation): `heartbeat.py` sets it, while the default of `HolzapfelOgden` is the step since 28 December 2026. With the step the distances at a time step of 10 ms on the published mesh are the same in cases 0A (0.36 and 0.31 mm, against all eleven groups of the repository) and 1 (0.40 and 0.38), and 0.02 mm larger in case 0B (0.98 and 0.89 against 0.96 and 0.87).
* The curves of the groups and the published mesh are at https://doi.org/10.5281/zenodo.14260459; they are not in this repository. The largest displacement is about 36 mm. The meshes of the script need more cells than the last one of the table.
* In case 0B the ventricle loses its stability at about 220 ms and moves 16 mm to one side. The problem has the symmetry of a rotation, so that the mesh chooses the side: compare on the published mesh. After that, elements at the apex are crushed (det F down to 0.07 at a quadrature point) and some steps must be shorter; the script halves a step that does not converge.

## From a parameter file

`parfile.py`: a block of myocardium of 4 x 1 x 1 mm, run from a `.par` file as the `PDEnsorflow` executable runs it (`PDEnsorflow +F block.par`). The script writes the mesh in the three-file format (um, fibres along x), the vertex file of the face x = 0 and `block.par` in a new folder (a temporary one unless a folder is given), then calls the front end. With `mechDT > 0` the front end first runs the monodomain (ten Tusscher-Panfilov) to get the activation time of each element, then contracts a Guccione material (`mregion` type 9, kappa 200 kPa) with the TanhStress tension (Tpeak 20 kPa). The block is held and stimulated on the face x = 0.

Usage: `python parfile.py [folder] [command-line options]`; the options override `block.par`, e.g. `python parfile.py /tmp/block -tend 60`.

**Shortening of the free end of the block (8 x 2 x 2 cells, CPU, 65 s)**

| t (ms) | 0 | 8 | 16 | 24 | 32 | 40 |
|---|---:|---:|---:|---:|---:|---:|
| mean u_x of the face x = 4 mm (um) | 0.0 | -45.0 | -328.0 | -686.1 | -931.7 | -1081.2 |

The activation reaches all 192 elements; Newton takes 3 or 4 iterations a step. The equality of this route with the solver built by hand is the subject of `Tests/CICD/unit/test_mechanics_front_end.py`. The script reads `u.igb` itself: its frames are `vec3f`, which `IGBReader` does not read.
