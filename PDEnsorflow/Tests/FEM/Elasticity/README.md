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
