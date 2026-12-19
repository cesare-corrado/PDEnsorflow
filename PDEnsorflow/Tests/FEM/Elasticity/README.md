# Tests/FEM/Elasticity

`beam.py`: bending of a beam of myocardium under a pressure that follows its surface, problem 1 of S. Land et al., *Proc. R. Soc. A* 471:20150641 (2015). Incompressible Guccione material, displacement of order 2 and pressure of order 1.

Usage: `python beam.py [cells per mm]`. It prints the deformed position of the point (10, 0.5, 1).

**Deflection of the tip of the beam against the size of the mesh**

| Cells per mm | Unknowns | z of the tip (mm) |
|-------------:|---------:|------------------:|
| 1 |   611 | 4.0696 |
| 2 | 3,264 | 4.1411 |
| 4 | 20,708 | 4.1595 |

The paper gives its results in figures only, so there is no published number to compare with. The equations were checked with scikit-fem: with the same mesh and quadrature, the solution of this library is in equilibrium there to round-off (relative residual below 3e-10).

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
