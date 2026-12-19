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
