# Tests/FEM/NavierStokes

* `cylinder.py`: steady flow around a cylinder at Reynolds 20, benchmark 2D-1 of M. Schafer and S. Turek (1996). Usage: `python cylinder.py [segments on a side of the block]`.

The reference values are drag 5.57953523384, lift 0.010618948146 and pressure difference 0.11752016697.

**Difference from the reference values against the size of the mesh**

| Segments | Unknowns | Drag | Lift | Pressure difference | GMRES iterations |
|---------:|---------:|-----:|-----:|--------------------:|-----------------:|
|  8 |  4,312 | -0.51% | +15.87% | +0.81% | 74 |
| 16 | 16,688 | -0.13% |  -1.17% | +0.15% | 69 |
| 32 | 65,632 | -0.03% |  -0.40% | -0.01% | 72 |

* `euler_vortex.py`: steady vortex of an inviscid fluid, advanced to t = 2. Every change is an error. It shows why an Euler flow needs the grad-div stabilisation: with 8 cells per side the largest error is 3.29 with no dissipation, 0.94 with the Smagorinsky model and 0.032 with both. Usage: `python euler_vortex.py [cells per side]`.
