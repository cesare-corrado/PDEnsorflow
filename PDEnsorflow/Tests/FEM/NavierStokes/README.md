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

## Profile in an unbounded fluid

`naca.py`: flow around a NACA 4-digit profile. Chord 1, speed of the stream 1, viscosity 1/Reynolds.

Usage: `python naca.py [digits] [Reynolds] [angle] [segments around the profile] [radius] [end time] [time step] [monolithic|correction]`. Without an end time it finds the steady flow. Reynolds `inf` is the Euler flow, compared with the panel method of `panel_method.py`.

**Conditions on the boundaries**

| Boundary | Condition |
|----------|-----------|
| Profile, viscous flow | u = 0 |
| Profile, Euler flow | u . n = 0 |
| Outer boundary where the fluid enters or runs along it | u = velocity of the stream |
| Outer boundary where the fluid leaves | mu du/dn - p n = 0 |

The domain is nearly a circle (default radius: 50 chords), and the angle of attack turns the stream. Two choices matter:

* The velocity is imposed up to 12 degrees past the two sides of the domain. With the change exactly at the sides, fluid entered through one node of the open part and Newton found no solution for some meshes and angles. With this choice all of the 24 steady flows tried converged.
* The iteration starts from the stream. From a fluid at rest Newton fails.

**Steady flow at Reynolds 1000 and above: this solver against published values**

| Profile | Reynolds | Angle | Segments | Drag | Published | Lift | Published |
|---------|---------:|------:|---------:|-----:|----------:|-----:|----------:|
| 0012 | 1000 | 0 | 128 | 0.1194 | 0.119 (a), 0.119 (b) | 0.001 | 0 |
| 0012 | 2000 | 0 | 128 | 0.0834 | 0.084 (a), 0.084 (b) | 0.000 | 0 |
| 0012 | 5000 | 0 | 256 | 0.0522 | 0.052 (a), 0.054 (b) | 0.000 | 0 |
| 4412 | 1000 | 0 | 128 | 0.1231 | 0.1232 (c) | 0.0421 | 0.0427 (c) |
| 4412 | 1000 | 5 | 128 | 0.1343 | 0.1340 (c) | 0.2968 | 0.2922 (c) |

(a) hybrid lattice Boltzmann method and (b) XFOIL, both in [arXiv 2006.10487](https://arxiv.org/abs/2006.10487); (c) finite volumes, table 4 of [this thesis](https://open.metu.edu.tr/handle/11511/96363).

At Reynolds 500 without incidence the drag is 0.1724, 2 to 3% below the values quoted in [arXiv 1901.08766](https://arxiv.org/abs/1901.08766) (0.1759, 0.1762 and 0.178). It does not change with 64, 128 or 256 segments (0.1723 to 0.1724). Those values come from methods for a slightly compressible fluid; whether that explains the difference was not checked.

**Influence of the size of the domain, 0012, 128 segments**

| Radius (chords) | Drag, Reynolds 500, 0 degrees | Drag, Reynolds 1000, 4 degrees | Lift, Reynolds 1000, 4 degrees |
|----------------:|------:|------:|------:|
|   5 | 0.1749 | 0.1260 | 0.2027 |
|  15 | 0.1728 | 0.1246 | 0.2036 |
|  50 | 0.1724 | 0.1247 | 0.2036 |
| 150 | 0.1722 | 0.1249 | 0.2058 |

**Lift without viscosity against the potential flow**

| Profile | Angle | Segments | Radius | Lift | Panel method |
|---------|------:|---------:|-------:|-----:|-------------:|
| 0012 | 5 |  64 |  50 | 0.568 | 0.603 |
| 0012 | 5 | 128 |  50 | 0.587 | 0.603 |
| 0012 | 5 | 256 |  50 | 0.594 | 0.603 |
| 0012 | 5 | 256 | 150 | 0.597 | 0.603 |
| 2412 | 0 | 256 |  50 | 0.256 | 0.259 |
| 2412 | 5 | 256 |  50 | 0.850 | 0.861 |

The lift is not imposed: with the sharp trailing edge, the small dissipation of the method (`graddiv` and `cs`) selects it. Without dissipation there is no steady solution.

A steady flow takes 9 s with 128 segments (74,368 unknowns) and 45 s with 256 (296,192), on the CPU.

**Vortex shedding, 0012, Reynolds 1000, 10 degrees, advanced to t = 60 and measured over the last 18 to 20 periods**

| Segments | Radius | Time step | Strouhal | Mean drag | Mean lift | Range of the lift |
|---------:|-------:|----------:|---------:|----------:|----------:|------------------:|
|  64 | 15 | 0.04 | 0.830 | 0.163 | 0.406 | 0.045 |
|  96 | 15 | 0.04 | 0.852 | 0.164 | 0.413 | 0.044 |
| 128 | 15 | 0.04 | 0.855 | 0.164 | 0.413 | 0.043 |
| 128 | 15 | 0.08 | 0.811 | 0.162 | 0.402 | 0.035 |
|  96 | 15 | 0.02 | 0.862 | 0.164 | 0.412 | 0.046 |
| 128 |  4 | 0.04 | 0.877 | 0.166 | 0.413 | 0.037 |

Published Strouhal numbers, quoted in [arXiv 1901.08766](https://arxiv.org/abs/1901.08766): 0.861, 0.862 and 0.863. The last row puts the open boundary 4 chords from the profile, where the vortices are still strong: they leave the domain without trouble, and the Strouhal number changes by 2.5%. Flows with stronger vortices (larger angles) were not tried; there the fluid may enter through the open boundary.

The run with 128 segments and a step of 0.04 is `python naca.py 0012 1000 10 128 15 60 0.04`: about half an hour on the CPU.

With the `PressureCorrectionSolver` (last argument `correction`), 96 segments: Strouhal 0.857, mean drag 0.165 and mean lift 0.417 with a step of 0.04; 0.862, 0.164 and 0.413 with 0.02.

## Vortex shedding behind a cylinder

`cylinder_shedding.py`: benchmark 2D-2 of Schafer and Turek, Reynolds 100, advanced to t = 6 and measured over the last 30%. Usage: `python cylinder_shedding.py [segments on a side of the block] [time step] [end time] [correction|monolithic] [sweeps]`.

**Cylinder at Reynolds 100: the two flow solvers against published values**

| Solver | Segments | Time step | Strouhal | Largest drag | Smallest lift | Largest lift |
|--------|---------:|----------:|---------:|-------------:|--------------:|-------------:|
| Monolithic | 16 | 0.005 | 0.2983 | 3.207 | -0.995 | 0.956 |
| Correction, 2 sweeps | 16 | 0.005 | 0.2984 | 3.213 | -1.009 | 0.973 |
| Correction, 2 sweeps | 16 | 0.0025 | 0.2990 | 3.210 | -1.002 | 0.964 |
| Correction, 1 sweep | 16 | 0.0025 | 0.2996 | 3.217 | -1.019 | 0.981 |
| Correction, 2 sweeps | 32 | 0.0025 | 0.3015 | 3.225 | -1.018 | 0.984 |
| Published | | | 0.3019 (a) | 3.228 (b) | -1.021 (b) | 0.986 (b) |

(a) [Featflow](https://wwwold.mathematik.tu-dortmund.de/~featflow/en/benchmarks/cfdbenchmarking/flow/dfg_benchmark2_re100.html), finest level; (b) tables 2 and 3 of [arXiv 1805.06787](https://arxiv.org/abs/1805.06787), finest level.

**One or two sweeps with a large step: largest drag and lift, 8 segments**

| Time step | Monolithic | 2 sweeps | 1 sweep |
|----------:|-----------:|---------:|--------:|
| 0.0025 | 2.976, 0.382 | not run | 2.980, 0.397 |
| 0.005 | 2.976, 0.381 | 2.978, 0.390 | 2.991, 0.443 |
| 0.01 | 2.974, 0.371 | 2.985, 0.414 | 3.751, 0.988 (wrong) |

At a step of 0.005 the fluid crosses about one of the smallest cells.

**Influence of the convective term (`convection`)**

| Test | convective | skew | conservative |
|------|-----------:|-----:|-------------:|
| Cylinder, Reynolds 20, 16 segments: error on the drag | -0.13% | -0.13% | -0.13% |
| the same: error on the lift | -2.0% | -1.2% | -0.3% |
| Cylinder, Reynolds 100, monolithic, 16 segments, step 0.005: largest drag | not run | 3.207 | 3.195 |
| the same: largest lift (published 0.986) | not run | 0.956 | 0.916 |
| the same with the pressure correction: largest drag | 3.231 | 3.213 | fails at t = 1.16 |
| the same: largest lift | 1.028 | 0.973 | fails at t = 1.16 |
| Vortex of viscosity 0.002 in a stream, 8 cells per side: error | 0.0112 | 0.0131 | 0.0337 |
| the same, 16 cells per side | 0.0019 | 0.0019 | 0.0021 |
| Euler vortex without dissipation, t = 2: energy over the first one | 1.005 | 0.914 | fails at t = 1.24, after 36 times |
| the same with `graddiv` 0.1 | 0.999 | 0.999 | 0.999 |

The pressure correction with the conservative form works with half of the step (largest drag 3.197, lift 0.924) or with `graddiv` 0.01 (3.225 and 1.007). Skew is the default because it is the only one that cannot create energy.

## Nozzle driven by the total pressure

`nozzle.py`: a channel whose height goes from 1 to 1/2, from rest, with the total pressure 1/2 at the inlet (`impose_pressure`) and zero stress at the outlet. Without viscosity the theorem of Bernoulli gives the steady flow. Usage: `python nozzle.py [cells across] [viscosity, 0 for slip walls] [end time] [time step] [correction|monolithic]`.

**Nozzle at t = 20, step 0.05: mean speeds and pressure at the inlet**

| Solver | Cells across | Viscosity | Speed at the outlet | Speed at the inlet | Pressure at the inlet |
|--------|-------------:|----------:|--------------------:|-------------------:|----------------------:|
| Monolithic | 8 | 0 | 0.9969 | 0.4985 | 0.3794 |
| Correction | 8 | 0 | 0.9969 | 0.4985 | 0.3782 |
| Monolithic | 16 | 0 | 0.9988 | 0.4994 | 0.3770 |
| Correction | 16 | 0 | 0.9988 | 0.4995 | 0.3761 |
| Bernoulli, steady flow | | 0 | 1 | 0.5 | 0.375 |
| Monolithic | 16 | 0.01 | 0.4107 | 0.2054 | 0.4783 |
| Correction | 16 | 0.01 | 0.4107 | 0.2055 | 0.4783 |

## Sphere in an unbounded fluid

`sphere.py`: 3D flow around a sphere, advanced in time from the uniform stream, with the conditions of `naca.py` on the outer boundary. Usage: `python sphere.py [Reynolds] [cells on a side of the cube] [layers] [radius (diameters)] [end time] [time step] [correction|monolithic]`.

**Drag of a sphere at Reynolds 100, t = 19.5, step 0.1, radius 15 diameters**

| Cells | Layers | Unknowns | Drag | Side force |
|------:|-------:|---------:|-----:|-----------:|
|  8 | 12 | 120,368 | 1.083 | 1e-4 |
| 12 | 18 | 400,292 | 1.086 | 1e-4 |

Values quoted in table 5 of [arXiv 2206.06875](https://arxiv.org/abs/2206.06875): 1.087, 1.0895 and 1.092 (computed), 1.08 (measured).
