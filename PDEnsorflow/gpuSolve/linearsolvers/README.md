# Linear Solvers

This sub-module of `gpuSolve` defines the linear solvers to solve linear problems (inversion of the matrices).
It contains:

* `conjGrad`: conjugate gradient, for symmetric positive definite matrices
* `gmres`: restarted GMRES, for general matrices



## ConjGrad
A Class to solve linear systems with the conjugate gradient (CG) method. 
This method works **OLNY** if the matrix is symmetric positive definite.
Member functions:

* `set_maxiter(maxit)`: sets the maximum number of iterations to *maxit*
* `set_toll(toll)`: sets the tolerance on the residual used to determine the convergence to *toll*
* `set_matrix(Amat)`: assigns the sparse matrix that defines the linear system to the solver
* `set_RHS(RHS)`: assigns  the righ-hand side of the linear problem to the solver
* `set_X0(X0)`: assigns the inital guess X0 to the solver
* `maxiter()`: returns the maximum number of iterations
* `toll()`: returns the tolerance on the residual used to determine the convergence
* `matrix()`: returns the sparse matrix that defines the linear system
* `RHS()`: returns the right-hand side of the linear problem
* `X()`: returns the solution/initial value
* `verbose()`: returns the verbosity flag
* `summary()`: prints info on the solver convergence
* `check_every()`: returns how many iterations pass between two tests of the residual (5): the counts of `niters()` are multiples of it, except at `maxiter`; the nonlinear solvers add it to the slack of their test of a growth of the iterations (4 and 6 iterations, counted 5 and 10, rebuilt the preconditioner)
* `solve()` solves the linear system using the conjugate gradients. The norm ||M^-1 b|| of the relative test costs one more preconditioner solve; it is skipped when `toll_rel` is 0 and when X0 is zero (it is then that of the first residual), with the same results to the bit, in both loops. The graph loop stops at `maxiter` as the eager one (a pass of 5 ran past it: 7 gave 10).

## GMRES
A Class to solve linear systems with the restarted GMRES method. The matrix can be
non-symmetric or indefinite: the Jacobian of a nonlinear problem, a convection term,
a velocity-pressure saddle point. For a symmetric positive definite matrix use
`ConjGrad`, which costs less per iteration and stores no basis.

The interface is the one of `ConjGrad` (`set_matrix`, `set_RHS`, `set_X0`, `set_precond`,
`solve`, `X`, ...), with these differences:

* the tolerances apply to the norm of the **true residual** `b - A x`, because the
  preconditioner is on the right; `ConjGrad` tests the preconditioned residual;
* `set_restart(restart)`: size of the Krylov basis before a restart (default 50). The
  memory is `restart` vectors, twice that for the flexible variant;
* `set_extra_matrix(E)`: a second sparse matrix in the products, not in the preconditioner (the Newton solvers give it `extra_jacobian` of the problem);
* `set_flexible(True)`: flexible GMRES, required when the preconditioner changes between
  iterations (for instance when it contains an iterative solver);
* `converged()`, `niters()`, `residual()`, `residual_history()`: outcome of the last solve. A zero right-hand side with no absolute tolerance converges: `ConjGrad` tests residual <= tolerance (with < its eager loop ran to `maxiter` and reported a failure, and a fluid at rest failed its steps).
  A solve that does not converge prints a warning and returns the best solution found.

The precision is the one of the matrix, the right-hand side and the initial guess, which
must agree. `JacobiPrecond` stores float32 by default; pass `{'dtype': tf.float64}` for a
float64 system.

## Preconditioners
All of them derive from `AbstractPrecond`: `build_preconditioner(I,J,V,msize)` takes the matrix
in COO form, `update_preconditioner(I,J,V,msize)` adapts the preconditioner to new values of the
same sparsity pattern (a Newton iteration), `solve_precond_system(residual)` applies it.

* `JacobiPrecond`: inverse of the diagonal. Almost free, but the number of iterations doubles
  when the mesh size is halved.
* `AMGPrecond`: one V-cycle of smoothed-aggregation multigrid. The number of iterations barely
  depends on the mesh. The set-up runs on the host, the cycle on the device. For a vector
  problem pass `block_size` (components per node, unknowns ordered node by node) and, for
  elasticity, the six rigid body modes as `near_nullspace`. The smoother is a Chebyshev
  polynomial (`'smoother': 'chebyshev'`, the default), one damped Jacobi sweep
  (`'jacobi'`), or `'auto'`: Jacobi when ||S - S^T|| > 0.05 ||S + S^T|| (`asymmetry`),
  Chebyshev otherwise, with S = D^-1/2 A D^-1/2 on the unknowns coupled to others, so that
  neither the units nor the unit rows of the fixed unknowns change the choice
  (`AMGPrecond.asymmetry_of`). The Jacobi sweep is not enough everywhere: in a channel at a
  Reynolds number of 200 GMRES stalled with it too, and `'lu'` is the preconditioner there. The polynomial damps the eigenvalues of D^-1 A in a real interval;
  where convection dominates they are complex, and it amplifies the error. On a
  convection-diffusion matrix GMRES then stalled from a mesh Peclet number of 1.5 on, and
  with `'jacobi'` it converged in 26, 49 and 90 iterations at 0.5, 2.4 and 5; on a
  symmetric matrix Jacobi is the weaker one (19 iterations instead of 10).
* `LUPrecond`: exact sparse LU on the host. GMRES then converges in one iteration for any
  matrix, saddle points included; meant for small and 2D problems.
  `{'symmetric_pattern': True}` keeps the pivots on the diagonal, with a suitable ordering.
  On the steady flow around a profile (74,368 unknowns) the factorisation takes 0.9 s
  instead of 7.5 s; the factors are less accurate, which GMRES corrects.

GMRES iterations to a relative residual of 1e-8:

| Problem                         | Unknowns | Jacobi | AMG |
|---------------------------------|---------:|-------:|----:|
| 2D Poisson                      |   66,049 |  >1500 |  12 |
| 3D Poisson                      |   35,937 |    420 |  10 |
| 3D elasticity, Poisson ratio 0.3 |  107,811 |  >1500 |  12 |
| 3D elasticity, Poisson ratio 0.45 | 107,811 |  >1500 |  29 |

### Saddle-point matrices
A mixed problem (displacement or velocity, and pressure) has a zero block on the diagonal:
Jacobi and multigrid cannot be used on the whole matrix. `BlockPrecond(split, primal, schur)` solves
with the upper triangle of the block factorisation; `primal` is a preconditioner of the first
block (`AMGPrecond` or `LUPrecond`) and `schur` one of the pressure:

* `MassSchur`: scaled mass matrix of the pressure, for a solid or a Stokes flow.
* `PCDSchur` (in `gpuSolve.physics.fluids`): pressure convection-diffusion, for Navier-Stokes.

Incompressible neo-Hooke block: 20 to 25 GMRES iterations from 2,312 to 49,072 unknowns with `AMGPrecond`.
`AMGPrecond` is not suited to a velocity block where convection dominates (steady flow at
Reynolds 500): use `LUPrecond` there. In the time steps of a flow, `NavierStokesSolver` and
`PressureCorrectionSolver` give it the `'auto'` smoother.

### Which preconditioner for a heat step with `ConjGrad`
AMG and LU work with both loops of `ConjGrad`. For the matrix `M + 0.5 dt D K` of a
heat or monodomain step **Jacobi stays the right choice while `dt` is small**: the mass
matrix dominates and few iterations are enough. AMG pays off when the step, or the
refinement of the mesh, makes the stiffness matrix dominate. LU is not competitive here.

**CG solve time on heat-step matrices, RTX A2000, float32, relative tolerance 1e-5 (iterations in brackets)**

| Mesh (P1, side 10, D = 0.5) | dt | Jacobi | AMG | LU |
| --- | ---: | ---: | ---: | ---: |
| 2D, 251,001 nodes | 0.01 | 31 ms (40) | 27 ms (5) | 550 ms (5) |
| 2D, 251,001 nodes | 0.5 | 198 ms (260) | 45 ms (10) | 553 ms (5) |
| 2D, 251,001 nodes | 10 | 771 ms (1045) | 50 ms (10) | 553 ms (5) |
| 3D, 274,625 nodes | 0.01 | 9 ms (10) | 21 ms (5) | not run |
| 3D, 274,625 nodes | 0.5 | 34 ms (45) | 26 ms (5) | not run |
| 3D, 274,625 nodes | 10 | 123 ms (160) | 46 ms (10) | not run |

`ConjGrad` tests the convergence every 5 iterations, so the counts are multiples of 5.
The set-up of AMG took 0.4 to 1.5 s, that of LU 3.6 s; it is paid once when the matrix
does not change.
