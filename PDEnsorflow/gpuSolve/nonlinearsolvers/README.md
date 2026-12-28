# Nonlinear solvers

This sub-module of `gpuSolve` finds `U` with `F(U) = 0`. It contains:

* `Newton`: the Jacobian is assembled at every iteration; quadratic convergence.
* `Broyden`: the Jacobian is assembled once, and its inverse is corrected after every step with two vectors. More iterations, each with one residual and one linear solve with the same preconditioner. It assembles a new Jacobian when its memory is full or when it finds no descent.
* `BorderedNewton`: Newton for a problem with a few more unknowns and equations, a border (the pressures of the cavities of a solid joined to a circulation). Each iteration solves with the Jacobian of the problem alone, once for the residual and once for each unknown of the border, then a small dense system (bordering, Keller 1983). The border gives `size()`, `values()`, `set_values(lam)`, `residual(U)`, `columns(U)` (dF/dlam), `rows(U)` (dg/dU) and `diagonal(U)` (dg/dlam). Converges quadratically (border residual 2e-2, 1e-4, 3e-9, 2e-15 on the filling of a ventricle). `'warm_columns': True` starts the solves of Y from the columns of the last iteration (default False: from zero); the tolerance stays relative to ||B||.
* `AbstractNonlinearSolver`: what they share.

The problem is any object with `residual(U)`, `jacobian_values(U)`, `pattern()`, `matrix(values)` and `size()`, such as `gpuSolve.matrices.NonlinearAssembler`. The linear solver carries its own preconditioner.

```python
solver = Newton(problem, GMRES({'precond': AMGPrecond({'dtype': tf.float64})}), {'toll': 1.0e-10})
U      = solver.solve(U0)
solver.converged(), solver.niters(), solver.residual_history()
```

Parameters (config dict):

* `maxiter`, `toll` (absolute), `toll_rel` (relative to the first residual), `linear_toll`, `verbose`
* `set_reference_residual(norm)`: the next solve stops at `toll_rel` times norm instead of its first
  residual (once); a solve started from a prediction keeps the target of the usual start
* `line_search_on`: what a step must decrease. `'residual'` (default) for a flow, `'energy'` for a solid, `'none'`. The choice matters: a bending beam takes 4 iterations per load step with `'energy'` and 18 with `'residual'`; the lid-driven cavity at Reynolds 1000 converges with `'residual'` only.
* `precond_growth`: a preconditioner is kept until a linear solve needs this factor times the iterations of the first one (default 1.5), and then built anew (a multigrid one with new aggregates: an update with those of the first matrix left 79 GMRES iterations per solve where a new hierarchy takes 12); 0 sets it up again for every Jacobian, better for a steady flow, as an update (a multigrid one keeps its aggregates, and a solve that fails with them is repeated with a new hierarchy). Only solves from zero set and test this reference: a solve from a guess may need 1 iteration whatever the preconditioner, and a zero right-hand side needs 0. The linear tolerance is at least 100 eps of the dtype: below it GMRES stagnates at the round-off in float32 (7e-6), which looked like a failure of the preconditioner.
* A linear solve that does not converge (it reaches `maxiter`, or GMRES stops early because a restart cycle no longer reduces the residual) is repeated once with a preconditioner built anew (a multigrid one with new aggregates: an update kept those of an older matrix, 128 GMRES iterations against 14); without a preconditioner it is not repeated. A solve that meets its tolerance at its last iteration has converged (`converged()` of the linear solver, which `ConjGrad` has too), and the count of a failed solve is not the reference of the rebuilds. `nlinear_failed()` counts the solves that fail even then; `summary()` reports them. Before this check, an outdated LU left GMRES at a relative residual of 0.98 after 100 of 500 iterations, and Newton used that correction.
* `Newton` only: `adaptive_toll` relaxes the linear solves far from the solution (Eisenstat and Walker).
* `Broyden` only: `memory`, the number of corrections kept.
