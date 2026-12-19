# Nonlinear solvers

This sub-module of `gpuSolve` finds `U` with `F(U) = 0`. It contains:

* `Newton`: the Jacobian is assembled at every iteration; quadratic convergence.
* `Broyden`: the Jacobian is assembled once, and its inverse is corrected after every step with two vectors. More iterations, each with one residual and one linear solve with the same preconditioner. It assembles a new Jacobian when its memory is full or when it finds no descent.
* `AbstractNonlinearSolver`: what the two share.

The problem is any object with `residual(U)`, `jacobian_values(U)`, `pattern()`, `matrix(values)` and `size()`, such as `gpuSolve.matrices.NonlinearAssembler`. The linear solver carries its own preconditioner.

```python
solver = Newton(problem, GMRES({'precond': AMGPrecond({'dtype': tf.float64})}), {'toll': 1.0e-10})
U      = solver.solve(U0)
solver.converged(), solver.niters(), solver.residual_history()
```

Parameters (config dict):

* `maxiter`, `toll` (absolute), `toll_rel` (relative to the first residual), `linear_toll`, `verbose`
* `line_search_on`: what a step must decrease. `'residual'` (default) for a flow, `'energy'` for a solid, `'none'`. The choice matters: a bending beam takes 4 iterations per load step with `'energy'` and 18 with `'residual'`; the lid-driven cavity at Reynolds 1000 converges with `'residual'` only.
* `precond_growth`: a preconditioner is kept until a linear solve needs this factor times the iterations of the first one (default 1.5); 0 builds one for every Jacobian, better for a steady flow.
* `Newton` only: `adaptive_toll` relaxes the linear solves far from the solution (Eisenstat and Walker).
* `Broyden` only: `memory`, the number of corrections kept.
