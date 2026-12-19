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
* `solve()` solves the linear system using the conjugate gradients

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
* `set_flexible(True)`: flexible GMRES, required when the preconditioner changes between
  iterations (for instance when it contains an iterative solver);
* `converged()`, `niters()`, `residual()`, `residual_history()`: outcome of the last solve.
  A solve that does not converge prints a warning and returns the best solution found.

The precision is the one of the matrix, the right-hand side and the initial guess, which
must agree. `JacobiPrecond` stores float32 by default; pass `{'dtype': tf.float64}` for a
float64 system.
