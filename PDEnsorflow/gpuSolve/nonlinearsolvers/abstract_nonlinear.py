#!/usr/bin/env python
"""
    AbstractNonlinearSolver: what the Newton and the Broyden solvers share.

    Copyright 2022-2023 Cesare Corrado (c.corrado@imperial.ac.uk)
"""
from abc import ABCMeta, abstractmethod
import numpy as np
import tensorflow as tf


class AbstractNonlinearSolver(metaclass=ABCMeta):
    """
    class AbstractNonlinearSolver
    This class solves F(U) = 0. The problem is any object with
        residual(U)        -> F(U), shape (size,1)
        jacobian_values(U) -> entries of dF/dU, in the order of pattern()
        pattern()          -> rows and columns of the entries (host arrays)
        matrix(values)     -> the sparse matrix with those entries
        size()             -> number of unknowns
    as NonlinearAssembler. The linear solver (GMRES, or ConjGrad for a symmetric
    positive definite Jacobian) carries its own preconditioner.

    Each derived solver implements _iterate(U, R).
    """

    def __init__(self, problem, linear_solver, config: dict = None):
        self._maxiter : int            = 25
        # the iterations stop when ||F|| is below the absolute tolerance or below
        # the relative one times the first ||F||. Keep toll above round-off: with
        # toll 0 (or 1e-20) a solve that starts at the solution, ||F|| of round-off,
        # has a target below round-off and reports no convergence
        self._toll : float             = 1.0e-10
        self._toll_rel : float         = 1.0e-8
        # relative tolerance of the linear solves
        self._linear_toll : float      = 1.0e-6
        # what a step must decrease, else it is halved:
        #   'residual' ||F||. The choice for a flow: at Reynolds 1000 the two
        #              others diverge on the lid-driven cavity.
        #   'energy'   the work |D . F| of the correction D, or ||F||. The choice
        #              for a solid: the residual of a slender body grows before it
        #              converges, because a rotation stretches it at first order;
        #              a bending beam takes 4 iterations, against 18 with
        #              'residual' (H. Matthies, G. Strang, IJNME 14, 1979).
        #   'none'     nothing: the full step, as long as the residual is finite
        self._line_search_on : str     = 'residual'
        # the largest number of halvings of one step
        self._max_halvings : int       = 10
        # the preconditioner is rebuilt when a linear solve needs more than this
        # factor times the iterations of the first solve after the last rebuild;
        # 0 rebuilds it for every new Jacobian. A multigrid set-up costs more
        # than the solve, and the Jacobian changes little near the solution.
        self._precond_growth : float   = 1.5
        self._verbose : bool           = False
        self._configure(config)
        if self._line_search_on not in ('residual', 'energy', 'none'):
            raise ValueError("line_search_on = {}: expected 'residual', 'energy' or 'none'".format(self._line_search_on))

        self._Problem                  = problem
        self._LinearSolver             = linear_solver
        self._converged : bool         = False
        self._niters : int             = 0
        self._residual_history : list  = []
        self._linear_history : list    = []
        self._njacobian : int          = 0
        self._nprecond : int           = 0
        # linear solves that did not converge even with a new preconditioner
        self._nlinear_failed : int     = 0
        self._precond_ready : bool     = False
        # the next set-up builds the preconditioner anew (see _solve_linear)
        self._precond_rebuild : bool   = False
        self._precond_reference : int  = None
        # decades of reduction asked of the solve that set the reference: a solve with a
        # tighter tolerance needs more iterations with the same preconditioner, so the
        # counts are compared per decade (with a fixed tolerance, as before)
        self._precond_decades : float  = None
        # the norm that toll_rel multiplies in the next solve, instead of its first
        # residual (see set_reference_residual); used once
        self._reference_residual : float = None

    def _configure(self, config: dict):
        if config is not None:
            for attribute in self.__dict__.keys():
                if attribute[1:] in config.keys():
                    setattr(self, attribute, config[attribute[1:]])

    # ---- accessors ----------------------------------------------------------
    def Problem(self):
        """ Problem() returns the problem """
        return(self._Problem)

    def LinearSolver(self):
        """ LinearSolver() returns the linear solver """
        return(self._LinearSolver)

    def converged(self) -> bool:
        """ converged() returns True if the last solve met one of the tolerances """
        return(self._converged)

    def line_search_on(self) -> str:
        """ line_search_on() returns what the line search measures: 'residual', 'energy'
            or 'none' """
        return(self._line_search_on)

    def niters(self) -> int:
        """ niters() returns the number of nonlinear iterations of the last solve """
        return(self._niters)

    def residual_history(self) -> list:
        """ residual_history() returns ||F|| at the start and after every iteration """
        return(self._residual_history)

    def linear_history(self) -> list:
        """ linear_history() returns the iterations of every linear solve """
        return(self._linear_history)

    def njacobian(self) -> int:
        """ njacobian() returns the number of Jacobians assembled by the last solve """
        return(self._njacobian)

    def nprecond(self) -> int:
        """ nprecond() returns the number of times the last solve set up the preconditioner """
        return(self._nprecond)

    def nlinear_failed(self) -> int:
        """ nlinear_failed() returns the number of linear solves of the last solve that did
            not converge with a new preconditioner: their corrections are inexact """
        return(self._nlinear_failed)

    def set_toll(self, toll: float):
        """ set_toll(toll) sets the absolute tolerance on ||F|| """
        self._toll = toll

    def set_toll_rel(self, tollrel: float):
        """ set_toll_rel(tollrel) sets the tolerance on ||F|| relative to its first value """
        self._toll_rel = tollrel

    def set_reference_residual(self, norm: float):
        """ set_reference_residual(norm) makes the next solve stop at toll_rel times norm
            instead of toll_rel times its first residual: a solve started from a better
            guess (a prediction) then keeps the target it would have had from the usual
            one, instead of a tighter one """
        self._reference_residual = norm

    def _relative_base(self) -> float:
        """ the norm that toll_rel multiplies in this solve; it forgets the reference """
        base                     = self._residual_history[0] if self._reference_residual is None else self._reference_residual
        self._reference_residual = None
        return(base)

    def reset_preconditioner(self):
        """ reset_preconditioner() makes the next solve set the preconditioner up anew,
            e.g. after the solves of another problem (a steady flow before time steps:
            the first step took 640 GMRES iterations with the steady one, 40 anew) """
        self._precond_ready   = False
        self._precond_rebuild = True

    def set_precond_growth(self, growth: float):
        """ set_precond_growth(growth) sets when an old preconditioner is replaced: when
            a solve needs more than growth times the iterations of the first one after its
            set-up (then it is built anew), or with every Jacobian for 0 (then updated: a
            multigrid one keeps its aggregates, and is built anew only if a solve fails) """
        self._precond_growth = growth

    def precond_growth(self) -> float:
        """ precond_growth() returns the value given to set_precond_growth """
        return(self._precond_growth)

    def summary(self):
        """ summary() prints info on the convergence """
        tf.print('{}{} {} in {} iterations (residual {:4.3e}; {} linear iterations, {} Jacobians, '
                 '{} preconditioners{})'.format('' if self._converged else 'WARNING: ', type(self).__name__,
                                              'converged' if self._converged else 'not converged', self._niters,
                                              self._residual_history[-1], sum(self._linear_history),
                                              self._njacobian, self._nprecond,
                                              '' if self._nlinear_failed == 0 else
                                              '; {} linear solves not converged'.format(self._nlinear_failed)))

    # ---- shared steps -------------------------------------------------------
    def _set_jacobian(self, U: tf.Tensor):
        """ assembles the Jacobian at U and gives it to the linear solver """
        self._state  = U
        self._values = self._Problem.jacobian_values(U)
        self._LinearSolver.set_matrix(self._Problem.matrix(self._values))
        # a derivative outside the pattern, e.g. that of a cavity pressure on a cap
        extra = self._Problem.extra_jacobian(U) if hasattr(self._Problem, 'extra_jacobian') else None
        if extra is not None and not hasattr(self._LinearSolver, 'set_extra_matrix'):
            # ConjGrad raised an AttributeError here
            raise ValueError('{}: the Jacobian has a part outside the pattern (a global term); it needs '
                             'a linear solver with set_extra_matrix, such as GMRES'.format(type(self).__name__))
        if hasattr(self._LinearSolver, 'set_extra_matrix'):
            self._LinearSolver.set_extra_matrix(extra)
        self._njacobian += 1
        if self._precond_growth <= 0.0:
            self._precond_ready = False

    def _set_preconditioner(self, rebuild: bool = False):
        """ adapts the preconditioner to the current Jacobian; rebuild sets it up anew,
            which for a multigrid one also means new aggregates (an update keeps those of
            the first Jacobian, chosen for a matrix that may have changed much since) """
        precond = self._LinearSolver.Precond()
        if precond is not None:
            rows, cols = self._Problem.pattern()
            precond.set_state(self._state)
            if rebuild:
                precond.build_preconditioner(rows, cols, self._values.numpy(), self._Problem.size())
            else:
                precond.update_preconditioner(rows, cols, self._values.numpy(), self._Problem.size())
            # a solver that traced its loop keeps the tensors of the preconditioner it saw
            # (ConjGrad with its graph loop): assigning it again drops that trace
            self._LinearSolver.set_precond(precond)
            self._nprecond += 1
        self._precond_ready     = True
        self._precond_rebuild   = False
        self._precond_reference = None

    def _solve_linear(self, rhs: tf.Tensor, toll: float, x0: tf.Tensor = None) -> tf.Tensor:
        """ solves J x = rhs to the relative tolerance toll (of ||rhs||), from x0, zero by
            default; the tolerances of the linear solver are given back """
        # a linear solver shared with other solves kept toll 0 and the last toll_rel
        saved = (self._LinearSolver.toll(), self._LinearSolver.toll_rel())
        try:
            return(self._solve_linear_owned(rhs, toll, x0))
        finally:
            self._LinearSolver.set_toll(saved[0])
            self._LinearSolver.set_toll_rel(saved[1])

    def _solve_linear_owned(self, rhs: tf.Tensor, toll: float, x0: tf.Tensor = None) -> tf.Tensor:
        """ the solve of _solve_linear, with the tolerances it sets """
        precond = self._LinearSolver.Precond()
        # below about 100 eps the residual of GMRES stagnates at the round-off (7e-6 in
        # float32, against a tolerance of 1e-6), which looks like a failure of the
        # preconditioner and rebuilt it for nothing
        toll    = max(toll, 100.0 * float(np.finfo(rhs.dtype.as_numpy_dtype).eps))
        # all zero, not a maximum of zero: the maximum of a NaN can depend on the device,
        # and a NaN right-hand side came back as a solution of zeros
        zero    = bool(tf.reduce_all(tf.equal(rhs, 0.0)))
        if zero:
            # the solution of J x = 0 is 0: from a guess that is not zero (a column of the
            # bordered solve started from the last one) the relative target 0 was never
            # met, and the solve ran to maxiter and counted as a failure
            self._linear_history.append(0)
            return(tf.zeros_like(rhs))
        rebuilt = False
        for attempt in range(2):
            fresh = not self._precond_ready
            if fresh:
                # the retry of a failed solve, and a refresh for a growth of the
                # iterations, build the preconditioner anew: an update with the aggregates
                # of an old matrix took 128 GMRES iterations where a new hierarchy took 14
                rebuilt = attempt > 0 or self._precond_rebuild
                self._set_preconditioner(rebuild=rebuilt)
            self._LinearSolver.set_toll(0.0)
            self._LinearSolver.set_toll_rel(toll)
            self._LinearSolver.set_RHS(rhs)
            self._LinearSolver.set_X0(tf.zeros_like(rhs) if x0 is None else x0)
            self._LinearSolver.solve()
            count = self._LinearSolver.niters()
            self._linear_history.append(count)
            if hasattr(self._LinearSolver, 'converged'):
                # GMRES also stops before maxiter, when a restart cycle no longer
                # reduces the residual: with an outdated preconditioner it can stagnate
                # at once (a relative residual of 0.98 after 100 of 500 iterations). A
                # solve that met its tolerance at the last iteration has converged
                failed = not self._LinearSolver.converged()
            else:
                failed = count >= self._LinearSolver.maxiter()
            if not failed:
                break
            if rebuilt or precond is None or (fresh and precond.update_is_build()):
                # without a preconditioner a second solve would be the same one; so it
                # would after a set-up for this matrix whose update is a build (LU,
                # Jacobi): 6 LU factorisations for 3 failed solves, each repeated
                self._nlinear_failed += 1
                break
            # an outdated preconditioner, or one updated with old aggregates, is the
            # first suspect
            self._precond_ready = False
        if failed:
            # the count of a failed solve (maxiter, or a stagnation) is not one of the
            # preconditioner: as the reference it would hide every later growth
            return(tf.identity(self._LinearSolver.X()))
        if x0 is not None or count == 0:
            # a solve from a guess needs fewer iterations for a reason that is not the
            # preconditioner (a column started from the last one may need 1): as the
            # reference it would make every solve from zero look like a growth and
            # rebuild the preconditioner at every iteration. Only solves from zero
            # set and test the reference. A zero right-hand side (returned above) is
            # not one either: 0 iterations, 5 for the batched test of ConjGrad, made
            # every later solve a growth.
            return(tf.identity(self._LinearSolver.X()))
        decades = max(1.0, -np.log10(max(toll, 1.0e-300)))
        # the counts of ConjGrad are multiples of its check_every: 4 and 6 iterations
        # were 5 and 10, a growth, and set the preconditioner up again
        slack   = 2 + (self._LinearSolver.check_every() if hasattr(self._LinearSolver, 'check_every') else 0)
        if self._precond_reference is None:
            self._precond_reference = count
            self._precond_decades   = decades
        elif self._precond_growth > 0.0 and count > self._precond_growth * self._precond_reference * decades / self._precond_decades + slack:
            # with growth 0 _set_jacobian refreshes the preconditioner of each Jacobian:
            # the test here (a threshold of 2 iterations) set it up again at every
            # solve of the same Jacobian (Broyden: 12 set-ups for 2 Jacobians)
            self._precond_ready   = False
            self._precond_rebuild = True
        # a copy: the solver overwrites its variable at the next solve
        return(tf.identity(self._LinearSolver.X()))

    def linear_correction(self, U: tf.Tensor, F: tf.Tensor) -> tf.Tensor:
        """ linear_correction(U,F) returns D, with J(U) D = -F; njacobian(),
            linear_history() and nlinear_failed() are then those of this correction (it
            added to those of the last solve). With F = 0 the linear solver does not run:
            its converged() and niters() are those of its last solve """
        self._linear_history = []
        self._njacobian      = 0
        self._nprecond       = 0
        self._nlinear_failed = 0
        self._set_jacobian(U)
        return(self._solve_linear(-F, self._linear_toll))

    def _line_search(self, U: tf.Tensor, R: tf.Tensor, D: tf.Tensor) -> tuple:
        """ the longest step U + s D, s = 1, 1/2, 1/4..., accepted by the criterion
            of line_search_on; returns (s, U, F(U)), with s = 0 and the inputs when
            there is none. A residual that is not finite (an element turned inside
            out by a step too long) is always refused.
        """
        norm = self._residual_history[-1]
        work = abs(float(tf.reduce_sum(D * R))) if self._line_search_on == 'energy' else 0.0
        s    = 1.0
        for k in range(self._max_halvings + 1):
            Unew    = U + tf.constant(s, dtype=D.dtype) * D
            Rnew    = self._Problem.residual(Unew)
            newnorm = float(tf.norm(Rnew))
            accept  = self._line_search_on == 'none' or newnorm <= (1.0 - 1.0e-4 * s) * norm
            if self._line_search_on == 'energy' and not accept:
                accept = abs(float(tf.reduce_sum(D * Rnew))) <= 0.8 * work
            if np.isfinite(newnorm) and accept:
                self._residual_history.append(newnorm)
                return(s, Unew, Rnew)
            s *= 0.5
        return(0.0, U, R)

    @abstractmethod
    def _iterate(self, U: tf.Tensor, R: tf.Tensor) -> tuple:
        """ one nonlinear iteration from U with residual R; returns the new pair,
            or None when no step can be found """
        pass

    def _start(self):
        """ called at the beginning of every solve """
        pass

    def solve(self, U0: tf.Tensor) -> tf.Tensor:
        """ solve(U0) returns the solution of F(U) = 0 found from the initial guess
            U0; converged() tells whether the tolerances were met """
        try:
            self._converged         = False
            self._niters            = 0
            self._linear_history    = []
            self._njacobian         = 0
            self._nprecond          = 0
            self._nlinear_failed    = 0
            U                       = tf.convert_to_tensor(U0)
            if hasattr(self._Problem, 'dtype') and U.dtype != self._Problem.dtype():
                # a problem that gives its precision: the start in it before the first
                # residual (one whose residual follows that of U, or mixes in float64
                # terms, failed); for the others, that of the first residual below
                U                   = tf.cast(U, self._Problem.dtype())
            R                       = self._Problem.residual(U)
            if U.dtype != R.dtype:
                # the corrections come in the precision of the residual, that of the
                # problem (a float32 start failed at U + s D)
                U                   = tf.cast(U, R.dtype)
            self._residual_history  = [float(tf.norm(R))]
            target                  = max(self._toll, self._toll_rel * self._relative_base())
            self._target            = target
            self._start()
            while np.isfinite(self._residual_history[-1]):
                if self._verbose:
                    print('{} iteration {:3d} residual {:.6e}'.format(
                        type(self).__name__, self._niters, self._residual_history[-1]), flush=True)
                if self._residual_history[-1] <= target:
                    self._converged = True
                    break
                if self._niters >= self._maxiter:
                    break
                step = self._iterate(U, R)
                if step is None:
                    break
                U, R = step
                self._niters += 1
            if self._verbose or not self._converged:
                self.summary()
            return(U)
        except Exception as err:
            print(f"Unexpected {err=}, {type(err)=}")
            raise
        finally:
            # used once: a solve that raised before using it left it to the next one (a
            # target of 1e-7 where it is 1.8e-9)
            self._reference_residual = None
