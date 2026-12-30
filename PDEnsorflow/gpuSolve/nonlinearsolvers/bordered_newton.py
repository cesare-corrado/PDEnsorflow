#!/usr/bin/env python
"""
    BorderedNewton: Newton method for a large system with a few more unknowns and equations.

    H.B. Keller, "The bordering algorithm and path following near singular points of higher
    nullity", SIAM J. Sci. Stat. Comput. 4 (1983).

    Copyright 2022-2023 Cesare Corrado (c.corrado@imperial.ac.uk)
"""
import numpy as np
import tensorflow as tf
from gpuSolve.nonlinearsolvers.newton import Newton


class BorderedNewton(Newton):
    """
    Class BorderedNewton
    The unknowns are U, those of the problem, and a few more, lam (the border), with the
    equations F(U,lam) = 0 of the problem and g(U,lam) = 0 of the border:
        [ J  B ] [dU  ]     [ F ]
        [ G  D ] [dlam] = - [ g ],   B = dF/dlam, G = dg/dU, D = dg/dlam.
    Each iteration solves with J alone: X = -J^-1 F and Y = J^-1 B (one solve for each
    unknown of the border), then the small system (D - G Y) dlam = -g - G X, and
    dU = X - Y dlam. J may be singular in the directions that the border fixes only if
    the solves still converge. The border is an object with
        size(), values(), set_values(lam)     lam, which the problem sees in F
        residual(U)                           g, scaled so that toll_border is absolute
        columns(U), rows(U), diagonal(U)      B (n,k), G (k,n), D (k,k), with the same scale
    Without a border, or with one of size 0, it is the Newton method. It converges when
    ||F|| meets the tolerances of the Newton method and max |g| <= toll_border. The line
    search lowers ||F|| / f + max |g| / h, with f the largest of ||F_0|| and of the force
    B dlam of the correction, and h the largest of max |g_0| and of max |G X|.
    """

    def __init__(self, problem, linear_solver, config: dict = None):
        super().__init__(problem, linear_solver, config)
        # absolute; a problem in float32 needs a larger one (its border residuals stay at
        # the round-off of the sums, 1e-7, and never meet 1e-9)
        self._toll_border : float = 1.0e-9
        # start the solves of the columns Y = J^-1 B from the columns of the last
        # iteration (of this solve or of the last one). J and B change little from one
        # iteration to the next, and less as Newton converges, so the guess is already
        # close; the tolerance stays relative to ||B||, so the accuracy is the same and
        # only the iterations change. Off by default: the iterations, and the rounding of
        # Y, are those of a solve from zero.
        self._warm_columns : bool = False
        self._configure(config)
        self._Border               = None
        self._border_history : list = []
        self._columns : tf.Tensor   = None
        # the last border that was not None, the owner of the columns
        self._last_border           = None

    def set_border(self, border):
        """ set_border(border) assigns the border, None to remove it """
        # the columns of another border were the warm start of the new one; the same
        # border given again (each step of ElasticitySolver, with None in between)
        # keeps them: dropped, the first column of a step took 17 GMRES iterations, not 10
        if border is not None and border is not self._last_border:
            self._columns = None
        if border is not None:
            self._last_border = border
        self._Border  = border

    def Border(self):
        """ Border() returns the border """
        return(self._Border)

    def warm_columns(self) -> bool:
        """ warm_columns() returns True when the columns start from the last ones """
        return(self._warm_columns)

    def set_warm_columns(self, warm: bool):
        """ set_warm_columns(warm) starts the columns from the last ones (True) or from zero """
        self._warm_columns = warm
        self._columns      = None

    def border_history(self) -> list:
        """ border_history() returns max |g| at each iteration of the last solve """
        return(self._border_history)

    def solve(self, U0: tf.Tensor) -> tf.Tensor:
        """ solve(U0) returns U, from the initial guess U0 and the present values of the
            border, which it leaves at their solution """
        if self._Border is None or self._Border.size() == 0:
            self._border_history = []
            return(super().solve(U0))
        # the values of the start, for an error: the border was at a value of an iteration
        # that no U goes with (the caller has none, solve raised)
        start = None
        try:
            border                  = self._Border
            start                   = np.array(border.values(), dtype=np.float64)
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
            lam                     = np.array(border.values(), dtype=np.float64)
            R                       = self._Problem.residual(U)
            if U.dtype != R.dtype:
                # the corrections come in the precision of the residual (a float32 start
                # failed at U + s D)
                U                   = tf.cast(U, R.dtype)
            g                       = np.asarray(border.residual(U), dtype=np.float64)
            self._residual_history  = [float(tf.norm(R))]
            self._border_history    = [float(np.abs(g).max())]
            self._target            = max(self._toll, self._toll_rel * self._relative_base())
            self._start()
            while np.isfinite(self._residual_history[-1]) and np.isfinite(self._border_history[-1]):
                if self._verbose:
                    print('{} iteration {:3d} residual {:.6e} border {:.3e}'.format(
                        type(self).__name__, self._niters, self._residual_history[-1], self._border_history[-1]), flush=True)
                if self._residual_history[-1] <= self._target and self._border_history[-1] <= self._toll_border:
                    self._converged = True
                    break
                if self._niters >= self._maxiter:
                    break
                step = self._bordered_step(U, R, lam, g)
                if step is None:
                    # the columns of a refused step were those of a state that is gone
                    self._columns = None
                    break
                U, R, lam, g = step
                self._niters += 1
            if self._verbose or not self._converged:
                self.summary()
            return(U)
        except BaseException as err:
            self._columns = None
            if start is not None:
                self._Border.set_values(start)
            if isinstance(err, Exception):
                print(f"Unexpected {err=}, {type(err)=}")
            raise
        finally:
            # used once: a solve that raised before using it left it to the next one
            self._reference_residual = None

    def _linear_tolerance(self) -> float:
        """ the tolerance of the next linear solve: with adaptive_toll, that of Eisenstat
            and Walker on the distance to convergence of the field and of the border,
            max(||F|| / target, |g| / toll_border). On ||F|| alone a field in balance with
            a border that had not converged divided by zero, and a residual that grew in
            the first step kept the columns at 0.1 for the whole solve (11 Newton
            iterations instead of 4) """
        if not self._adaptive_toll:
            return(self._linear_toll)
        if len(self._border_history) != len(self._residual_history):
            # no border (none, or of size 0): the solve is that of Newton
            return(super()._linear_tolerance())
        tiny     = np.finfo(np.float64).tiny
        distance = [max(r / max(self._target, tiny), b / max(self._toll_border, tiny))
                    for r, b in zip(self._residual_history, self._border_history)]
        return(self._forcing(distance, 1.0))

    def _bordered_step(self, U: tf.Tensor, R: tf.Tensor, lam: np.ndarray, g: np.ndarray) -> tuple:
        """ one iteration: the correction, then the longest step that lowers the merit """
        border = self._Border
        self._set_jacobian(U)
        toll   = self._linear_tolerance()
        # the columns and the correction in the dtype of the unknowns: in float64 a
        # float32 problem met them in its solves and in U + s dU (the border's own small
        # system stays in float64)
        dtype  = R.dtype.as_numpy_dtype
        B      = tf.convert_to_tensor(np.asarray(border.columns(U), dtype=dtype))
        G      = np.asarray(border.rows(U), dtype=np.float64)
        D      = np.asarray(border.diagonal(U), dtype=np.float64)
        X      = self._solve_linear(-R, toll)
        # the columns to the tolerance of the correction: Y enters the correction as X
        # does, and an inexact Newton step stays one with both inexact (with a fixed
        # tolerance, toll is linear_toll)
        warm   = self._warm_columns and self._columns is not None and self._columns.shape == B.shape
        # a column waiting for a set-up of the preconditioner (the solve of X found a
        # growth) starts from zero: from a guess it set no reference, and the next one
        # came from the solve of X of the next Jacobian, with the old preconditioner (19
        # iterations where the new one needs 1: no more set-ups, 2.9 times the iterations)
        Y      = tf.concat([self._solve_linear(B[:, j:j + 1], toll,
                                               self._columns[:, j:j + 1] if warm and self._precond_ready else None)
                            for j in range(B.shape[1])], axis=1)
        if self._warm_columns:
            self._columns = Y
        Xn, Yn = X.numpy(), Y.numpy()
        dlam   = np.linalg.solve(D - G @ Yn, -g - G @ Xn[:, 0])
        dU     = tf.constant((Xn - Yn @ dlam[:, None]).astype(dtype))
        # forces against those that the change of the border makes, and border residuals
        # against the change that X, the correction with the border fixed, makes: a residual
        # of zero (a solid in balance, a volume that has not changed yet) gives no scale
        force  = float(tf.norm(tf.linalg.matmul(B, tf.constant(dlam[:, None].astype(dtype)))))
        change = float(np.abs(G @ Xn[:, 0]).max())
        if self._niters == 0 and self._toll == 0.0:
            # a field in balance at the start (toll 0): toll_rel of a zero norm, or of one
            # of round-off (1e-14), was a target below round-off, never met; the forces of
            # the first change of the border are the scale too. With toll > 0 (the
            # default) the target stays as it was
            self._target = max(self._target, self._toll_rel * force)
        # never 0 (toll_border 0, a border in balance that the step does not change: 0/0,
        # and every trial step was refused)
        tiny   = np.finfo(np.float64).tiny
        scale  = (max(self._residual_history[-1], force, self._target, tiny), max(self._border_history[-1], change, self._toll_border, tiny))
        merit  = self._residual_history[-1] / scale[0] + self._border_history[-1] / scale[1]
        s      = 1.0
        try:
            for _ in range(self._max_halvings + 1):
                border.set_values(lam + s * dlam)
                Unew  = U + tf.constant(s, dtype=dU.dtype) * dU
                Rnew  = self._Problem.residual(Unew)
                gnew  = np.asarray(border.residual(Unew), dtype=np.float64)
                norm  = float(tf.norm(Rnew))
                gmax  = float(np.abs(gnew).max())
                value = norm / scale[0] + gmax / scale[1]
                if np.isfinite(value) and (self._line_search_on == 'none' or value <= (1.0 - 1.0e-4 * s) * merit):
                    self._residual_history.append(norm)
                    self._border_history.append(gmax)
                    return(Unew, Rnew, lam + s * dlam, gnew)
                s *= 0.5
        except BaseException:
            # an error (an interruption) left the border at a trial value
            border.set_values(lam)
            raise
        border.set_values(lam)
        return(None)
