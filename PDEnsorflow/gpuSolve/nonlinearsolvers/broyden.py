#!/usr/bin/env python
"""
    Broyden: limited-memory Broyden method ("good" update).

    C.G. Broyden, "A class of methods for solving nonlinear simultaneous
    equations", Math. Comp. 19 (1965). C.T. Kelley, "Iterative methods for linear
    and nonlinear equations", SIAM (1995), chapter 7.

    Copyright 2022-2023 Cesare Corrado (c.corrado@imperial.ac.uk)
"""
import tensorflow as tf
from gpuSolve.nonlinearsolvers.abstract_nonlinear import AbstractNonlinearSolver


class Broyden(AbstractNonlinearSolver):
    """
    Class Broyden
    This class assembles the Jacobian at the first iteration only. After every
    step it corrects the INVERSE of that Jacobian with a term of rank one, so that
    it maps the last change of the residual to the last change of the solution:

        H <- H + (s - H y) s^T H / (s^T H y),   s = change of U, y = change of F

    One iteration costs one residual and one linear solve with the first matrix
    and its preconditioner. The convergence is superlinear: more iterations than
    Newton, each of them cheaper. The Jacobian is assembled again when the memory
    is full or when the line search finds no step.
    """

    def __init__(self, problem, linear_solver, config: dict = None):
        super().__init__(problem, linear_solver, config)
        self._maxiter  = 100
        # number of corrections kept, two vectors each
        self._memory : int = 20
        self._configure(config)
        self._pairs : list = None
        self._D            = None

    def _start(self):
        self._pairs = None

    def _restart(self, U: tf.Tensor, R: tf.Tensor):
        """ new Jacobian at U, no correction, and the first direction """
        self._set_jacobian(U)
        self._pairs = []
        self._D     = -self._solve_linear(R, self._linear_toll)

    def _apply_inverse(self, V: tf.Tensor) -> tf.Tensor:
        """ H V with the corrections stored so far """
        W = self._solve_linear(V, self._linear_toll)
        for a, s in self._pairs:
            W = W + a * tf.reduce_sum(s * W)
        return(W)

    def _iterate(self, U: tf.Tensor, R: tf.Tensor) -> tuple:
        if self._pairs is None or len(self._pairs) >= self._memory:
            self._restart(U, R)
        s, Unew, Rnew = self._line_search(U, R, self._D)
        if s == 0.0 and len(self._pairs) > 0:
            # the corrected inverse gives no descent: start again from here
            self._restart(U, R)
            s, Unew, Rnew = self._line_search(U, R, self._D)
        if s == 0.0:
            return(None)
        if self._residual_history[-1] <= self._target:
            # converged: the next direction is not needed
            return(Unew, Rnew)
        S     = tf.constant(s, dtype=R.dtype) * self._D
        W     = self._apply_inverse(Rnew)
        # H y = H F(new) - H F(old), and H F(old) is minus the last direction
        Hy    = W + self._D
        scale = float(tf.reduce_sum(S * Hy))
        if abs(scale) <= 1.0e-14 * float(tf.norm(S) * tf.norm(Hy)):
            self._pairs = None
            return(Unew, Rnew)
        a       = (S - Hy) / tf.constant(scale, dtype=R.dtype)
        self._pairs.append((a, S))
        self._D = -(W + a * tf.reduce_sum(S * W))
        return(Unew, Rnew)
