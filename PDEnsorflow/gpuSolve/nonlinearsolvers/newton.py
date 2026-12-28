#!/usr/bin/env python
"""
    Newton: Newton method with line search and inexact linear solves.

    S.C. Eisenstat, H.F. Walker, "Choosing the forcing terms in an inexact
    Newton method", SIAM J. Sci. Comput. 17 (1996).

    Copyright 2022-2023 Cesare Corrado (c.corrado@imperial.ac.uk)
"""
import numpy as np
import tensorflow as tf
from gpuSolve.nonlinearsolvers.abstract_nonlinear import AbstractNonlinearSolver


class Newton(AbstractNonlinearSolver):
    """
    Class Newton
    This class solves J(U) D = -F(U), U <- U + s D, with the Jacobian assembled at
    every iteration: the convergence is quadratic near the solution.
    """

    def __init__(self, problem, linear_solver, config: dict = None):
        super().__init__(problem, linear_solver, config)
        # True relaxes the linear solves far from the solution, where an accurate
        # correction is wasted (second choice of Eisenstat and Walker);
        # linear_toll is then the smallest tolerance used
        self._adaptive_toll : bool = False
        # largest tolerance of a linear solve in that case
        self._max_linear_toll : float = 0.1
        self._configure(config)
        self._eta : float = None

    def _start(self):
        self._eta = None

    def _linear_tolerance(self) -> float:
        """ the tolerance of the next linear solve """
        if not self._adaptive_toll:
            return(self._linear_toll)
        return(self._forcing(self._residual_history, self._target))

    def _forcing(self, history: list, target: float) -> float:
        """ the tolerance of Eisenstat and Walker (choice 2) from the norms of the
            residual and the target of the method """
        if history[-1] <= 0.0:
            # a residual of exactly zero (a solid at rest, under no load): no scale
            self._eta = self._linear_toll
            return(self._eta)
        if self._eta is None:
            eta = self._max_linear_toll
        else:
            eta = 0.9 * (history[-1] / max(history[-2], np.finfo(np.float64).tiny))**2
            if 0.9 * self._eta**2 > 0.1:
                eta = max(eta, 0.9 * self._eta**2)
        # no more accurate than what the last iteration needs
        eta       = max(eta, 0.5 * target / history[-1])
        self._eta = min(max(eta, self._linear_toll), self._max_linear_toll)
        return(self._eta)

    def _iterate(self, U: tf.Tensor, R: tf.Tensor) -> tuple:
        self._set_jacobian(U)
        D          = self._solve_linear(-R, self._linear_tolerance())
        s, U, R    = self._line_search(U, R, D)
        return(None if s == 0.0 else (U, R))
