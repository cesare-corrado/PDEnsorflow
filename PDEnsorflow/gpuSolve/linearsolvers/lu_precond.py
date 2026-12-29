#!/usr/bin/env python
"""
    LUPrecond: exact sparse LU factorisation used as a preconditioner.

    Copyright 2022-2023 Cesare Corrado (c.corrado@imperial.ac.uk)
"""
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
import tensorflow as tf
from gpuSolve.linearsolvers.abstract_precond import AbstractPrecond


class LUPrecond(AbstractPrecond):
    """
    Class LUPrecond
    This class factorises the matrix with SuperLU (SciPy) and solves with the
    two triangular factors. Both steps run on the HOST: TensorFlow has no sparse
    factorisation and no sparse triangular solve for the GPU.

    GMRES preconditioned with the factors of its own matrix converges in one
    iteration, whatever the matrix (non-symmetric, saddle point). It is the
    robust choice for small and 2D problems, and the reference for the other
    preconditioners; the fill-in of the factors makes it too expensive for large
    3D ones. The factors of an earlier matrix stay a good preconditioner for the
    next Newton iterations.

    An INCOMPLETE factorisation is not offered: even with exact triangular
    solves, ILU(0) needs only 1.2 to 2.4 times fewer iterations than the Jacobi
    preconditioner on diffusion and elasticity, where AMGPrecond needs 10 to 100
    times fewer.
    """

    def __init__(self, config: dict = None):
        # ordering of the columns that limits the fill-in, see scipy splu
        self._ordering : str = 'COLAMD'
        # True keeps the pivots on the diagonal unless they are smaller than pivot
        # times the largest entry of their column, with an ordering for a matrix
        # whose pattern is symmetric (the one of any Galerkin matrix). On the steady
        # flow around a profile, 74,000 unknowns: 0.9 s against 7.5 s, and 3.6 times
        # less fill-in. The factors are less accurate (relative residual 6e-10
        # against 8e-12), which an iteration of GMRES corrects. A larger pivot is
        # dangerous: with 0.01 the same matrix takes longer than with COLAMD
        self._symmetric_pattern : bool = False
        self._pivot : float  = 1.0e-6
        if config is not None:
            for attribute in self.__dict__.keys():
                if attribute[1:] in config.keys():
                    setattr(self, attribute, config[attribute[1:]])
        self._factors        = None

    def ready(self) -> bool:
        """ ready() returns False with no factors (none yet, or the last set-up failed) """
        return(self._factors is not None)

    def build_preconditioner(self, I: np.ndarray, J: np.ndarray, V: np.ndarray, msize: int):
        """ build_preconditioner(I,J,V,msize): factorises the matrix in sparse coo
            form; raises RuntimeError when it is singular """
        # a singular matrix raises (and a matrix that cannot be built): the factors of
        # the last one stayed and solved with it
        self._count_setup()
        self._factors = None
        A = sp.csc_matrix((np.asarray(V, dtype=np.float64), (I, J)), shape=(msize, msize))
        if self._symmetric_pattern:
            self._factors = spla.splu(A, permc_spec='MMD_AT_PLUS_A', diag_pivot_thresh=self._pivot,
                                      options={'SymmetricMode': True})
        else:
            self._factors = spla.splu(A, permc_spec=self._ordering)

    def fill(self) -> int:
        """ fill() returns the number of entries of the two factors """
        return(int(self._factors.nnz))

    def solve_precond_system(self, residual: tf.constant) -> tf.constant:
        """ solve_precond_system(residual) solves A z = residual with the factors """
        if tf.executing_eagerly():
            return(tf.constant(self._solve_host(residual), dtype=residual.dtype))
        # inside a graph, such as the compiled loop of ConjGrad
        z = tf.numpy_function(self._solve_host, [residual], tf.float64, stateful=True)
        return(tf.cast(tf.ensure_shape(z, residual.shape), residual.dtype))

    def _solve_host(self, residual: np.ndarray) -> np.ndarray:
        if self._factors is None:
            raise RuntimeError('LUPrecond: no factors (the last build failed, or none was made)')
        return(self._factors.solve(np.asarray(residual, dtype=np.float64)))
