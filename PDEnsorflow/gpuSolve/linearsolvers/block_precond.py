#!/usr/bin/env python
"""
    BlockPrecond: block triangular preconditioner of a saddle-point matrix.

    M.F. Murphy, G.H. Golub, A.J. Wathen, "A note on preconditioning for
    indefinite linear systems", SIAM J. Sci. Comput. 21 (2000).

    Copyright 2022-2023 Cesare Corrado (c.corrado@imperial.ac.uk)
"""
import numpy as np
import scipy.sparse as sp
import tensorflow as tf
from tensorflow.python.ops.linalg.sparse.sparse_csr_matrix_ops import CSRSparseMatrix
from gpuSolve.linearsolvers.abstract_precond import AbstractPrecond


class BlockPrecond(AbstractPrecond):
    """
    Class BlockPrecond
    The matrix of a mixed problem, with the displacement or the velocity first
    and the pressure last, is
            [ A  B ]
            [ C  D ]
    and D is zero or small. This class solves with the upper triangle of its
    block factorisation:
            p = S^-1 r_p,   u = A^-1 (r_u - B p),   S = D - C A^-1 B
    With the exact A^-1 and S^-1 GMRES needs two iterations. Here `primal` is a
    preconditioner of A, e.g. AMGPrecond, and `schur` one of S, e.g. MassSchur
    for a solid and PCDSchur for a flow. S is never formed.
    The matrix is not symmetric: use it with GMRES.
    """

    def __init__(self, split: int, primal: AbstractPrecond, schur: AbstractPrecond, config: dict = None):
        self._dtype : tf.DType            = tf.float64
        # the diagonal of A is multiplied by 1 + shift for its preconditioner, which needs
        # it when A alone is singular although the whole matrix is not (see ElasticitySolver)
        self._shift : float               = 0.0
        if config is not None:
            for attribute in self.__dict__.keys():
                if attribute[1:] in config.keys():
                    setattr(self, attribute, config[attribute[1:]])
        # number of unknowns of the first field
        self._split : int                 = split
        self._Primal : AbstractPrecond    = primal
        self._Schur : AbstractPrecond     = schur
        self._B                           = None

    def Primal(self) -> AbstractPrecond:
        """ Primal() returns the preconditioner of A """
        return(self._Primal)

    def Schur(self) -> AbstractPrecond:
        """ Schur() returns the preconditioner of the Schur complement """
        return(self._Schur)

    def set_state(self, U: tf.Tensor):
        """ set_state(U): passes the solution on to the two preconditioners """
        self._Primal.set_state(U)
        self._Schur.set_state(U)

    def _setup(self, I: np.ndarray, J: np.ndarray, V: np.ndarray, msize: int, method: str):
        self._count_setup()
        # entries that cannot be split (of different lengths) raised before the parts were
        # set up: the old preconditioner stayed, ready
        self._B = None
        I, J, V = np.asarray(I), np.asarray(J), np.asarray(V)
        n       = self._split
        top     = I < n
        left    = J < n
        A       = np.logical_and(top, left)
        B       = np.logical_and(top, ~left)
        D       = np.logical_and(~top, ~left)
        try:
            getattr(self._Primal, method)(I[A], J[A], np.where(I[A] == J[A], 1.0 + self._shift, 1.0) * V[A], n)
            getattr(self._Schur, method)(I[D] - n, J[D] - n, V[D], msize - n)
            # CSR order, whatever the order of the entries received
            M       = sp.csr_matrix((V[B], (I[B], J[B] - n)), shape=(n, msize - n)).tocoo()
            self._B = CSRSparseMatrix(tf.sparse.SparseTensor(np.stack([M.row, M.col], axis=1).astype(np.int64),
                                                             tf.constant(M.data, dtype=self._dtype), M.shape))._matrix
        except BaseException:
            # half set up (the inverse of A of the new matrix, the Schur part and B of the
            # old one) it applied with no word: 0.225 from either
            self._B = None
            raise

    def ready(self) -> bool:
        """ ready() returns False when the last set-up failed (or none was made) """
        return(self._B is not None and self._Primal.ready() and self._Schur.ready())

    def build_preconditioner(self, I: np.ndarray, J: np.ndarray, V: np.ndarray, msize: int):
        """ build_preconditioner(I,J,V,msize): sets up the two preconditioners from
            the blocks of the matrix in sparse coo form """
        self._setup(I, J, V, msize, 'build_preconditioner')

    def update_preconditioner(self, I: np.ndarray, J: np.ndarray, V: np.ndarray, msize: int):
        """ update_preconditioner(I,J,V,msize): adapts them to new values """
        self._setup(I, J, V, msize, 'update_preconditioner')

    def update_is_build(self) -> bool:
        """ update_is_build() returns True when both preconditioners build again """
        return(self._Primal.update_is_build() and self._Schur.update_is_build())

    def solve_precond_system(self, residual: tf.constant) -> tf.constant:
        """ solve_precond_system(residual): the block triangular solve """
        if self._B is None:
            raise RuntimeError('BlockPrecond: not set up (the last set-up failed, or none was made)')
        r = tf.cast(residual, self._dtype)
        p = self._Schur.solve_precond_system(r[self._split:])
        u = self._Primal.solve_precond_system(r[:self._split] - tf.raw_ops.SparseMatrixMatMul(a=self._B, b=p))
        return(tf.cast(tf.concat([u, p], axis=0), residual.dtype))
