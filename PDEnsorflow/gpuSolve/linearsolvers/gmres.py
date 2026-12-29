#!/usr/bin/env python
"""
    GMRES: restarted generalised minimal residual solver (TensorFlow backend)
    for general square systems, including the non-symmetric and the indefinite
    ones that ConjGrad cannot solve (the Jacobian of a nonlinear problem, a
    convection term, a velocity-pressure saddle point).

    Y. Saad, M.H. Schultz, "GMRES: a generalized minimal residual algorithm for
    solving nonsymmetric linear systems", SIAM J. Sci. Stat. Comput. 7 (1986).
    Flexible variant: Y. Saad, "A flexible inner-outer preconditioned GMRES
    algorithm", SIAM J. Sci. Comput. 14 (1993).

    Copyright 2022-2023 Cesare Corrado (c.corrado@imperial.ac.uk)
"""
from time import time
import numpy as np
import tensorflow as tf
from tensorflow.python.ops.linalg.sparse.sparse_csr_matrix_ops import CSRSparseMatrix
from gpuSolve.linearsolvers.abstract_precond import AbstractPrecond


class GMRES:
    """
    Class GMRES
    This class defines the restarted GMRES solver, with the same interface as
    ConjGrad, for matrices that are not symmetric positive definite.

    The preconditioner is applied on the RIGHT, A M^-1 (M x) = b, so the norm
    that the method minimises and tests is the one of the true residual b - A x.
    ConjGrad tests the preconditioned residual instead: the same tolerance does
    not mean the same accuracy in the two solvers.
    """

    # rows of the Krylov basis gathered in one closed block, see _cycle
    _BLOCK_ROWS = 8
    # a restart cycle that lowers the residual by less than this fraction has
    # stagnated (rounding floor, singular system, or a restart too short)
    _MIN_REDUCTION = 1.0e-3

    def __init__(self, config: dict = None):
        # maximum number of iterations, summed over the restart cycles
        self._maxiter : int      = 500
        # size of the Krylov basis before a restart. The memory is
        # restart * (number of unknowns), twice that for the flexible variant.
        self._restart : int      = 50
        # absolute and relative tolerance on ||b - A x||; the solver stops when
        # either is met. The relative one is scaled by ||b|| and is disabled by
        # 0.0, the same convention as ConjGrad.
        self._toll : float       = 1.e-5
        self._toll_rel : float   = 0.0
        # flexible GMRES: keeps the preconditioned basis, which allows a
        # preconditioner that changes between iterations (one that contains an
        # iterative solver). Off by default because it doubles the memory.
        self._flexible : bool    = False
        self._verbose : bool     = False
        # iterations between two GPU->CPU transfers of the projection
        # coefficients. The small least-squares problem is solved on the host,
        # and reading it at every iteration would drain the GPU queue each time.
        # The iterations after convergence inside one block are discarded.
        self._check_every : int  = 5
        self._Precond : AbstractPrecond = None

        if config is not None:
            for attribute in self.__dict__.keys():
                if attribute[1:] in config.keys():
                    setattr(self, attribute, config[attribute[1:]])
            if 'precond' in config.keys():
                self._Precond = config['precond']

        self._A : tf.sparse.SparseTensor = None
        self._A_csr                      = None
        # a second matrix in the products, not in the preconditioner; None without one
        self._extra_csr                  = None
        self._RHS : tf.Variable          = None
        self._X : tf.Variable            = None
        self._niters : int               = 0
        self._residual : float           = 1.e32
        self._converged : bool           = False
        self._residual_history : list    = []

    # ---- setters ------------------------------------------------------------
    def set_precond(self, prcnd: AbstractPrecond):
        """ set_precond(prcnd) assigns the preconditioner prcnd """
        self._Precond = prcnd

    def set_maxiter(self, maxit: int):
        """ set_maxiter(maxit) sets the maximum number of iterations, summed over the restarts """
        self._maxiter = maxit

    def set_restart(self, restart: int):
        """ set_restart(restart) sets the size of the Krylov basis before a restart """
        self._restart = restart

    def set_toll(self, toll: float):
        """ set_toll(toll) sets the absolute tolerance on ||b - A x|| """
        self._toll = toll

    def set_toll_rel(self, tollrel: float):
        """ set_toll_rel(tollrel) sets the tolerance on ||b - A x|| / ||b||; 0.0 disables the test """
        self._toll_rel = tollrel

    def set_flexible(self, flexible: bool):
        """ set_flexible(flexible) allows a preconditioner that changes between iterations """
        self._flexible = flexible

    def set_matrix(self, Amat):
        """ set_matrix(Amat) assigns the matrix of the linear system: a
            tf.sparse.SparseTensor (COO), a CSRSparseMatrix, or the raw CSR
            variant tensor, as in ConjGrad.
        """
        # a second matrix belongs to the system it came with: kept, it was added to the
        # next one (a residual of 0.5 against the new matrix). Give it again after this
        self._extra_csr = None
        # a conversion that raises (no memory) kept the old matrix for the next solve
        self._A, self._A_csr = None, None
        if isinstance(Amat, tf.sparse.SparseTensor):
            # an unordered COO makes an ill-formed CSR on the GPU
            Amat        = tf.sparse.reorder(Amat)
            self._A     = Amat
            self._A_csr = CSRSparseMatrix(Amat)._matrix
        elif isinstance(Amat, CSRSparseMatrix):
            self._A     = None
            self._A_csr = Amat._matrix
        else:
            self._A     = None
            self._A_csr = Amat

    def set_extra_matrix(self, extra: tf.sparse.SparseTensor):
        """ set_extra_matrix(extra) adds a second sparse matrix to the one of the system, in
            the products and not in the preconditioner: e.g. a derivative that has not the
            pattern of the first. None removes it. """
        # a conversion that raises kept the old one
        self._extra_csr = None
        self._extra_csr = None if extra is None else CSRSparseMatrix(tf.sparse.reorder(extra))._matrix

    def set_RHS(self, RHS: tf.constant):
        """ set_RHS(RHS) assigns the right-hand side of the linear problem """
        self._RHS = self._store(self._RHS, RHS)

    def set_X0(self, X0: tf.Variable):
        """ set_X0(X0) assigns the initial guess """
        self._X = self._store(self._X, X0)

    @staticmethod
    def _store(variable: tf.Variable, value) -> tf.Variable:
        """ assigns value to variable, or creates the variable when there is none
            or when the size or the precision of the problem has changed """
        value = tf.convert_to_tensor(value)
        if variable is None or variable.dtype != value.dtype or variable.shape != value.shape:
            return(tf.Variable(value, trainable=False))
        variable.assign(value)
        return(variable)

    # ---- accessors ----------------------------------------------------------
    def Precond(self) -> AbstractPrecond:
        """ Precond() returns the preconditioner object """
        return(self._Precond)

    def maxiter(self) -> int:
        """ maxiter() returns the maximum number of iterations """
        return(self._maxiter)

    def restart(self) -> int:
        """ restart() returns the size of the Krylov basis before a restart """
        return(self._restart)

    def toll(self) -> float:
        """ toll() returns the absolute tolerance on the residual """
        return(self._toll)

    def toll_rel(self) -> float:
        """ toll_rel() returns the relative tolerance on the residual """
        return(self._toll_rel)

    def flexible(self) -> bool:
        """ flexible() returns True when the flexible variant is active """
        return(self._flexible)

    def matrix(self) -> tf.sparse.SparseTensor:
        """ matrix() returns the matrix, when it was assigned as a SparseTensor """
        return(self._A)

    def RHS(self) -> tf.Variable:
        """ RHS() returns the right-hand side of the linear problem """
        return(self._RHS)

    def X(self) -> tf.Variable:
        """ X() returns the solution/initial value """
        return(self._X)

    def verbose(self) -> bool:
        """ verbose() returns the verbosity flag """
        return(self._verbose)

    def niters(self) -> int:
        """ niters() returns the number of iterations of the last solve """
        return(self._niters)

    def residual(self) -> float:
        """ residual() returns ||b - A x|| after the last solve, recomputed from x """
        return(self._residual)

    def converged(self) -> bool:
        """ converged() returns True if the last solve met one of the tolerances """
        return(self._converged)

    def residual_history(self) -> list:
        """ residual_history() returns the residual norm at the start and after
            every iteration of the last solve, as estimated by the method """
        return(self._residual_history)

    def summary(self):
        """ summary() prints info on the solver convergence """
        if self._converged:
            tf.print('GMRES converged in {} iterations (residual: {:4.3e})'.format(self._niters, self._residual))
        else:
            tf.print('WARNING: GMRES not converged after {} iterations (residual: {:4.3e})'.format(
                self._niters, self._residual))

    # ---- solver -------------------------------------------------------------
    def _spmv(self, v: tf.Tensor) -> tf.Tensor:
        """ product of the matrix by the column vector v """
        Av = tf.raw_ops.SparseMatrixMatMul(a=self._A_csr, b=v)
        if self._extra_csr is None:
            return(Av)
        return(Av + tf.raw_ops.SparseMatrixMatMul(a=self._extra_csr, b=v))

    def _precondition(self, v: tf.Tensor) -> tf.Tensor:
        """ M^-1 v, or v without a preconditioner """
        if self._Precond is None:
            return(v)
        return(self._Precond.solve_precond_system(v))

    @staticmethod
    def _project(blocks: list, w: tf.Tensor) -> tuple:
        """ one classical Gram-Schmidt pass of w against the rows of blocks;
            returns the orthogonalised vector and the coefficients """
        coeffs = [tf.linalg.matmul(Q, w) for Q in blocks]
        for Q, h in zip(blocks, coeffs):
            w = w - tf.linalg.matmul(Q, h, transpose_a=True)
        return(w, tf.concat(coeffs, axis=0))

    def _cycle(self, r: tf.Tensor, beta: float, target: float, ncols: int) -> tuple:
        """ one restart cycle from the residual r of norm beta, of at most ncols
            iterations; returns the correction of x and the number of iterations
            it uses (0 when no correction could be computed)
        """
        eps = np.finfo(r.dtype.as_numpy_dtype).eps
        # The basis is stored by ROWS. A new vector is then a contiguous copy;
        # stored by columns, every copy interleaves the vectors and one
        # iteration on 1M unknowns costs 13.4 ms instead of 3.9 ms (float64,
        # RTX A2000). Every _BLOCK_ROWS vectors the open rows are closed in a
        # block that is never copied again: the basis is held only once in
        # memory, where one growing matrix would need a second copy.
        # Two classical Gram-Schmidt passes are always made: they keep the basis
        # orthogonal to rounding, as modified Gram-Schmidt does not, with a few
        # matrix products instead of one GPU launch per basis vector.
        v       = r / tf.constant(beta, dtype=r.dtype)
        closed  = []
        tail    = [tf.reshape(v, (1, -1))]
        Zrows   = []
        # the least-squares problem is at most restart x restart: it is solved
        # on the host, in float64 whatever the precision of the system
        R       = np.zeros(shape=(ncols + 1, ncols), dtype=np.float64)
        g       = np.zeros(shape=(ncols + 1,), dtype=np.float64)
        rot     = np.zeros(shape=(ncols, 2), dtype=np.float64)
        g[0]    = beta
        pending = []
        k       = 0
        stop    = False
        for j in range(ncols):
            z = self._precondition(v)
            if self._flexible:
                Zrows.append(tf.reshape(z, (1, -1)))
            w      = self._spmv(z)
            Q      = tail[0] if len(tail) == 1 else tf.concat(tail, axis=0)
            blocks = closed + [Q]
            w, h   = self._project(blocks, w)
            w, c   = self._project(blocks, w)
            wnorm  = tf.norm(w)
            # safe division: an exactly zero w means that the solution is in the
            # current space, and the host finds it when it reads this column
            v      = tf.math.divide_no_nan(w, wnorm)
            if len(tail) == self._BLOCK_ROWS:
                closed = blocks
                tail   = []
            tail.append(tf.reshape(v, (1, -1)))
            pending.append(tf.concat([tf.reshape(h + c, (-1,)), [wnorm]], axis=0))

            if (j + 1) % max(self._check_every, 1) != 0 and (j + 1) != ncols:
                continue
            columns = tf.concat(pending, axis=0).numpy().astype(np.float64)
            pending = []
            while columns.shape[0] > 0 and not stop:
                col     = columns[:k + 2].copy()
                columns = columns[k + 2:]
                if not np.all(np.isfinite(col)):
                    # overflow, or a NaN from the matrix or the preconditioner:
                    # the iterations before this one are still valid
                    stop = True
                    break
                scale = np.linalg.norm(col)
                for i in range(k):
                    cs, sn   = rot[i]
                    col[i], col[i + 1] = cs * col[i] + sn * col[i + 1], -sn * col[i] + cs * col[i + 1]
                breakdown = col[k + 1] <= 10.0 * eps * scale
                diag      = np.hypot(col[k], col[k + 1])
                if diag <= 10.0 * eps * scale:
                    # singular matrix: this column adds nothing to the space
                    stop = True
                    break
                rot[k]       = (col[k] / diag, col[k + 1] / diag)
                R[:k, k]     = col[:k]
                R[k, k]      = diag
                g[k + 1]     = -rot[k, 1] * g[k]
                g[k]         = rot[k, 0] * g[k]
                k           += 1
                self._residual_history.append(abs(g[k]))
                stop = breakdown or abs(g[k]) <= target
            if stop:
                break
        if k == 0:
            return(None, 0)
        # least squares with the singular values at rounding level cut off, not a
        # triangular solve: for a singular matrix the triangular factor has one
        # of them (1e-17 of the largest in float64) while all its diagonal
        # entries look normal, and back substitution gives a y of norm 1e15
        # that destroys an otherwise good correction.
        y = np.linalg.lstsq(R[:k, :k], g[:k], rcond=k * eps)[0]
        y = tf.constant(y[:, np.newaxis], dtype=r.dtype)
        if self._flexible:
            return(tf.linalg.matmul(tf.concat(Zrows[:k], axis=0), y, transpose_a=True), k)
        # the combination is summed block by block, so the basis is not copied
        dX    = tf.zeros_like(r)
        first = 0
        for Q in closed + tail:
            if first >= k:
                break
            nrows = min(int(Q.shape[0]), k - first)
            dX    = dX + tf.linalg.matmul(Q[:nrows], y[first:first + nrows], transpose_a=True)
            first = first + nrows
        return(self._precondition(dX), k)

    def solve(self):
        """
        solve()
        solves the linear system using restarted GMRES
        """
        # a solve that raises is not converged (converged() was that of the last one)
        self._converged = False
        if self._A_csr is None:
            raise RuntimeError('GMRES: no matrix; call set_matrix' )
        if self._Precond is not None and not getattr(self._Precond, 'ready', lambda: True)():
            # the graph loop of ConjGrad keeps the tensors of the preconditioner it traced:
            # after a set-up that failed it solved with the old one and converged
            raise RuntimeError('GMRES: the preconditioner is not set up (the last set-up failed)')
        try:
            t0      = time()
            target  = max(self._toll, self._toll_rel * float(tf.norm(self._RHS)))
            r       = self._RHS - self._spmv(self._X)
            beta    = float(tf.norm(r))
            self._niters           = 0
            self._residual_history = [beta]
            if self._verbose:
                tf.print('initial residual: {:4.3e}'.format(beta))
            while np.isfinite(beta) and beta > target and self._niters < self._maxiter:
                ncols = min(self._restart, self._maxiter - self._niters)
                dX, k = self._cycle(r, beta, target, ncols)
                if k == 0:
                    break
                self._niters += k
                Xnew    = self._X + dX
                # the residual is recomputed from the solution at every restart:
                # the one estimated inside the cycle drifts from it in float32
                rnew    = self._RHS - self._spmv(Xnew)
                betanew = float(tf.norm(rnew))
                if not betanew < beta:
                    # rounding floor: the correction does not help, keep x
                    break
                self._X.assign(Xnew)
                stagnated = betanew > (1.0 - self._MIN_REDUCTION) * beta
                r, beta   = rnew, betanew
                if stagnated:
                    break
            self._residual  = beta
            self._converged = bool(np.isfinite(beta) and beta <= target)
            if self._verbose:
                print('done in {:3.2f} s'.format(time() - t0), flush=True)
            if self._verbose or not self._converged:
                self.summary()

        except Exception as err:
            print(f"Unexpected {err=}, {type(err)=}")
            raise
