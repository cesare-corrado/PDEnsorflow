#!/usr/bin/env python
"""
    Tier-1 unit test for gpuSolve.linearsolvers.GMRES.

    The reference is always independent of the solver: a direct solution
    (SciPy), or the minimum of the residual over the Krylov space computed
    densely with NumPy, which is the property that defines GMRES.

    Copyright 2022-2023 Cesare Corrado (c.corrado@imperial.ac.uk)
"""
import os
os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '2')

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
import tensorflow as tf
import pytest

from gpuSolve.linearsolvers.abstract_precond import AbstractPrecond
from gpuSolve.linearsolvers.conjgrad import ConjGrad
from gpuSolve.linearsolvers.gmres import GMRES
from gpuSolve.linearsolvers.jacobi_precond import JacobiPrecond

DTYPES = [tf.float32, tf.float64]


def _tensor(A, dtype) -> tf.sparse.SparseTensor:
    """SciPy matrix -> SparseTensor."""
    A = sp.csr_matrix(A).tocoo()
    return(tf.sparse.SparseTensor(np.stack([A.row, A.col], axis=1).astype(np.int64),
                                  tf.constant(A.data, dtype=dtype), A.shape))


def _convection_diffusion(n: int, peclet: float = 20.0) -> sp.csr_matrix:
    """-Lap(u) + peclet (u_x + u_y) on an n x n grid: a non-symmetric matrix,
    with a variable diagonal so that Jacobi is not a plain scaling."""
    h    = 1.0 / (n + 1)
    e    = np.ones(n)
    D    = sp.diags([-e[:-1], 2 * e, -e[:-1]], [-1, 0, 1])
    C    = 0.5 * h * peclet * sp.diags([-e[:-1], e[:-1]], [-1, 1])
    eye  = sp.eye(n)
    A    = sp.kron(eye, D + C) + sp.kron(D + C, eye)
    return((sp.diags(1.0 + np.linspace(0.0, 4.0, n * n)) @ A).tocsr())


def _jacobi(A, dtype) -> JacobiPrecond:
    A       = sp.csr_matrix(A).tocoo()
    precond = JacobiPrecond({'dtype': dtype})
    precond.build_preconditioner(A.row, A.col, A.data, A.shape[0])
    return(precond)


def _solve(A, b: np.ndarray, dtype, x0: np.ndarray = None, **config) -> GMRES:
    solver = GMRES(config)
    solver.set_matrix(_tensor(A, dtype))
    solver.set_RHS(tf.constant(b, dtype=dtype))
    solver.set_X0(tf.constant(np.zeros_like(b) if x0 is None else x0, dtype=dtype))
    solver.solve()
    return(solver)


def _rhs(n: int, seed: int = 0) -> np.ndarray:
    return(np.random.default_rng(seed).standard_normal((n, 1)))


@pytest.mark.parametrize('flexible', [False, True], ids=['right', 'flexible'])
@pytest.mark.parametrize('jacobi', [False, True], ids=['plain', 'jacobi'])
@pytest.mark.parametrize('restart', [12, 200])
@pytest.mark.parametrize('dtype', DTYPES, ids=['f32', 'f64'])
def test_matches_the_direct_solution(dtype, restart, jacobi, flexible):
    A       = _convection_diffusion(20)
    b       = _rhs(A.shape[0])
    exact   = spla.spsolve(A.tocsc(), b)[:, np.newaxis]
    rel     = 1.0e-5 if dtype == tf.float32 else 1.0e-11
    solver  = _solve(A, b, dtype, toll=0.0, toll_rel=rel, restart=restart, maxiter=3000,
                     flexible=flexible, precond=_jacobi(A, dtype) if jacobi else None)
    x       = solver.X().numpy()
    assert solver.converged()
    # the reported residual is the true one
    true_res = np.linalg.norm(b - A @ x.astype(np.float64))
    assert true_res <= 1.5 * rel * np.linalg.norm(b)
    cond = np.linalg.cond(A.toarray())
    assert np.linalg.norm(x - exact) / np.linalg.norm(exact) < 1.5 * cond * rel


@pytest.mark.parametrize('jacobi', [False, True], ids=['plain', 'jacobi'])
def test_residual_is_the_minimum_over_the_krylov_space(jacobi):
    """After k iterations ||b - A x|| is the minimum over M^-1 K_k(A M^-1, b).
    The minimum is computed densely, for every k, and compared."""
    A    = _convection_diffusion(7)
    b    = _rhs(A.shape[0])
    Minv = np.diag(1.0 / A.diagonal()) if jacobi else np.eye(A.shape[0])
    AM   = A.toarray() @ Minv
    nit  = 25
    solver = _solve(A, b, tf.float64, toll=0.0, toll_rel=0.0, restart=nit, maxiter=nit,
                    precond=_jacobi(A, tf.float64) if jacobi else None)
    history = solver.residual_history()
    assert len(history) == nit + 1
    basis = b / np.linalg.norm(b)
    for k in range(1, nit + 1):
        coef     = np.linalg.lstsq(AM @ basis, b, rcond=None)[0]
        expected = np.linalg.norm(b - AM @ basis @ coef)
        assert abs(history[k] - expected) <= 1.0e-9 * np.linalg.norm(b), k
        w     = AM @ basis[:, -1:]
        for _ in range(2):
            w = w - basis @ (basis.T @ w)
        basis = np.hstack([basis, w / np.linalg.norm(w)])


@pytest.mark.parametrize('check_every', [1, 5, 7])
def test_result_does_not_depend_on_the_transfer_interval(check_every):
    """check_every only groups the transfers to the host."""
    A   = _convection_diffusion(12)
    b   = _rhs(A.shape[0])
    ref = _solve(A, b, tf.float64, toll=0.0, toll_rel=1.0e-8, restart=23, check_every=1)
    sol = _solve(A, b, tf.float64, toll=0.0, toll_rel=1.0e-8, restart=23, check_every=check_every)
    assert sol.niters() == ref.niters()
    np.testing.assert_allclose(sol.X().numpy(), ref.X().numpy(), rtol=1.0e-10, atol=1.0e-12)


@pytest.mark.parametrize('dtype', DTYPES, ids=['f32', 'f64'])
def test_exact_breakdown(dtype):
    """With d distinct eigenvalues the space is exhausted after d iterations:
    the next basis vector is zero or pure rounding, and must not be used."""
    n = 60
    for d in (1, 3):
        A      = sp.diags(1.0 + np.arange(n) % d)
        b      = _rhs(n)
        solver = _solve(A, b, dtype, toll=0.0, toll_rel=1.0e-6, restart=30)
        assert solver.converged()
        assert solver.niters() == d
        np.testing.assert_allclose(solver.X().numpy(), b / A.diagonal()[:, np.newaxis], rtol=2.0e-5, atol=1.0e-6)


@pytest.mark.parametrize('dtype', DTYPES, ids=['f32', 'f64'])
def test_trivial_systems(dtype):
    """Zero right-hand side, and an initial guess that is already the solution."""
    A = _convection_diffusion(8)
    n = A.shape[0]
    solver = _solve(A, np.zeros((n, 1)), dtype)
    np.testing.assert_array_equal(solver.X().numpy(), 0.0)
    assert solver.converged() and solver.niters() == 0
    x = _rhs(n)
    solver = _solve(A, A @ x, dtype, x0=x, toll=1.0e-3)
    np.testing.assert_array_equal(solver.X().numpy(), x.astype(dtype.as_numpy_dtype))
    assert solver.converged() and solver.niters() == 0


def test_saddle_point_system():
    """Symmetric indefinite matrix [[K, B^T], [B, 0]], the form of a mixed
    velocity-pressure problem."""
    rng = np.random.default_rng(3)
    K   = _convection_diffusion(7, peclet=0.0)
    K   = 0.5 * (K + K.T)
    B   = sp.csr_matrix(rng.standard_normal((10, K.shape[0])))
    A   = sp.bmat([[K, B.T], [B, None]]).tocsr()
    eig = np.linalg.eigvalsh(A.toarray())
    assert eig[0] < 0.0 < eig[-1]
    b      = _rhs(A.shape[0])
    solver = _solve(A, b, tf.float64, toll=0.0, toll_rel=1.0e-10, restart=A.shape[0])
    assert solver.converged()
    np.testing.assert_allclose(solver.X().numpy()[:, 0], spla.spsolve(A.tocsc(), b), rtol=1.0e-6, atol=1.0e-8)


def test_agrees_with_conjgrad_on_a_symmetric_matrix():
    A  = _convection_diffusion(15, peclet=0.0)
    A  = (0.5 * (A + A.T)).tocsr()
    b  = _rhs(A.shape[0])
    cg = ConjGrad({'maxiter': 2000, 'toll': 0.0, 'toll_rel': 1.0e-11})
    cg.set_matrix(_tensor(A, tf.float64))
    cg.set_RHS(tf.constant(b))
    cg.set_X0(tf.zeros_like(b))
    cg.solve()
    solver = _solve(A, b, tf.float64, toll=0.0, toll_rel=1.0e-11, restart=100, maxiter=2000)
    np.testing.assert_allclose(solver.X().numpy(), cg.X().numpy(), rtol=1.0e-7, atol=1.0e-9)


def test_reports_failure():
    """Too few iterations: the solver returns and says that it did not converge."""
    A      = _convection_diffusion(20)
    b      = _rhs(A.shape[0])
    solver = _solve(A, b, tf.float64, toll=0.0, toll_rel=1.0e-12, maxiter=7, restart=5)
    assert not solver.converged() and solver.niters() == 7


@pytest.mark.parametrize('dtype', DTYPES, ids=['f32', 'f64'])
def test_singular_system_without_a_solution(dtype):
    """The part of the right-hand side in the range of the matrix is solved, the
    rest (of norm 1 here) is left, and the failure is reported. The projected
    system has a singular value at rounding level, which must not reach x."""
    n      = 30
    A      = sp.diags(np.r_[0.0, np.arange(1.0, n)])
    solver = _solve(A, np.ones((n, 1)), dtype, toll=1.0e-8, maxiter=200, restart=40)
    assert not solver.converged()
    assert abs(solver.residual() - 1.0) < 1.0e-3
    np.testing.assert_allclose(solver.X().numpy()[1:, 0], 1.0 / np.arange(1.0, n), rtol=1.0e-2)


class _AlternatingPrecond(AbstractPrecond):
    """A preconditioner that changes at every call."""
    def __init__(self, diag: np.ndarray):
        self._diag  = tf.constant(diag[:, np.newaxis])
        self._calls = 0

    def build_preconditioner(self, I, J, V, msize):
        pass

    def solve_precond_system(self, residual):
        self._calls += 1
        return(residual / self._diag if self._calls % 2 else 0.5 * residual / tf.sqrt(self._diag))


def test_flexible_accepts_a_changing_preconditioner():
    """The residual estimated by the method stays the true one only in the
    flexible variant."""
    A = _convection_diffusion(10)
    b = _rhs(A.shape[0])
    error = {}
    for flexible in (True, False):
        solver = _solve(A, b, tf.float64, toll=0.0, toll_rel=0.0, restart=20, maxiter=20,
                        flexible=flexible, precond=_AlternatingPrecond(A.diagonal()))
        error[flexible] = abs(solver.residual() - solver.residual_history()[-1]) / np.linalg.norm(b)
    assert error[True] < 1.0e-12
    assert error[False] > 1.0e-6


def test_one_solver_serves_different_systems():
    """A Newton loop changes the matrix and the right-hand side of one solver;
    the size and the precision may change too."""
    solver = GMRES({'toll': 0.0, 'toll_rel': 1.0e-5})
    for n, dtype in ((8, tf.float64), (8, tf.float64), (10, tf.float64), (10, tf.float32)):
        A = _convection_diffusion(n, peclet=3.0 * n)
        b = _rhs(A.shape[0], seed=n)
        solver.set_matrix(_tensor(A, dtype))
        solver.set_RHS(tf.constant(b, dtype=dtype))
        solver.set_X0(tf.zeros(b.shape, dtype=dtype))
        solver.solve()
        assert solver.converged()
        assert np.linalg.norm(b - A @ solver.X().numpy()) < 2.0e-5 * np.linalg.norm(b)


def test_jacobi_precision_default_is_unchanged():
    assert JacobiPrecond()._dtype == tf.float32


def test_extra_matrix():
    """A second matrix in the products and not in the preconditioner: the solution is the one
    of the sum."""
    A      = _convection_diffusion(8)
    E      = 0.3 * sp.random(A.shape[0], A.shape[0], density=0.02, random_state=5)
    b      = _rhs(A.shape[0])
    solver = GMRES({'precond': _jacobi(A, tf.float64), 'maxiter': 400, 'restart': 60, 'toll': 0.0, 'toll_rel': 1.0e-12})
    solver.set_matrix(_tensor(A, tf.float64))
    solver.set_extra_matrix(_tensor(E, tf.float64))
    solver.set_RHS(tf.constant(b))
    solver.set_X0(tf.zeros_like(tf.constant(b)))
    solver.solve()
    np.testing.assert_allclose(solver.X().numpy(), spla.spsolve((A + E).tocsc(), b)[:, None], rtol=1.0e-8, atol=1.0e-10)


def test_a_new_matrix_drops_the_extra_one():
    """set_matrix kept the extra matrix of the last system and added it to the new one
    (a residual of 0.5 against the new matrix)."""
    n = 30
    A = sp.diags([-np.ones(n - 1), 4.0 * np.ones(n), -np.ones(n - 1)], [-1, 0, 1]).tocoo()
    E = sp.coo_matrix((np.ones(3), (np.array([0, 5, 9]), np.array([9, 5, 0]))), shape=(n, n))

    def tensor(M):
        return(tf.sparse.SparseTensor(np.stack([M.row, M.col], axis=1).astype(np.int64), tf.constant(M.data), M.shape))
    solver = GMRES({'maxiter': 200, 'restart': 30, 'toll': 1.0e-12})
    b      = tf.ones((n, 1), dtype=tf.float64)
    solver.set_matrix(tensor(A))
    solver.set_extra_matrix(tensor(E))
    solver.set_RHS(b)
    solver.set_X0(tf.zeros_like(b))
    solver.solve()
    solver.set_matrix(tensor(A))
    solver.set_RHS(b)
    solver.set_X0(tf.zeros_like(b))
    solver.solve()
    print('residual against the new matrix', np.abs(A.tocsr() @ solver.X().numpy()[:, 0] - 1.0).max())
    assert np.abs(A.tocsr() @ solver.X().numpy()[:, 0] - 1.0).max() < 1.0e-9


def test_jacobi_refuses_a_zero_on_the_diagonal():
    """An explicit zero on the diagonal (a pressure block) gave an infinite inverse, and
    GMRES stopped at once with no word (residual = ||b||)."""
    rows = np.array([0, 0, 1, 1])
    cols = np.array([0, 1, 0, 1])
    vals = np.array([2.0, 1.0, 1.0, 0.0])
    precond = JacobiPrecond({'dtype': tf.float64})
    with pytest.raises(ValueError, match='zero on the diagonal'):
        precond.build_preconditioner(rows, cols, vals, 2)
    # nor one missing from the pattern (a pressure with no point fixed: its rows were 0)
    with pytest.raises(ValueError, match='zero on the diagonal'):
        precond.build_preconditioner(rows[:3], cols[:3], vals[:3], 2)
    with pytest.raises(RuntimeError, match='no preconditioner'):
        precond.solve_precond_system(tf.ones((2, 1), dtype=tf.float64))
    # entries given twice are summed (the last one was taken; a zero part was refused)
    precond.build_preconditioner(np.array([0, 0, 1, 1]), np.array([0, 0, 1, 1]), np.array([2.0, 3.0, 2.0, 0.0]), 2)
    np.testing.assert_allclose(precond.solve_precond_system(tf.ones((2, 1), dtype=tf.float64)).numpy()[:, 0], [0.2, 0.5])
    # a solve that raises is not converged (converged() was that of the last solve)
    A      = sp.csr_matrix(np.array([[2.0, 1.0], [1.0, 3.0]]))
    solver = _solve(A, np.ones((2, 1)), tf.float64)
    assert solver.converged()
    solver.set_precond(JacobiPrecond({'dtype': tf.float64}))
    solver.set_X0(tf.zeros((2, 1), dtype=tf.float64))
    with pytest.raises(RuntimeError):
        solver.solve()
    assert not solver.converged()
