#!/usr/bin/env python
"""
    Tier-1 unit test for gpuSolve.nonlinearsolvers (Newton, Broyden).

    Copyright 2022-2023 Cesare Corrado (c.corrado@imperial.ac.uk)
"""
import os
os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '2')

import numpy as np
import tensorflow as tf
from tensorflow.python.ops.linalg.sparse.sparse_csr_matrix_ops import CSRSparseMatrix
import pytest

from nonlinear_helpers import NonlinearDiffusion, cube_mesh, newton_order
from gpuSolve.entities.boxmesh import box_mesh
from gpuSolve.entities.functionspace import FunctionSpace
from gpuSolve.linearsolvers import AMGPrecond, GMRES, JacobiPrecond, LUPrecond
from gpuSolve.matrices.nonlinearAssembler import NonlinearAssembler
from gpuSolve.nonlinearsolvers import Broyden, Newton
from gpuSolve.physics.mechanics import HyperelasticForm, NeoHooke, PressureLoad


class _Algebraic:
    """n independent equations f(u) = 0, plus a linear coupling to the neighbour."""
    def __init__(self, f, df, n=6, coupling=0.0):
        self._f, self._df, self._n, self._c = f, df, n, coupling
        i = np.arange(n)
        self._rows = np.concatenate([i, i[:-1]])
        self._cols = np.concatenate([i, i[1:]])
        order      = np.argsort(self._rows * n + self._cols)
        self._rows, self._cols, self._order = self._rows[order], self._cols[order], order

    def size(self):
        return(self._n)

    def pattern(self):
        return(self._rows, self._cols)

    def residual(self, U):
        up = tf.concat([U[1:], tf.zeros((1, 1), U.dtype)], axis=0)
        return(self._f(U) + self._c * up)

    def jacobian_values(self, U):
        values = tf.concat([self._df(U)[:, 0], tf.fill((self._n - 1,), tf.constant(self._c, U.dtype))], axis=0)
        return(tf.gather(values, self._order))

    def matrix(self, values):
        return(CSRSparseMatrix(tf.sparse.SparseTensor(
            np.stack([self._rows, self._cols], axis=1).astype(np.int64), values, (self._n, self._n))))


def _linear(precond=None):
    return(GMRES({'precond': precond, 'maxiter': 400, 'restart': 60}))


def _diffusion(n=16, dim=2, order=1):
    space     = FunctionSpace(cube_mesh(dim, n, distort=0.03), {'order': order})
    problem   = NonlinearAssembler([space], NonlinearDiffusion(), {'quad_degree': 5})
    exact     = np.sin(space.coordinates() @ np.array([1.0, 2.0, 3.0]))[:, None]
    nodes     = space.boundary_nodes()
    problem.set_fixed_dofs(nodes)
    U         = np.zeros_like(exact)
    U[nodes]  = exact[nodes]
    return(problem, tf.constant(U), exact)


@pytest.mark.parametrize('solver', [Newton, Broyden])
def test_algebraic_system(solver):
    """u^3 + u - b + 0.2 u_next = 0, with b for the solution 1, 1.1, 1.2..."""
    n     = 6
    exact = 1.0 + 0.1 * np.arange(n)[:, None]
    b     = exact**3 + exact + 0.2 * np.vstack([exact[1:], [[0.0]]])
    prob  = _Algebraic(lambda u: u**3 + u - b, lambda u: 3 * u**2 + 1.0, n, coupling=0.2)
    s     = solver(prob, _linear(), {'toll': 1.0e-12, 'toll_rel': 0.0, 'linear_toll': 1.0e-12})
    U     = s.solve(tf.zeros((n, 1), tf.float64))
    assert s.converged()
    np.testing.assert_allclose(U.numpy(), exact, rtol=1.0e-12)
    assert len(s.residual_history()) == s.niters() + 1


def test_line_search_is_needed_and_sufficient():
    """Newton on atan(u) = 0 diverges from |u| > 1.39 with full steps."""
    prob = _Algebraic(tf.atan, lambda u: 1.0 / (1.0 + u**2))
    U0   = tf.fill((6, 1), tf.constant(3.0, tf.float64))
    full = Newton(prob, _linear(), {'line_search_on': 'none', 'maxiter': 8})
    full.solve(U0)
    assert not full.converged()
    safe = Newton(prob, _linear(), {'toll': 1.0e-10, 'toll_rel': 0.0})
    U    = safe.solve(U0)
    assert safe.converged() and np.abs(U.numpy()).max() < 1.0e-9


def test_steps_to_a_residual_that_is_not_finite_are_refused():
    """log(u) = 0 from u = 4: the full Newton step leaves the domain of log."""
    prob = _Algebraic(tf.math.log, lambda u: 1.0 / u)
    s    = Newton(prob, _linear())
    U    = s.solve(tf.fill((6, 1), tf.constant(4.0, tf.float64)))
    assert s.converged()
    np.testing.assert_allclose(U.numpy(), 1.0, rtol=1.0e-9)


@pytest.mark.parametrize('solver', [Newton, Broyden])
def test_failure_is_reported(solver):
    """u^2 + 1 = 0 has no real solution."""
    s = solver(_Algebraic(lambda u: u**2 + 1.0, lambda u: 2.0 * u), _linear(), {'maxiter': 15})
    U = s.solve(tf.fill((6, 1), tf.constant(0.7, tf.float64)))
    assert not s.converged() and np.all(np.isfinite(U.numpy()))


def test_newton_is_quadratic():
    problem, U0, _ = _diffusion()
    newton = Newton(problem, _linear(LUPrecond()), {'toll': 1.0e-12, 'toll_rel': 0.0, 'linear_toll': 1.0e-12})
    newton.solve(U0)
    assert newton.converged() and newton.njacobian() == newton.niters()
    assert newton_order(newton.residual_history()) > 1.8, newton.residual_history()


def test_broyden_follows_the_textbook_formula():
    """The same residuals as B <- B + (y - B s) s^T / (s^T s) with a dense matrix."""
    n     = 6
    b     = np.arange(1.0, n + 1.0)[:, None]
    prob  = _Algebraic(lambda u: u**3 + 2.0 * u - b, lambda u: 3 * u**2 + 2.0, n, coupling=0.5)
    s     = Broyden(prob, _linear(), {'toll': 1.0e-10, 'toll_rel': 0.0, 'linear_toll': 1.0e-14, 'line_search_on': 'none'})
    U     = np.full((n, 1), 1.0)
    s.solve(tf.constant(U))
    B     = np.zeros((n, n))
    B[prob.pattern()] = prob.jacobian_values(tf.constant(U)).numpy()
    R     = prob.residual(tf.constant(U)).numpy()
    norms = [np.linalg.norm(R)]
    for _ in range(s.niters()):
        step = -np.linalg.solve(B, R)
        U    = U + step
        Rnew = prob.residual(tf.constant(U)).numpy()
        B   += (Rnew - R - B @ step) @ step.T / np.sum(step * step)
        R    = Rnew
        norms.append(np.linalg.norm(R))
    assert s.converged() and s.njacobian() == 1 and s.niters() >= 6
    np.testing.assert_allclose(s.residual_history(), norms, rtol=1.0e-5, atol=1.0e-13)


def test_broyden_restarts_when_the_memory_is_full():
    problem, U0, _ = _diffusion()
    config  = {'toll': 1.0e-10, 'toll_rel': 0.0}
    newton  = Newton(problem, _linear(LUPrecond()), config)
    Un      = newton.solve(U0)
    for memory, jacobians in ((40, 1), (6, 2)):
        s  = Broyden(problem, _linear(LUPrecond()), {'memory': memory, **config})
        U  = s.solve(U0)
        assert s.converged() and s.njacobian() >= jacobians and (memory < 40 or s.njacobian() == 1)
        assert s.niters() > newton.niters()
        np.testing.assert_allclose(U.numpy(), Un.numpy(), atol=1.0e-9)


def test_broyden_needs_fewer_iterations_than_a_frozen_jacobian():
    """Without the corrections the method is the chord method, only linear."""
    problem, U0, _ = _diffusion()
    count = {}
    for memory in (20, 0):
        s = Broyden(problem, _linear(LUPrecond()), {'toll': 1.0e-11, 'toll_rel': 0.0, 'memory': max(memory, 1)})
        if memory == 0:
            # chord method: keep the first Jacobian and drop every correction
            s._set_jacobian(U0)
            U, R, k = U0, problem.residual(U0), 0
            s._residual_history = [float(tf.norm(R))]
            while float(tf.norm(R)) > 1.0e-11 and k < 200:
                U  = U - s._solve_linear(R, 1.0e-12)
                R  = problem.residual(U)
                k += 1
            count[memory] = k
        else:
            s.solve(U0)
            assert s.converged()
            count[memory] = s.niters()
    assert count[20] < 0.7 * count[0], count


@pytest.mark.parametrize('precond', ['jacobi', 'amg', 'lu'])
def test_inexact_newton_and_preconditioner_reuse(precond):
    """Adaptive linear tolerances and a preconditioner kept between iterations
    change the cost, not the solution."""
    problem, U0, _ = _diffusion(24)
    make   = {'jacobi': lambda: JacobiPrecond({'dtype': tf.float64}),
              'amg': lambda: AMGPrecond({'dtype': tf.float64, 'coarse_size': 60}), 'lu': LUPrecond}[precond]
    exact  = Newton(problem, _linear(make()), {'linear_toll': 1.0e-10, 'precond_growth': 0.0, 'toll': 1.0e-10, 'toll_rel': 0.0})
    Ue     = exact.solve(U0)
    cheap  = Newton(problem, _linear(make()), {'adaptive_toll': True, 'linear_toll': 1.0e-10, 'toll': 1.0e-10, 'toll_rel': 0.0})
    Uc     = cheap.solve(U0)
    assert exact.converged() and cheap.converged()
    np.testing.assert_allclose(Uc.numpy(), Ue.numpy(), atol=1.0e-9)
    print(precond, 'exact', exact.niters(), exact.linear_history(), exact.nprecond(),
          'inexact', cheap.niters(), cheap.linear_history(), cheap.nprecond())
    assert exact.nprecond() == exact.niters()
    assert cheap.nprecond() < exact.nprecond()
    if precond != 'lu':
        assert sum(cheap.linear_history()) < sum(exact.linear_history())


def test_solver_can_be_used_again():
    """A time loop calls the same solver at every step."""
    problem, U0, _ = _diffusion()
    s  = Newton(problem, _linear(AMGPrecond({'dtype': tf.float64, 'coarse_size': 60})))
    U1 = s.solve(U0)
    n1 = s.niters()
    U2 = s.solve(U0 + 0.5 * (U1 - U0))
    assert s.converged() and s.niters() <= n1
    np.testing.assert_allclose(U1.numpy(), U2.numpy(), atol=1.0e-6)


def test_energy_line_search_on_a_bending_beam():
    """The residual of a slender body grows before it converges: a criterion on
    its norm cuts every step."""
    mesh  = box_mesh((10, 1), (10.0, 1.0))
    space = FunctionSpace(mesh, {'order': 2, 'ncomp': 2})
    press = FunctionSpace(mesh, {'order': 1})
    count = {}
    for criterion in ('energy', 'residual'):
        problem = NonlinearAssembler([space, press], HyperelasticForm(NeoHooke({'mu': 10.0}), {'kappa': 50.0, 'mixed': True}))
        problem.add_boundary_form(PressureLoad(0.01), lambda x: x[:, 1] < 1.0e-9)
        problem.set_fixed_dofs(space.dofs(space.boundary_nodes(lambda x: x[:, 0] < 1.0e-9)))
        s = Newton(problem, _linear(LUPrecond()), {'line_search_on': criterion, 'toll': 1.0e-10, 'toll_rel': 0.0, 'maxiter': 40})
        U = s.solve(np.zeros((problem.size(), 1)))
        count[criterion] = s.niters() if s.converged() else 40
    print('bending beam', count, 'tip', U.numpy()[:space.size()].reshape(-1, 2).max(axis=0))
    assert count['energy'] <= 10 and count['energy'] < 0.6 * count['residual'], count
    with pytest.raises(ValueError, match='line_search_on'):
        Newton(problem, _linear(), {'line_search_on': 'other'})


def test_a_warm_solve_is_not_the_reference_of_the_rebuilds():
    """A solve from a guess may need no iteration whatever the preconditioner: when it is
    the first solve after a build, the solves from zero that follow must not look like a
    growth of the iterations and rebuild the preconditioner every time."""
    import scipy.sparse as sp
    n = 200
    A = (sp.diags([-np.ones(n - 1), 2.0 + np.linspace(0.0, 1.0, n), -np.ones(n - 1)], [-1, 0, 1])).tocoo()

    class Problem:
        def pattern(self):
            return(A.row, A.col)

        def size(self):
            return(n)
    values = tf.constant(A.data, dtype=tf.float64)
    linear = GMRES({'precond': JacobiPrecond({'dtype': tf.float64}), 'maxiter': 500, 'restart': 50})
    linear.set_matrix(tf.sparse.SparseTensor(np.stack([A.row, A.col], axis=1).astype(np.int64), values, A.shape))
    newton = Newton(Problem(), linear, {})
    newton._values = values
    newton._state  = tf.zeros((n, 1), dtype=tf.float64)
    b = tf.constant(np.random.default_rng(0).standard_normal((n, 1)))
    x = tf.constant(np.linalg.solve(A.toarray(), b.numpy()))
    newton._solve_linear(b, 1.0e-8, x)                  # builds; no iteration from the solution
    assert newton.linear_history()[-1] == 0
    for _ in range(3):
        newton._solve_linear(b, 1.0e-8)
    assert min(newton.linear_history()[1:]) > 10
    assert newton.nprecond() == 1


def test_a_stagnating_linear_solve_rebuilds_the_preconditioner():
    """GMRES stops before maxiter when a restart cycle no longer reduces the residual:
    with an LU of another matrix of the same pattern it stagnates at once. That is a
    failed solve: the preconditioner is rebuilt and the solve repeated."""
    import scipy.sparse as sp
    n = 40
    e = np.ones(n)
    T = sp.diags([-e[:-1], 2.0 * e, -e[:-1]], [-1, 0, 1])
    C = sp.diags([-e[:-1], e[:-1]], [-1, 1]) * (5.0 / (n + 1))
    new = (sp.kron(sp.eye(n), T + C) + sp.kron(T, sp.eye(n))).tocoo()
    old = new.copy()
    old.data = np.random.default_rng(0).standard_normal(old.data.shape) + 0.5 * (old.row == old.col)

    class Problem:
        def pattern(self):
            return(new.row, new.col)

        def size(self):
            return(n * n)
    linear = GMRES({'precond': LUPrecond(), 'maxiter': 500, 'restart': 50})
    newton = Newton(Problem(), linear, {'precond_growth': 1.0e6})
    newton._state = tf.zeros((n * n, 1), dtype=tf.float64)
    b = tf.constant(np.random.default_rng(2).standard_normal((n * n, 1)))
    for A in (old, new):
        newton._values = tf.constant(A.data, dtype=tf.float64)
        linear.set_matrix(tf.sparse.SparseTensor(np.stack([A.row, A.col], axis=1).astype(np.int64),
                                                 newton._values, A.shape))
        x = newton._solve_linear(b, 1.0e-8)
        assert linear.converged()
    print('stagnating solve', newton.linear_history(), newton.nprecond())
    history = newton.linear_history()
    assert newton.nprecond() == 2 and len(history) == 3 and history[1] < linear.maxiter(), history
    np.testing.assert_allclose(new.tocsr() @ x.numpy(), b.numpy(), atol=1.0e-6)
    assert newton.nlinear_failed() == 0


@pytest.mark.parametrize('solver', [Newton, Broyden])
def test_reference_residual(solver):
    """toll_rel multiplies the reference given with set_reference_residual instead of the
    first residual, in the next solve only: from a start close to the solution, the
    reference of a far start stops the solve where that start would, the first residual
    makes it go on."""
    n     = 6
    exact = 1.0 + 0.1 * np.arange(n)[:, None]
    b     = exact**3 + exact + 0.2 * np.vstack([exact[1:], [[0.0]]])
    prob  = _Algebraic(lambda u: u**3 + u - b, lambda u: 3 * u**2 + 1.0, n, coupling=0.2)
    s     = solver(prob, _linear(), {'toll': 0.0, 'toll_rel': 1.0e-6, 'linear_toll': 1.0e-12})
    far   = float(tf.norm(prob.residual(tf.zeros((n, 1), tf.float64))))
    near  = tf.constant(exact * (1.0 + 1.0e-5))
    s.solve(near)
    plain = s.niters()
    s.set_reference_residual(far)
    s.solve(near)
    assert s.converged() and s.residual_history()[-1] <= 1.0e-6 * far
    assert s.niters() < plain
    s.solve(near)
    assert s.niters() == plain


class _Pattern:
    """the pattern of a sparse matrix, all that the linear solves of a solver ask"""
    def __init__(self, A):
        self._A = A

    def pattern(self):
        return(self._A.row, self._A.col)

    def size(self):
        return(self._A.shape[0])


def _give(newton, linear, A):
    """the values of A as the Jacobian of newton"""
    newton._values = tf.constant(A.data, dtype=tf.float64)
    newton._state  = tf.zeros((A.shape[0], 1), dtype=tf.float64)
    linear.set_matrix(tf.sparse.SparseTensor(np.stack([A.row, A.col], axis=1).astype(np.int64), newton._values, A.shape))


def test_the_retry_of_a_failed_solve_builds_a_new_hierarchy():
    """Two anisotropic diffusions of one pattern, strong along x and then along y: the
    aggregates of the first do not fit the second. The retry of the failed solve updated
    the hierarchy and kept those aggregates (128 iterations, more than maxiter); it now
    builds it anew (14)."""
    import scipy.sparse as sp
    m = 64
    e = np.ones(m)
    T = sp.diags([-e[:-1], 2.0 * e, -e[:-1]], [-1, 0, 1])
    def aniso(ex, ey):
        return((ex * sp.kron(sp.eye(m), T) + ey * sp.kron(T, sp.eye(m)) + 1.0e-6 * sp.eye(m * m)).tocoo())
    first, second = aniso(1.0e-3, 1.0), aniso(1.0, 1.0e-3)
    linear = GMRES({'precond': AMGPrecond({'dtype': tf.float64}), 'maxiter': 60, 'restart': 30})
    newton = Newton(_Pattern(first), linear, {'precond_growth': 1.0e6})
    b      = tf.constant(np.ones((m * m, 1)))
    for A in (first, second):
        _give(newton, linear, A)
        x = newton._solve_linear(b, 1.0e-8)
    print('anisotropy turned', newton.linear_history(), newton.nprecond())
    assert linear.converged() and newton.nlinear_failed() == 0
    assert newton.nprecond() == 2 and newton.linear_history()[-1] < 30
    np.testing.assert_allclose(second.tocsr() @ x.numpy(), b.numpy(), atol=1.0e-5)


def test_a_failed_solve_without_a_preconditioner_is_not_repeated():
    """Without a preconditioner the second solve would be the first one again."""
    import scipy.sparse as sp
    n = 400
    A = sp.diags([-1.6 * np.ones(n - 1), 2.0 * np.ones(n), -0.4 * np.ones(n - 1)], [-1, 0, 1]).tocoo()
    linear = GMRES({'maxiter': 30, 'restart': 30})
    newton = Newton(_Pattern(A), linear, {})
    _give(newton, linear, A)
    # a solve after the first one: the preconditioner counts as ready
    newton._precond_ready = True
    newton._solve_linear(tf.constant(np.ones((n, 1))), 1.0e-10)
    assert newton.linear_history() == [30] and newton.nlinear_failed() == 1


@pytest.mark.parametrize('graph', [False, True])
def test_a_solve_that_converges_at_maxiter_has_not_failed(graph):
    """CG on a matrix of three eigenvalues is exact after three iterations: with maxiter 3
    it converged, and was counted as a failure because it had reached maxiter."""
    import scipy.sparse as sp
    from gpuSolve.linearsolvers import ConjGrad
    n = 30
    A = sp.diags(np.repeat([1.0, 2.0, 5.0], n // 3)).tocoo()
    linear = ConjGrad({'maxiter': 3, 'toll': 1.0e-10, 'check_every': 1})
    linear.set_use_graph_loop(graph)
    newton = Newton(_Pattern(A), linear, {})
    _give(newton, linear, A)
    newton._solve_linear(tf.constant(np.ones((n, 1))), 1.0e-12)
    assert linear.converged() and newton.linear_history() == [3] and newton.nlinear_failed() == 0


def test_the_graph_loop_of_cg_sees_a_new_preconditioner():
    """ConjGrad's graph loop holds the tensors of the preconditioner it was traced with: a
    Jacobi preconditioner set up again for new values was not seen, and the solve went on
    with the old diagonal."""
    import scipy.sparse as sp
    from gpuSolve.linearsolvers import ConjGrad
    n      = 2000
    rng    = np.random.default_rng(1)
    first  = sp.diags([-0.3 * np.ones(n - 1), np.ones(n), -0.3 * np.ones(n - 1)], [-1, 0, 1]).tocoo()
    second = sp.diags([-0.3 * np.ones(n - 1), 10.0**rng.uniform(0.0, 4.0, n), -0.3 * np.ones(n - 1)], [-1, 0, 1]).tocoo()
    counts = {}
    for graph in (False, True):
        linear = ConjGrad({'maxiter': 2000, 'toll': 1.0e-8, 'precond': JacobiPrecond({'dtype': tf.float64})})
        linear.set_use_graph_loop(graph)
        newton = Newton(_Pattern(first), linear, {'precond_growth': 1.0e6})
        # the matrix of the second system, the preconditioner of the first; then the
        # preconditioner set up again for the same matrix, as the retry of a solve does
        _give(newton, linear, second)
        for A in (first, second):
            newton._values        = tf.constant(A.data, dtype=tf.float64)
            newton._precond_ready = False
            newton._solve_linear(tf.constant(np.ones((n, 1))), 1.0e-10)
        counts[graph] = newton.linear_history()
    print('CG iterations, eager and graph', counts)
    assert counts[True] == counts[False] and counts[True][-1] < 0.5 * counts[True][0]


def test_bordered_newton_counts_the_failed_solves_of_each_solve():
    """BorderedNewton did not reset the count of the failed linear solves: it grew from
    one solve to the next."""
    import scipy.sparse as sp
    from gpuSolve.nonlinearsolvers import BorderedNewton
    n = 400
    A = sp.diags([-1.6 * np.ones(n - 1), 2.0 * np.ones(n), -0.4 * np.ones(n - 1)], [-1, 0, 1]).tocoo()

    class Problem(_Pattern):
        def residual(self, U):
            return(tf.constant(A.tocsr() @ U.numpy()) - 1.0)

        def jacobian_values(self, U):
            return(tf.constant(A.data, dtype=tf.float64))

        def matrix(self, values):
            return(CSRSparseMatrix(tf.sparse.reorder(tf.sparse.SparseTensor(
                np.stack([A.row, A.col], axis=1).astype(np.int64), values, A.shape))))

    class Border:
        def __init__(self):
            self._lam = np.zeros(1)

        def size(self):
            return(1)

        def values(self):
            return(self._lam)

        def set_values(self, lam):
            self._lam = np.array(lam)

        def residual(self, U):
            return(np.array([float(tf.reduce_sum(U)) - 1.0 - self._lam[0]]))

        def columns(self, U):
            return(np.zeros((n, 1)))

        def rows(self, U):
            return(np.ones((1, n)))

        def diagonal(self, U):
            return(-np.ones((1, 1)))
    newton = BorderedNewton(Problem(A), GMRES({'maxiter': 20, 'restart': 20, 'precond': JacobiPrecond({'dtype': tf.float64})}),
                            {'maxiter': 2, 'linear_toll': 1.0e-10})
    newton.set_border(Border())
    counts = []
    for _ in range(3):
        newton.Border().set_values(np.zeros(1))
        newton.solve(tf.zeros((n, 1), tf.float64))
        counts.append(newton.nlinear_failed())
    print('failed linear solves per solve', counts)
    assert counts[0] > 0 and counts == [counts[0]] * 3


def _anisotropic(m, ex, ey):
    import scipy.sparse as sp
    e = np.ones(m)
    T = sp.diags([-e[:-1], 2.0 * e, -e[:-1]], [-1, 0, 1])
    return((ex * sp.kron(sp.eye(m), T) + ey * sp.kron(T, sp.eye(m)) + 1.0e-6 * sp.eye(m * m)).tocoo())


@pytest.mark.parametrize('growth', [1.5, 0.0])
def test_a_refresh_after_a_growth_or_a_failed_update_builds_anew(growth):
    """A refresh for a growth of the iterations updated the hierarchy and kept the
    aggregates of the first matrix (79 GMRES iterations per solve where a new hierarchy
    takes 12, for good); it builds it anew now. With growth 0 the refresh of every
    Jacobian stays an update, but a solve that fails with it is retried with a new
    hierarchy (it was counted as failed)."""
    m      = 64
    x, y   = _anisotropic(m, 1.0e-3, 1.0), _anisotropic(m, 1.0, 1.0e-3)
    linear = GMRES({'precond': AMGPrecond({'dtype': tf.float64}), 'maxiter': 60 if growth == 0.0 else 400, 'restart': 30})
    newton = Newton(_Pattern(x), linear, {'precond_growth': growth})
    b      = tf.constant(np.ones((m * m, 1)))
    # with growth 1.5 the isotropic matrix converges with the aggregates of x, in more
    # iterations: the growth, not a failure, asks for the refresh
    for A in ((x, y, y, y) if growth == 0.0 else (x, _anisotropic(m, 1.0, 1.0), y, y, y)):
        _give(newton, linear, A)
        if growth == 0.0:
            newton._precond_ready = False
        newton._solve_linear(b, 1.0e-8)
    history = newton.linear_history()
    print('precond_growth', growth, 'iterations', history, 'set-ups', newton.nprecond())
    assert newton.nlinear_failed() == 0 and max(history[-2:]) < 20


def test_a_zero_right_hand_side_is_not_the_reference():
    """A solve of a zero right-hand side takes 0 iterations: as the reference, every later
    solve was a growth and set the preconditioner up again."""
    import scipy.sparse as sp
    n = 200
    A = sp.diags([-np.ones(n - 1), 2.0 + np.linspace(0.0, 1.0, n), -np.ones(n - 1)], [-1, 0, 1]).tocoo()
    linear = GMRES({'precond': JacobiPrecond({'dtype': tf.float64}), 'maxiter': 500, 'restart': 50})
    newton = Newton(_Pattern(A), linear, {})
    _give(newton, linear, A)
    newton._solve_linear(tf.zeros((n, 1), dtype=tf.float64), 1.0e-8)
    for _ in range(3):
        newton._solve_linear(tf.constant(np.ones((n, 1))), 1.0e-8)
    print('zero right-hand side first', newton.linear_history(), newton.nprecond())
    assert newton.linear_history()[0] == 0 and newton.nprecond() == 1


def test_the_linear_tolerance_stays_above_the_round_off():
    """GMRES in float32 stagnates at about 7e-6 of the residual: a tolerance of 1e-6 looked
    like a failure of the preconditioner. It is raised to 100 eps of the dtype."""
    import scipy.sparse as sp
    n = 50
    A = sp.diags([-np.ones(n - 1), 4.0 * np.ones(n), -np.ones(n - 1)], [-1, 0, 1]).tocoo()
    for dtype, expected in ((tf.float32, 100.0 * np.finfo(np.float32).eps), (tf.float64, 1.0e-6)):
        linear = GMRES({'maxiter': 100, 'restart': 50})
        newton = Newton(_Pattern(A), linear, {})
        values = tf.constant(A.data, dtype=dtype)
        newton._values = values
        linear.set_matrix(tf.sparse.SparseTensor(np.stack([A.row, A.col], axis=1).astype(np.int64), values, A.shape))
        # the solve itself: _solve_linear gives the tolerances back
        newton._solve_linear_owned(tf.ones((n, 1), dtype=dtype), 1.0e-6)
        assert np.isclose(linear.toll_rel(), expected, rtol=1.0e-12)


def test_growth_zero_sets_up_one_preconditioner_per_jacobian():
    """With growth 0 each Jacobian refreshes the preconditioner; the test of the growth
    still ran, with a threshold of 2 iterations, and set it up again at every solve of
    the same Jacobian (Broyden: 12 set-ups for 2 Jacobians)."""
    m      = 32
    A      = _anisotropic(m, 1.0, 1.0)
    linear = GMRES({'precond': AMGPrecond({'dtype': tf.float64}), 'maxiter': 200, 'restart': 30})
    newton = Newton(_Pattern(A), linear, {'precond_growth': 0.0})
    _give(newton, linear, A)
    newton._precond_ready = False
    rng    = np.random.default_rng(0)
    for _ in range(4):
        newton._solve_linear(tf.constant(rng.standard_normal((m * m, 1))), 1.0e-8)
    print('growth 0, one Jacobian: iterations', newton.linear_history(), 'set-ups', newton.nprecond())
    assert min(newton.linear_history()) > 2 and newton.nprecond() == 1 and newton.nlinear_failed() == 0


def test_a_failed_solve_is_not_repeated_with_the_same_factors():
    """A failed solve was retried with a preconditioner built anew; when the one that
    failed had just been set up for this matrix and its update is a build (LU, Jacobi),
    the retry repeated the same solve (6 LU factorisations for 3 failed solves)."""
    import scipy.sparse as sp

    class Poor(LUPrecond):
        def build_preconditioner(self, I, J, V, n):
            V = np.where(I == J, 1.7 * V, V)
            super().build_preconditioner(I, J, V, n)

    n      = 200
    A      = sp.diags([-np.ones(n - 1), 2.0 + np.linspace(0.0, 1.0, n), -np.ones(n - 1)], [-1, 0, 1]).tocoo()
    linear = GMRES({'precond': Poor({'dtype': tf.float64}), 'maxiter': 2, 'restart': 2})
    newton = Newton(_Pattern(A), linear, {'precond_growth': 0.0})
    _give(newton, linear, A)
    newton._precond_ready = False
    newton._solve_linear(tf.constant(np.ones((n, 1))), 1.0e-10)
    print('a failed solve with a fresh LU: iterations', newton.linear_history(), 'set-ups', newton.nprecond())
    assert newton.nlinear_failed() == 1 and newton.linear_history() == [2] and newton.nprecond() == 1
    assert LUPrecond({}).update_is_build() and not AMGPrecond({}).update_is_build()


def test_a_zero_right_hand_side_of_cg_is_not_the_reference():
    """The batched test of ConjGrad stops a zero right-hand side after 5 iterations, not
    0: the guard on a count of 0 missed it, the 5 became the reference and the next
    solve looked like a growth."""
    import scipy.sparse as sp
    from gpuSolve.linearsolvers import ConjGrad
    n      = 200
    A      = sp.diags([-np.ones(n - 1), 2.0 + np.linspace(0.0, 1.0, n), -np.ones(n - 1)], [-1, 0, 1]).tocoo()
    linear = ConjGrad({'precond': JacobiPrecond({'dtype': tf.float64}), 'maxiter': 500})
    newton = Newton(_Pattern(A), linear, {})
    _give(newton, linear, A)
    newton._solve_linear(tf.zeros((n, 1), dtype=tf.float64), 1.0e-8)
    for _ in range(3):
        newton._solve_linear(tf.constant(np.ones((n, 1))), 1.0e-8)
    print('CG, zero right-hand side first', newton.linear_history(), newton.nprecond())
    assert newton.nprecond() == 1 and newton.nlinear_failed() == 0


@pytest.mark.parametrize('graph', [False, True])
def test_the_counts_of_cg_are_not_a_growth(graph):
    """ConjGrad tests its residual every check_every (5) iterations: solves exact in 4 and
    6 iterations counted 5 and 10, a growth past 1.5 x 5 + 2, and set the preconditioner up
    again. Its graph loop ran up to check_every - 1 iterations past maxiter (7 gave 10)."""
    import scipy.sparse as sp
    from gpuSolve.linearsolvers import ConjGrad
    from gpuSolve.linearsolvers.abstract_precond import AbstractPrecond

    class Identity(AbstractPrecond):
        def build_preconditioner(self, I, J, V, n):
            pass

        def solve_precond_system(self, r):
            return(r)

    n      = 40
    rng    = np.random.default_rng(0)
    Q, _   = np.linalg.qr(rng.standard_normal((n, n)))
    lam    = np.repeat([1.0, 2.0, 3.0, 5.0, 8.0, 13.0, 21.0, 34.0], n // 8)
    A      = sp.coo_matrix(Q @ np.diag(lam) @ Q.T)
    linear = ConjGrad({'maxiter': 200, 'precond': Identity()})
    linear.set_use_graph_loop(graph)
    newton = Newton(_Pattern(A), linear, {'precond_growth': 1.5})
    _give(newton, linear, A)
    for k in (4, 6, 6, 6):
        # a right-hand side in k eigenvectors: CG is exact in k iterations
        idx = [np.flatnonzero(lam == v)[0] for v in np.unique(lam)[:k]]
        newton._solve_linear(tf.constant(Q[:, idx] @ np.ones((k, 1))), 1.0e-10)
    print('graph', graph, 'counts', newton.linear_history(), 'set-ups', newton.nprecond())
    assert newton.nprecond() == 1
    stuck = ConjGrad({'maxiter': 7, 'toll': 0.0, 'toll_rel': 1.0e-300})
    stuck.set_use_graph_loop(graph)
    stuck.set_matrix(tf.sparse.SparseTensor(np.stack([A.row, A.col], axis=1).astype(np.int64), tf.constant(A.data), A.shape))
    stuck.set_RHS(tf.constant(rng.standard_normal((n, 1))))
    stuck.set_X0(tf.zeros((n, 1), dtype=tf.float64))
    stuck.solve()
    assert stuck.niters() == 7


@pytest.mark.parametrize('graph', [False, True])
def test_cg_skips_the_norm_of_the_right_hand_side_when_it_can(graph):
    """||M^-1 b|| of the relative test cost one more preconditioner solve (a V-cycle with
    AMG) in every solve: with X0 = 0 it is ||z0|| (r0 = b exactly), and with toll_rel 0
    nothing reads it. The solutions are the same to the bit. The graph loop is traced
    once: its body counts one solve."""
    import scipy.sparse as sp
    from gpuSolve.linearsolvers import ConjGrad
    n     = 100
    A     = sp.diags([-np.ones(n - 1), 2.0 + np.linspace(0.0, 1.0, n), -np.ones(n - 1)], [-1, 0, 1]).tocoo()
    calls = []
    found = {}
    for rel, start in ((1.0e-10, 0.0), (1.0e-10, 0.1), (0.0, 0.0)):
        precond = JacobiPrecond({'dtype': tf.float64})
        precond.build_preconditioner(A.row, A.col, A.data, n)
        apply   = precond.solve_precond_system
        precond.solve_precond_system = lambda r, apply=apply: calls.append(1) or apply(r)
        linear  = ConjGrad({'precond': precond, 'maxiter': 500, 'toll': 1.0e-12 if rel == 0.0 else 0.0, 'toll_rel': rel, 'check_every': 1})
        linear.set_use_graph_loop(graph)
        linear.set_matrix(tf.sparse.SparseTensor(np.stack([A.row, A.col], axis=1).astype(np.int64), tf.constant(A.data), A.shape))
        b       = tf.constant(np.linspace(1.0, 2.0, n)[:, None])
        linear.set_RHS(b)
        linear.set_X0(start * b)
        calls.clear()
        linear.solve()
        found[(rel, start)] = (len(calls) - (1 if graph else linear.niters()), linear.X().numpy())
        z0 = b.numpy() / A.diagonal()[:, None]
        if rel > 0.0 and start == 0.0 and not graph:
            assert np.isclose(float(linear._b_norm), np.linalg.norm(z0), rtol=1.0e-14)
    print('preconditioner solves besides the iterations', {key: value[0] for key, value in found.items()})
    assert found[(1.0e-10, 0.0)][0] == 1 and found[(1.0e-10, 0.1)][0] == 2 and found[(0.0, 0.0)][0] == 1


def test_a_part_of_the_jacobian_outside_the_pattern_needs_gmres():
    """A global term with a Jacobian (a cavity cap) and ConjGrad raised an AttributeError
    (it has no set_extra_matrix): now a ValueError that says what is needed."""
    import scipy.sparse as sp
    from gpuSolve.linearsolvers import ConjGrad

    class WithExtra(_Pattern):
        def jacobian_values(self, U):
            return(tf.constant(self._A.data, dtype=tf.float64))

        def matrix(self, values):
            return(tf.sparse.SparseTensor(np.stack([self._A.row, self._A.col], axis=1).astype(np.int64), values, self._A.shape))

        def extra_jacobian(self, U):
            return(('a column', 'a row'))

    A      = sp.identity(4, format='coo')
    newton = Newton(WithExtra(A), ConjGrad({'maxiter': 10}), {})
    with pytest.raises(ValueError, match='GMRES'):
        newton._set_jacobian(tf.zeros((4, 1), dtype=tf.float64))


@pytest.mark.parametrize('kind', ['gmres', 'cg'])
def test_a_zero_right_hand_side_from_a_guess_is_zero(kind):
    """J x = 0 from a guess that is not zero (a column of the bordered solve started from
    the last one): the relative target 0 was never met, and the solve ran to maxiter as a
    failure. Without a preconditioner the graph loop of CG traced twice for X0 = 0 and not."""
    import scipy.sparse as sp
    from gpuSolve.linearsolvers import GMRES, ConjGrad
    n      = 50
    A      = sp.diags([-np.ones(n - 1), 2.0 + np.linspace(0.0, 1.0, n), -np.ones(n - 1)], [-1, 0, 1]).tocoo()
    linear = (GMRES({'maxiter': 100, 'restart': 20, 'precond': JacobiPrecond({'dtype': tf.float64})}) if kind == 'gmres'
              else ConjGrad({'maxiter': 100, 'precond': JacobiPrecond({'dtype': tf.float64})}))
    newton = Newton(_Pattern(A), linear, {})
    _give(newton, linear, A)
    guess  = tf.constant(np.random.default_rng(0).standard_normal((n, 1)))
    X      = newton._solve_linear(tf.zeros((n, 1), dtype=tf.float64), 1.0e-8, guess)
    assert float(tf.reduce_max(tf.abs(X))) == 0.0 and newton.nlinear_failed() == 0 and newton.linear_history() == [0]
    if kind == 'cg':
        plain = ConjGrad({'maxiter': 200, 'toll_rel': 1.0e-8})
        plain.set_use_graph_loop(True)
        plain.set_matrix(tf.sparse.SparseTensor(np.stack([A.row, A.col], axis=1).astype(np.int64), tf.constant(A.data), A.shape))
        plain.set_RHS(tf.ones((n, 1), dtype=tf.float64))
        for start in (0.0, 1.0, 0.0):
            plain.set_X0(start * tf.ones((n, 1), dtype=tf.float64))
            plain.solve()
        assert plain._graph_solve.experimental_get_tracing_count() == 1


@pytest.mark.parametrize('kind', ['lu', 'amg'])
def test_warm_columns_set_their_preconditioner_up(kind):
    """With warm_columns a column waiting for a set-up of the preconditioner started from
    a guess and set no reference: the next came from the solve of the next Jacobian with
    the old preconditioner (19 GMRES iterations where the new one needs 1), and no set-up
    came after (293 iterations per solve against 109 from zero; 557 against 294 with AMG)."""
    import scipy.sparse as sp
    from gpuSolve.nonlinearsolvers import BorderedNewton
    n      = 60 if kind == 'lu' else 3000
    A      = sp.diags([-np.ones(n - 1), 2.5 * np.ones(n), -np.ones(n - 1)], [-1, 0, 1]).tocoo()
    order  = np.argsort(A.row * n + A.col)
    rows, cols = A.row[order], A.col[order]
    rng    = np.random.default_rng(0)
    bvec, f, w = rng.standard_normal((n, 2)), rng.standard_normal(n), rng.standard_normal((2, n))

    class Border:
        """ two unknowns joined to the field, as the pressures of two cavities """
        def __init__(self):
            self._lam = np.zeros(2)

        def size(self) -> int:
            return(2)

        def values(self) -> np.ndarray:
            return(self._lam)

        def set_values(self, values: np.ndarray):
            self._lam = np.array(values, dtype=np.float64)

        def residual(self, U: tf.Tensor) -> np.ndarray:
            return(w @ U.numpy()[:, 0] - np.array([0.3, -0.2]) - 0.1 * self._lam**2 + 0.05 * self._lam[::-1])

        def columns(self, U: tf.Tensor) -> np.ndarray:
            return(-bvec)

        def rows(self, U: tf.Tensor) -> np.ndarray:
            return(w.copy())

        def diagonal(self, U: tf.Tensor) -> np.ndarray:
            return(np.diag(-0.2 * self._lam) + 0.05 * np.array([[0.0, 1.0], [1.0, 0.0]]))
    border = Border()

    class Problem:
        """ A u + u^3 - B lam = f """
        def size(self) -> int:
            return(n)

        def pattern(self) -> tuple:
            return(rows, cols)

        def residual(self, U: tf.Tensor) -> tf.Tensor:
            u = U.numpy()[:, 0]
            return(tf.constant((A @ u + u**3 - bvec @ border.values() - f)[:, None]))

        def jacobian_values(self, U: tf.Tensor) -> tf.Tensor:
            J = (A + sp.diags(3.0 * U.numpy()[:, 0]**2)).tocsr()
            return(tf.constant(np.asarray(J[rows, cols]).ravel()))

        def matrix(self, values: tf.Tensor) -> CSRSparseMatrix:
            return(CSRSparseMatrix(tf.sparse.SparseTensor(np.stack([rows, cols], axis=1).astype(np.int64), values, (n, n))))
    totals = {}
    for warm in (False, True):
        precond = LUPrecond() if kind == 'lu' else AMGPrecond({'dtype': tf.float64})
        solver  = BorderedNewton(Problem(), GMRES({'maxiter': 200, 'restart': 50, 'precond': precond}),
                                 {'toll': 1.0e-12, 'toll_rel': 0.0, 'toll_border': 1.0e-12, 'linear_toll': 1.0e-12, 'warm_columns': warm})
        solver.set_border(border)
        totals[warm] = []
        for _ in range(3):
            border.set_values(np.zeros(2))
            solver.solve(tf.zeros((n, 1), dtype=tf.float64))
            assert solver.converged()
            totals[warm].append(sum(solver.linear_history()))
    print(kind, 'GMRES iterations per solve, from zero and warm', totals)
    assert sum(totals[True]) <= 1.05 * sum(totals[False])


def test_failed_set_ups_leave_nothing_behind(monkeypatch):
    """A failed LU kept the factors of the last matrix and solved with them; a failed AMG
    update left the levels of two matrices (a V-cycle 0.18 away from the old one)."""
    import scipy.sparse as sp
    from gpuSolve.linearsolvers.amg_precond import AMGPrecond as AMG
    n    = 40
    T    = sp.diags([-np.ones(n - 1), 2.0 * np.ones(n), -np.ones(n - 1)], [-1, 0, 1])
    A    = (sp.kron(sp.eye(n), T) + sp.kron(T, sp.eye(n))).tocoo()
    lu   = LUPrecond()
    lu.build_preconditioner(A.row, A.col, A.data, n * n)
    with pytest.raises(RuntimeError):
        lu.build_preconditioner(A.row, A.col, 0.0 * A.data, n * n)
    with pytest.raises(RuntimeError, match='no factors'):
        lu.solve_precond_system(tf.ones((n * n, 1), dtype=tf.float64))
    amg  = AMG({'dtype': tf.float64, 'coarse_size': 50})
    amg.build_preconditioner(A.row, A.col, A.data, n * n)
    assert len(amg.sizes()) > 2
    calls = []
    set_operator = amg._set_operator

    def fails_at_the_second_level(level, matrix):
        calls.append(1)
        if len(calls) == 2:
            raise FloatingPointError('an error at the second level')
        return(set_operator(level, matrix))
    monkeypatch.setattr(amg, '_set_operator', fails_at_the_second_level)
    with pytest.raises(FloatingPointError):
        amg.update_preconditioner(A.row, A.col, 3.0 * A.data, n * n)
    assert amg.sizes() == []
    with pytest.raises(RuntimeError, match='no hierarchy'):
        amg.solve_precond_system(tf.ones((n * n, 1), dtype=tf.float64))


def test_jacobi_and_cg_take_another_precision_or_size():
    """JacobiPrecond (float32 by default) raised on a float64 residual, the default of
    NonlinearAssembler; ConjGrad raised on a right-hand side of another size."""
    import scipy.sparse as sp
    from gpuSolve.linearsolvers import ConjGrad
    jacobi = JacobiPrecond()
    jacobi.build_preconditioner(np.arange(3), np.arange(3), np.array([2.0, 4.0, 8.0]), 3)
    z      = jacobi.solve_precond_system(tf.constant([[1.0], [1.0], [1.0]], dtype=tf.float64))
    assert z.dtype == tf.float64
    np.testing.assert_allclose(z.numpy()[:, 0], [0.5, 0.25, 0.125])
    cg     = ConjGrad({'maxiter': 200, 'toll': 1.0e-24})
    for n in (20, 40):
        A  = sp.diags([-np.ones(n - 1), 2.5 * np.ones(n), -np.ones(n - 1)], [-1, 0, 1]).tocoo()
        cg.set_matrix(tf.sparse.SparseTensor(np.stack([A.row, A.col], axis=1).astype(np.int64), tf.constant(A.data), A.shape))
        cg.set_RHS(tf.ones((n, 1), dtype=tf.float64))
        cg.set_X0(tf.zeros((n, 1), dtype=tf.float64))
        cg.solve()
        np.testing.assert_allclose(A @ cg.X().numpy()[:, 0], np.ones(n), atol=1.0e-9)


@pytest.mark.parametrize('adaptive', [False, True])
def test_a_field_in_balance_with_a_border_that_is_not(adaptive):
    """A field in balance at the start (F = 0) with a border that is not: with
    adaptive_toll the forcing term divided by zero; with toll 0 the target toll_rel ||F0||
    was 0, and the solve never converged."""
    import scipy.sparse as sp
    from gpuSolve.nonlinearsolvers import BorderedNewton
    n      = 200
    A      = sp.diags([-np.ones(n - 1), 2.5 * np.ones(n), -np.ones(n - 1)], [-1, 0, 1]).tocoo()
    order  = np.argsort(A.row * n + A.col)
    rows, cols = A.row[order], A.col[order]
    rng    = np.random.default_rng(0)
    bvec, w = rng.standard_normal((n, 2)), rng.standard_normal((2, n))

    class Border:
        """ two unknowns joined to the field """
        def __init__(self):
            self._lam = np.zeros(2)

        def size(self) -> int:
            return(2)

        def values(self) -> np.ndarray:
            return(self._lam)

        def set_values(self, values: np.ndarray):
            self._lam = np.array(values, dtype=np.float64)

        def residual(self, U: tf.Tensor) -> np.ndarray:
            return(w @ U.numpy()[:, 0] - np.array([0.3, -0.2]) - 0.1 * self._lam**2 + 0.05 * self._lam[::-1])

        def columns(self, U: tf.Tensor) -> np.ndarray:
            return(-bvec)

        def rows(self, U: tf.Tensor) -> np.ndarray:
            return(w.copy())

        def diagonal(self, U: tf.Tensor) -> np.ndarray:
            return(np.diag(-0.2 * self._lam) + 0.05 * np.array([[0.0, 1.0], [1.0, 0.0]]))
    border = Border()

    class Problem:
        """ A u + u^3 - B lam = 0: in balance at u = 0, lam = 0 """
        def size(self) -> int:
            return(n)

        def pattern(self) -> tuple:
            return(rows, cols)

        def residual(self, U: tf.Tensor) -> tf.Tensor:
            u = U.numpy()[:, 0]
            return(tf.constant((A @ u + u**3 - bvec @ border.values())[:, None]))

        def jacobian_values(self, U: tf.Tensor) -> tf.Tensor:
            J = (A + sp.diags(3.0 * U.numpy()[:, 0]**2)).tocsr()
            return(tf.constant(np.asarray(J[rows, cols]).ravel()))

        def matrix(self, values: tf.Tensor) -> CSRSparseMatrix:
            return(CSRSparseMatrix(tf.sparse.SparseTensor(np.stack([rows, cols], axis=1).astype(np.int64), values, (n, n))))
    solver = BorderedNewton(Problem(), GMRES({'maxiter': 200, 'restart': 50, 'precond': AMGPrecond({'dtype': tf.float64})}),
                            {'toll': 0.0, 'toll_rel': 1.0e-10, 'toll_border': 1.0e-12, 'linear_toll': 1.0e-12,
                             'adaptive_toll': adaptive})
    solver.set_border(border)
    # in balance to the bit, and to round-off (a target of toll_rel 1e-14 was never met)
    for start in (0.0, 1.0e-14):
        border.set_values(np.zeros(2))
        U0 = tf.constant(np.linalg.solve(A.toarray(), start * np.ones(n))[:, None])
        solver.solve(U0)
        print('adaptive', adaptive, 'start', solver.residual_history()[0], 'Newton iterations', solver.niters(),
              'residuals', solver.residual_history())
        assert solver.converged() and solver.niters() <= 5


def test_a_float32_jacobi_in_the_graph_loop_of_cg():
    """A float32 Jacobi on a float64 system kept its cast, made while the graph loop
    traced, for the next solves: the next matrix (the next Newton iteration) raised
    'out of scope', in the graph loop and in an eager solve."""
    import scipy.sparse as sp
    from gpuSolve.linearsolvers import ConjGrad
    n     = 50
    A     = sp.diags([-np.ones(n - 1), 2.5 * np.ones(n), -np.ones(n - 1)], [-1, 0, 1]).tocoo()
    precond = JacobiPrecond()
    precond.build_preconditioner(A.row, A.col, A.data, n)
    solver = ConjGrad({'maxiter': 200, 'toll': 1.0e-12})
    solver.set_use_graph_loop(True)
    solver.set_precond(precond)
    b     = tf.ones((n, 1), dtype=tf.float64)
    for scale, graph in ((1.0, True), (1.1, True), (1.2, False)):
        B = (A * scale).tocoo()
        solver.set_use_graph_loop(graph)
        solver.set_matrix(tf.sparse.SparseTensor(np.stack([B.row, B.col], axis=1).astype(np.int64), tf.constant(B.data), B.shape))
        solver.set_RHS(b)
        solver.set_X0(tf.zeros_like(b))
        solver.solve()
        x = solver.X().numpy()[:, 0]
        print('scale', scale, 'graph', graph, 'iterations', solver.niters(), 'error', np.abs(B.tocsr() @ x - 1.0).max())
        assert solver.converged() and np.abs(B.tocsr() @ x - 1.0).max() < 1.0e-9


def test_what_a_failure_leaves_to_the_next_solve():
    """A failed set-up of the preconditioner: the graph loop of CG solved with the old one
    and converged, and a block preconditioner applied half updated (0.225 away). A solve
    that raised left its reference residual to the next one (a target of 1e-7 where it is
    1.8e-9), and a bordered line search the border at a trial value."""
    import scipy.sparse as sp
    from tensorflow.python.ops.linalg.sparse.sparse_csr_matrix_ops import CSRSparseMatrix
    from gpuSolve.linearsolvers import BlockPrecond, ConjGrad, GMRES, JacobiPrecond, LUPrecond
    from gpuSolve.linearsolvers.abstract_precond import AbstractPrecond
    from gpuSolve.nonlinearsolvers import BorderedNewton, Newton
    # CG with its graph loop
    A       = sp.diags([-np.ones(9), 2.5 * np.ones(10), -np.ones(9)], [-1, 0, 1]).tocoo()
    precond = JacobiPrecond({'dtype': tf.float64})
    precond.build_preconditioner(A.row, A.col, A.data, 10)
    cg      = ConjGrad({'use_graph_loop': True, 'toll': 1.0e-12})
    cg.set_matrix(tf.sparse.reorder(tf.sparse.SparseTensor(np.stack([A.row, A.col], axis=1).astype(np.int64), A.data, (10, 10))))
    cg.set_precond(precond)
    cg.set_RHS(tf.ones((10, 1), dtype=tf.float64))
    cg.set_X0(tf.zeros((10, 1), dtype=tf.float64))
    cg.solve()
    assert cg.converged()
    with pytest.raises(ValueError):
        precond.build_preconditioner(A.row, A.col, 0.0 * A.data, 10)
    cg.set_X0(tf.zeros((10, 1), dtype=tf.float64))
    with pytest.raises(RuntimeError, match='not set up'):
        cg.solve()
    assert not cg.converged()

    # a block preconditioner whose Schur part fails
    class Schur(AbstractPrecond):
        def __init__(self):
            self.fail = False
        def build_preconditioner(self, I, J, V, msize):
            if self.fail:
                raise FloatingPointError('schur set-up failed')
        def solve_precond_system(self, residual):
            return(-residual)
    schur = Schur()
    block = BlockPrecond(6, LUPrecond(), schur)
    M     = sp.coo_matrix(sp.random(8, 8, density=0.6, random_state=1).toarray() + np.diag(np.r_[np.full(6, 4.0), np.full(2, -1.0)]))
    block.build_preconditioner(M.row, M.col, M.data, 8)
    schur.fail = True
    with pytest.raises(FloatingPointError):
        block.update_preconditioner(M.row, M.col, 3.0 * M.data, 8)
    assert not block.ready()
    with pytest.raises(RuntimeError, match='not set up'):
        block.solve_precond_system(tf.ones((8, 1), dtype=tf.float64))

    # the reference residual of a solve that raised
    class Flaky(_Algebraic):
        fail = False
        def residual(self, U):
            if self.fail:
                raise FloatingPointError('residual failed')
            return(super().residual(U))
    problem = Flaky(lambda U: U**3 - 1.0, lambda U: 3.0 * U**2, n=6, coupling=0.1)
    newton  = Newton(problem, _linear(), {'toll': 0.0, 'toll_rel': 1.0e-10})
    U0      = tf.constant(np.full((6, 1), 2.0))
    newton.set_reference_residual(1.0e3)
    problem.fail = True
    with pytest.raises(FloatingPointError):
        newton.solve(U0)
    problem.fail = False
    newton.solve(U0)
    np.testing.assert_allclose(newton._target, 1.0e-10 * newton.residual_history()[0])

    # the border of a bordered line search that raised
    n, b, w = 20, np.ones((20, 1)), np.ones((1, 20)) / 20.0
    S       = sp.diags([-np.ones(n - 1), 2.5 * np.ones(n), -np.ones(n - 1)], [-1, 0, 1]).tocoo()
    order   = np.argsort(S.row * n + S.col)
    rows, cols = S.row[order], S.col[order]

    class Border:
        def __init__(self):
            self._lam = np.zeros(1)
        def size(self):
            return(1)
        def values(self):
            return(self._lam)
        def set_values(self, lam):
            self._lam = np.array(lam, dtype=np.float64)
        def residual(self, U):
            return(w @ U.numpy()[:, 0] - 0.3)
        def columns(self, U):
            return(-b)
        def rows(self, U):
            return(w.copy())
        def diagonal(self, U):
            return(np.zeros((1, 1)))
    border = Border()

    class Problem:
        calls = 0
        def size(self):
            return(n)
        def pattern(self):
            return(rows, cols)
        def residual(self, U):
            self.calls += 1
            if self.calls >= 2:
                raise FloatingPointError('mesh inverted')
            u = U.numpy()[:, 0]
            return(tf.constant((S @ u + u**3 - b[:, 0] * border.values()[0])[:, None]))
        def jacobian_values(self, U):
            J = (S + sp.diags(3.0 * U.numpy()[:, 0]**2)).tocsr()
            return(tf.constant(np.asarray(J[rows, cols]).ravel()))
        def matrix(self, values):
            return(CSRSparseMatrix(tf.sparse.SparseTensor(np.stack([rows, cols], 1).astype(np.int64), values, (n, n))))
    bordered = BorderedNewton(Problem(), GMRES({'maxiter': 100}), {'toll': 1.0e-10})
    bordered.set_border(border)
    with pytest.raises(FloatingPointError):
        bordered.solve(tf.zeros((n, 1), tf.float64))
    np.testing.assert_array_equal(border.values(), [0.0])


def test_what_a_set_up_in_place_or_an_error_leaves():
    """The graph loop of CG kept the preconditioner it traced: one built again in place took
    146 iterations where 5 are enough. A Jacobi build that failed (not on the diagonal)
    kept the old inverse, ready. An error in a later Newton iteration left the border at
    the value of an earlier one. A Jacobian addition given as a column broadcast to a
    square of the entries."""
    import scipy.sparse as sp
    from gpuSolve.linearsolvers import ConjGrad
    from gpuSolve.matrices.scalarForm import ScalarForm
    from gpuSolve.nonlinearsolvers import BorderedNewton
    n  = 400
    A  = (sp.diags(np.linspace(1.0, 1.0e4, n)) + sp.diags([-0.3 * np.ones(n - 1), -0.3 * np.ones(n - 1)], [-1, 1])).tocoo()
    At = tf.sparse.reorder(tf.sparse.SparseTensor(np.stack([A.row, A.col], 1).astype(np.int64), tf.constant(A.data), A.shape))
    for graph in (False, True):
        precond = JacobiPrecond({'dtype': tf.float64})
        precond.build_preconditioner(np.arange(n), np.arange(n), np.ones(n), n)
        cg      = ConjGrad({'precond': precond, 'use_graph_loop': graph, 'toll': 0.0, 'toll_rel': 1.0e-10, 'maxiter': 2000, 'check_every': 1})
        cg.set_matrix(At)
        cg.set_RHS(tf.ones((n, 1), dtype=tf.float64))
        cg.set_X0(tf.zeros((n, 1), dtype=tf.float64))
        cg.solve()
        assert cg.niters() > 100
        precond.build_preconditioner(A.row, A.col, A.data, n)
        cg.set_X0(tf.zeros((n, 1), dtype=tf.float64))
        cg.solve()
        assert cg.converged() and cg.niters() < 10, (graph, cg.niters())
    with pytest.raises(ValueError):
        precond.build_preconditioner(A.row[:-5], A.col, A.data, n)
    assert not precond.ready()

    m, b, w = 20, np.ones((20, 1)), np.ones((1, 20)) / 20.0
    S       = sp.diags([-np.ones(m - 1), 2.5 * np.ones(m), -np.ones(m - 1)], [-1, 0, 1]).tocoo()
    order   = np.argsort(S.row * m + S.col)
    rows, cols = S.row[order], S.col[order]

    class Border:
        def __init__(self):
            self._lam = np.zeros(1)
        def size(self):
            return(1)
        def values(self):
            return(self._lam)
        def set_values(self, lam):
            self._lam = np.array(lam, dtype=np.float64)
        def residual(self, U):
            return(w @ U.numpy()[:, 0] - 0.3)
        def columns(self, U):
            return(-b)
        def rows(self, U):
            return(w.copy())
        def diagonal(self, U):
            return(np.zeros((1, 1)))
    border = Border()

    class Problem:
        calls = 0
        def size(self):
            return(m)
        def pattern(self):
            return(rows, cols)
        def residual(self, U):
            self.calls += 1
            if self.calls >= 3:
                raise FloatingPointError('mesh inverted')
            u = U.numpy()[:, 0]
            return(tf.constant((S @ u + u**3 - b[:, 0] * border.values()[0])[:, None]))
        def jacobian_values(self, U):
            J = (S + sp.diags(3.0 * U.numpy()[:, 0]**2)).tocsr()
            return(tf.constant(np.asarray(J[rows, cols]).ravel()))
        def matrix(self, values):
            return(CSRSparseMatrix(tf.sparse.SparseTensor(np.stack([rows, cols], 1).astype(np.int64), values, (m, m))))
    problem  = Problem()
    bordered = BorderedNewton(problem, GMRES({'maxiter': 100}), {'toll': 1.0e-10})
    bordered.set_border(border)
    with pytest.raises(FloatingPointError):
        bordered.solve(tf.zeros((m, 1), tf.float64))
    assert problem.calls == 3
    np.testing.assert_array_equal(border.values(), [0.0])

    space     = FunctionSpace(cube_mesh(2, 4), {'order': 1})
    assembler = NonlinearAssembler([space], ScalarForm(diffusion=1.0))
    values    = assembler.jacobian_values(np.zeros((space.size(), 1)))
    assembler.set_jacobian_addition(tf.reshape(values, (-1, 1)))
    np.testing.assert_allclose(assembler.jacobian_values(np.zeros((space.size(), 1))).numpy(), 2.0 * values.numpy(), rtol=1.0e-14)
    assembler.set_jacobian_addition(values[:-1])
    with pytest.raises(ValueError, match='values for'):
        assembler.jacobian_values(np.zeros((space.size(), 1)))


def test_entries_that_do_not_fit_leave_nothing_behind():
    """A block preconditioner given entries of different lengths raised before its parts
    were set up, and solved with the old matrix, ready. Fixed unknowns out of range: a
    negative one fixed the last unknown with no word, one too large left the new set with
    the mask of the old one. A matrix whose conversion raised left the old one to the
    next solve."""
    import scipy.sparse as sp
    from gpuSolve.linearsolvers import BlockPrecond, ConjGrad
    from gpuSolve.matrices.scalarForm import ScalarForm
    n, m  = 30, 10
    A     = sp.diags(np.linspace(2.0, 5.0, n)) + sp.diags([-np.ones(n - 1)], [1])
    B     = sp.random(n, m, density=0.3, random_state=1)
    K     = sp.bmat([[A, B], [B.T, -sp.eye(m)]]).tocoo()
    block = BlockPrecond(n, LUPrecond(), LUPrecond())
    block.build_preconditioner(K.row, K.col, K.data, n + m)
    with pytest.raises(ValueError):
        block.update_preconditioner(K.row, K.col[:-3], 3.0 * K.data, n + m)
    assert not block.ready()

    space     = FunctionSpace(cube_mesh(2, 4), {'order': 1})
    size      = space.size()
    assembler = NonlinearAssembler([space], ScalarForm(diffusion=1.0))
    assembler.set_fixed_dofs([0, 1])
    for wrong in ([2, 3, size + 5], [-1]):
        with pytest.raises(ValueError, match='fixed unknowns'):
            assembler.set_fixed_dofs(wrong)
        np.testing.assert_array_equal(assembler.fixed_dofs(), [0, 1])

    for kind in (ConjGrad, GMRES):
        solver = kind({})
        with pytest.raises(RuntimeError, match='no matrix'):
            solver.solve()


def test_fixed_unknowns_given_as_a_mask_or_out_of_range():
    """A mask of the fixed unknowns became the unknowns 0 and 1, and 2.7 became 2, with no
    word; MassSchur took the index -1 as the last unknown. The reactions of a boundary
    form alone are those of the full residual less the others."""
    from gpuSolve.linearsolvers import MassSchur
    from gpuSolve.matrices.scalarForm import ScalarForm
    space     = FunctionSpace(cube_mesh(2, 4), {'order': 1})
    assembler = NonlinearAssembler([space], ScalarForm(diffusion=1.0))
    mask      = np.zeros(space.size(), dtype=bool)
    mask[[5, 7]] = True
    for wrong in (mask, [2.7]):
        with pytest.raises(ValueError, match='indices'):
            assembler.set_fixed_dofs(wrong)
    assembler.set_fixed_dofs([])
    assert assembler.fixed_dofs().shape[0] == 0
    schur = MassSchur(space, 1.0)
    with pytest.raises(ValueError, match='fixed unknowns'):
        schur.set_fixed([-1])
    schur.set_fixed([])

    boundary  = ScalarForm(mass=2.0)
    assembler = NonlinearAssembler([space], ScalarForm(diffusion=1.0))
    assembler.add_boundary_form(boundary)
    U         = tf.constant(np.random.default_rng(2).normal(size=(space.size(), 1)))
    alone     = NonlinearAssembler([space], ScalarForm())
    alone.add_boundary_form(boundary)
    np.testing.assert_allclose(assembler.reactions(U, [boundary]).numpy(), alone.reactions(U).numpy(), rtol=1.0e-13, atol=1.0e-15)


def test_a_device_update_that_fails_and_inputs_of_another_type(monkeypatch):
    """An update of the element data that failed on the device was never repaired (a
    residual 25% away after the retry). MassSchur and PCDSchur took a mask or -1 as other
    unknowns. A float32 assembler refused float64 values, and MassSchur in float32 could
    not be built. The derivative of the global terms keeps the free entries only."""
    import scipy.sparse as sp
    import gpuSolve.matrices.nonlinearAssembler as assembly
    from gpuSolve.linearsolvers import MassSchur
    from gpuSolve.matrices.abstractForm import AbstractForm
    from gpuSolve.matrices.scalarForm import ScalarForm

    class Weighted(AbstractForm):
        def __init__(self, n):
            self.k = np.ones(n)
        def element_data(self):
            return({'k': self.k})
        def residual(self, fields, old, x, data, params):
            u, du = fields[0]
            return({0: (None, data['k'][:, None, None, None] * du)})
        def tangent(self, fields, old, x, data, params):
            u, du = fields[0]
            eye   = tf.eye(du.shape[-1], dtype=u.dtype)
            one   = tf.ones_like(u)
            return({(0, 0): (None, None, None, (data['k'][:, None, None] * one)[..., None, None, None] * eye[None, None, None, :, None, :])})
    space  = FunctionSpace(cube_mesh(2, 4), {'order': 1})
    form   = Weighted(space.vertices().shape[0])
    U      = tf.constant(np.random.default_rng(0).normal(size=(space.size(), 1)))
    device = NonlinearAssembler([space], form, {'device_arrays': True, 'batch': 10})
    device.residual(U)
    form.k = 2.0 * np.ones(space.vertices().shape[0])
    constant = tf.constant
    calls    = {'n': 0}

    def flaky(*args, **kwargs):
        calls['n'] += 1
        if calls['n'] == 3:
            raise MemoryError('no memory on the device')
        return(constant(*args, **kwargs))
    monkeypatch.setattr(assembly.tf, 'constant', flaky)
    with pytest.raises(MemoryError):
        device.update_element_data()
    monkeypatch.setattr(assembly.tf, 'constant', constant)
    device.update_element_data()
    reference = NonlinearAssembler([space], form, {'batch': 10})
    np.testing.assert_allclose(device.residual(U).numpy(), reference.residual(U).numpy(), rtol=1.0e-14, atol=1.0e-14)

    mask = np.zeros(space.size(), dtype=bool)
    mask[[5, 7]] = True
    schur = MassSchur(space, 1.0)
    for wrong in (mask, [2.7], [-1]):
        with pytest.raises(ValueError, match='fixed unknowns'):
            schur.set_fixed(wrong)

    single = NonlinearAssembler([space], ScalarForm(diffusion=1.0), {'dtype': tf.float32})
    assert single.residual(U).dtype == tf.float32
    assert single.jacobian_values(U).dtype == tf.float32
    single = MassSchur(space, 1.0, {'dtype': tf.float32})
    # a residual of another precision comes back in it (BlockPrecond gives float64)
    r      = tf.constant(np.random.default_rng(1).normal(size=(space.size(), 1)))
    z      = single.solve_precond_system(r)
    assert z.dtype == tf.float64
    np.testing.assert_allclose(z.numpy(), MassSchur(space, 1.0).solve_precond_system(r).numpy(), rtol=1.0e-4, atol=1.0e-5)

    # a float32 start of a float64 problem: the corrections come in float64 (it failed at
    # U + s D)
    newton = Newton(NonlinearAssembler([space], ScalarForm(mass=1.0, diffusion=1.0)),
                    GMRES({'precond': JacobiPrecond()}))
    assert newton.solve(tf.ones((space.size(), 1), dtype=tf.float32)).dtype == tf.float64
    assert newton.converged()

    # a set of fixed unknowns whose set-up fails leaves the old one whole (the new set
    # with the identity rows of the old: a Newton correction moved an imposed unknown)
    fixed = NonlinearAssembler([space], ScalarForm(diffusion=1.0))
    fixed.set_fixed_dofs([0, 1, 2])
    J     = fixed.jacobian_values(U).numpy()
    calls = {'n': 0}

    def second(*args, **kwargs):
        calls['n'] += 1
        if calls['n'] == 2:
            raise MemoryError('no memory on the device')
        return(constant(*args, **kwargs))
    monkeypatch.setattr(assembly.tf, 'constant', second)
    with pytest.raises(MemoryError):
        fixed.set_fixed_dofs([0, 1, 2, 10, 11])
    monkeypatch.setattr(assembly.tf, 'constant', constant)
    np.testing.assert_array_equal(fixed.fixed_dofs(), [0, 1, 2])
    np.testing.assert_array_equal(fixed.jacobian_values(U).numpy(), J)

    n      = space.size()
    part   = sp.random(n, n, density=0.2, random_state=3)
    double = NonlinearAssembler([space], ScalarForm(diffusion=1.0))
    double.add_global_term(lambda U: tf.zeros((n, 1), tf.float64), lambda U: part)
    double.set_fixed_dofs(np.arange(0, n, 3))
    free   = np.ones(n)
    free[::3] = 0.0
    J      = double.extra_jacobian(U)
    np.testing.assert_array_equal(tf.sparse.to_dense(J).numpy(), (sp.diags(free) @ part @ sp.diags(free)).toarray())


def test_a_boundary_form_or_an_update_that_fails_leaves_nothing_half_done(monkeypatch):
    """A boundary form that failed at its second group left the first one (half the
    boundary in the residual, twice some facets when it was added again); an update of
    the element data that failed at a later group left the earlier ones with the new data.
    A problem without dtype() took a float32 start in float32."""
    from tensorflow.python.ops.linalg.sparse.sparse_csr_matrix_ops import CSRSparseMatrix
    from gpuSolve.matrices.abstractForm import AbstractForm

    class Flux(AbstractForm):
        def __init__(self):
            self.k     = 1.0
            self.calls = 0
        def element_data(self):
            self.calls += 1
            if self.k < 0.0 and self.calls == 2:
                raise MemoryError('no memory')
            return({'k': np.full(self.n, self.k)})
        def residual(self, fields, old, x, data, params):
            u = fields[0][0]
            return({0: (u * 0.0 + data['k'][:, None, None], None)})
        def tangent(self, fields, old, x, data, params):
            u = fields[0][0]
            return({(0, 0): (0.0 * tf.ones_like(u)[..., None], None, None, None)})
    space = FunctionSpace(cube_mesh(2, 4, 0.0), {'order': 1})
    U     = np.zeros((space.size(), 1))
    base  = NonlinearAssembler([space], NonlinearDiffusion())
    zero  = base.residual(U)
    base.jacobian_values(U)
    flux  = Flux()
    flux.n = space.vertices().shape[0]
    size  = NonlinearAssembler._NonlinearAssembler__batch_size
    calls = {'n': 0}

    def flaky(self, nq):
        calls['n'] += 1
        if calls['n'] == 2:
            raise MemoryError('no memory')
        return(size(self, nq))
    monkeypatch.setattr(NonlinearAssembler, '_NonlinearAssembler__batch_size', flaky)
    with pytest.raises(MemoryError):
        base.add_boundary_form(flux)
    monkeypatch.setattr(NonlinearAssembler, '_NonlinearAssembler__batch_size', size)
    np.testing.assert_allclose(base.residual(U).numpy(), zero.numpy(), atol=1.0e-14)
    base.add_boundary_form(flux)
    np.testing.assert_allclose(float(tf.reduce_sum(base.residual(U) - zero)), 4.0, rtol=1.0e-13)
    # a later group that fails: none takes the new data
    flux.k, flux.calls = -1.0, 0
    with pytest.raises(MemoryError):
        base.update_element_data()
    np.testing.assert_allclose(float(tf.reduce_sum(base.residual(U) - zero)), 4.0, rtol=1.0e-13)

    n     = 5
    index = np.arange(n)

    class Cube:
        def residual(self, U):
            return(tf.cast(U, tf.float64)**3 - 1.0)
        def jacobian_values(self, U):
            return(tf.reshape(3.0 * tf.cast(U, tf.float64)**2, (-1,)))
        def pattern(self):
            return((index, index))
        def matrix(self, values):
            return(CSRSparseMatrix(tf.sparse.SparseTensor(np.stack([index, index], 1).astype(np.int64), values, (n, n))))
        def size(self):
            return(n)
    class Follows(Cube):
        # a residual in the precision of U: the start is cast to dtype() before it
        def residual(self, U):
            return(U**3 - 1.0)
        def dtype(self) -> tf.DType:
            return(tf.float64)
    for problem in (Cube(), Follows()):
        for kind in (Newton, Broyden):
            solved = kind(problem, GMRES()).solve(tf.fill((n, 1), tf.constant(2.0, tf.float32)))
            assert solved.dtype == tf.float64
            np.testing.assert_allclose(solved.numpy(), 1.0, rtol=1.0e-6)


def test_the_tolerances_of_the_linear_solver_are_given_back():
    """Newton left toll 0 and its last toll_rel in a linear solver shared with other solves."""
    n      = 6
    exact  = 1.0 + 0.1 * np.arange(n)[:, None]
    b      = exact**3 + exact + 0.2 * np.vstack([exact[1:], [[0.0]]])
    prob   = _Algebraic(lambda u: u**3 + u - b, lambda u: 3 * u**2 + 1.0, n, coupling=0.2)
    linear = _linear()
    linear.set_toll(1.0e-5)
    linear.set_toll_rel(0.0)
    solver = Newton(prob, linear, {'toll': 1.0e-12, 'toll_rel': 0.0})
    solver.solve(tf.zeros((n, 1), tf.float64))
    assert solver.converged()
    assert (linear.toll(), linear.toll_rel()) == (1.0e-5, 0.0)


def test_the_same_border_given_again_keeps_its_warm_columns():
    """ElasticitySolver gives its border at each step and None after it: the warm columns
    were dropped at every step (the first column of a step 17 GMRES iterations, not 10)."""
    from gpuSolve.nonlinearsolvers import BorderedNewton
    solver = BorderedNewton(None, GMRES({}), {'warm_columns': True})
    border, other = object(), object()
    solver.set_border(border)
    solver._columns = tf.ones((3, 1), tf.float64)
    solver.set_border(None)
    solver.set_border(border)
    assert solver._columns is not None
    solver.set_border(other)
    assert solver._columns is None


def test_one_build_of_amg_counts_one_set_up_and_a_nan_rhs_is_not_zero():
    """An update of AMG that had to build counted 2 set-ups. A NaN right-hand side could
    pass the test of a zero one (a maximum of NaN depends on the device)."""
    import scipy.sparse as sp
    A    = _anisotropic(8, 1.0, 1.0).tocoo()
    amg  = AMGPrecond({'dtype': tf.float64})
    amg.update_preconditioner(A.row, A.col, A.data, A.shape[0])
    assert amg.setups() == 1
    amg.update_preconditioner(A.row, A.col, A.data, A.shape[0])
    assert amg.setups() == 2
    n      = 50
    B      = sp.diags([-np.ones(n - 1), 4.0 * np.ones(n), -np.ones(n - 1)], [-1, 0, 1]).tocoo()
    linear = GMRES({'maxiter': 100, 'restart': 50})
    newton = Newton(_Pattern(B), linear, {})
    values = tf.constant(B.data, dtype=tf.float64)
    newton._values = values
    linear.set_matrix(tf.sparse.SparseTensor(np.stack([B.row, B.col], axis=1).astype(np.int64), values, B.shape))
    rhs    = np.zeros((n, 1))
    rhs[3] = np.nan
    newton._solve_linear(tf.constant(rhs), 1.0e-6)
    # a failed solve, not the solution 0 of a zero right-hand side
    assert not linear.converged()
