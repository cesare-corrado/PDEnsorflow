#!/usr/bin/env python
"""
    Tier-1 unit test for gpuSolve.linearsolvers.AMGPrecond and LUPrecond.

    Copyright 2022-2023 Cesare Corrado (c.corrado@imperial.ac.uk)
"""
import os
os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '2')

import itertools
import numpy as np
import scipy.sparse as sp
import scipy.sparse.csgraph as csgraph
import scipy.sparse.linalg as spla
import tensorflow as tf
import pytest

from gpuSolve.linearsolvers import GMRES, ConjGrad, JacobiPrecond, AMGPrecond, LUPrecond


def _poisson(n: int, neumann: bool = False) -> sp.csr_matrix:
    """5-point Laplacian on an n x n grid."""
    e = np.ones(n)
    D = sp.diags([-e[:-1], 2 * e, -e[:-1]], [-1, 0, 1]).tolil()
    if neumann:
        D[0, 0] = D[n - 1, n - 1] = 1.0
    return((sp.kron(sp.eye(n), D) + sp.kron(D, sp.eye(n))).tocsr())


def _elasticity(n: int, nu: float = 0.3) -> tuple:
    """3D linear elasticity, linear tetrahedra on the unit cube (n cells per side,
    six tetrahedra per cell), clamped on x = 0. Returns the matrix and the nodes."""
    grid  = np.arange((n + 1)**3).reshape((n + 1,) * 3)
    pts   = np.stack(np.meshgrid(*(np.linspace(0, 1, n + 1),) * 3, indexing='ij'), axis=-1).reshape(-1, 3)
    cells = np.stack(np.meshgrid(*(np.arange(n),) * 3, indexing='ij'), axis=-1).reshape(-1, 3)
    tets  = []
    for perm in itertools.permutations(range(3)):
        corner = [np.zeros(3, dtype=int)]
        for axis in perm:
            corner.append(corner[-1] + np.eye(3, dtype=int)[axis])
        tets.append(np.stack([grid[tuple((cells + c).T)] for c in corner], axis=1))
    tets  = np.concatenate(tets)
    edges = pts[tets[:, 1:]] - pts[tets[:, :1]]
    vol   = np.abs(np.linalg.det(edges)) / 6.0
    g     = np.linalg.inv(edges)
    grads = np.concatenate([-g.sum(axis=2, keepdims=True), g], axis=2)
    mu, lam = 0.5 / (1 + nu), nu / (1 + nu) / (1 - 2 * nu)
    eye   = np.eye(3)
    K     = (lam * np.einsum('eia,ejb->eaibj', grads, grads) + mu * np.einsum('eja,eib->eaibj', grads, grads)
             + mu * np.einsum('eka,ekb,ij->eaibj', grads, grads, eye)) * vol[:, None, None, None, None]
    dofs  = (3 * tets[:, :, None] + np.arange(3)).reshape(-1, 12)
    A     = sp.csr_matrix((K.ravel(), (np.repeat(dofs, 12, axis=1).ravel(), np.tile(dofs, (1, 12)).ravel())))
    free  = np.repeat(pts[:, 0] > 1.0e-9, 3).astype(float)
    return((sp.diags(free) @ A @ sp.diags(free) + sp.diags(1.0 - free)).tocsr(), pts)


def _rigid_modes(x: np.ndarray) -> np.ndarray:
    """The three translations and the three rotations."""
    B = np.zeros((x.shape[0], 3, 6))
    B[:, :, :3] = np.eye(3)
    for k in range(3):
        B[:, :, 3 + k] = np.cross(np.eye(3)[k], x - x.mean(axis=0))
    return(B.reshape(-1, 6))


def _build(precond, A):
    A = A.tocoo()
    precond.build_preconditioner(A.row, A.col, A.data, A.shape[0])
    return(precond)


def _solve(A, precond, b, dtype=tf.float64, cls=GMRES, rel=1.0e-8):
    solver = cls({'maxiter': 2000, 'toll': 0.0, 'toll_rel': rel, 'precond': precond})
    C      = A.tocoo()
    solver.set_matrix(tf.sparse.SparseTensor(np.stack([C.row, C.col], axis=1).astype(np.int64),
                                             tf.constant(C.data, dtype=dtype), C.shape))
    solver.set_RHS(tf.constant(b, dtype=dtype))
    solver.set_X0(tf.zeros(b.shape, dtype=dtype))
    solver.solve()
    return(solver.X().numpy(), solver._niters)


def _rhs(n: int) -> np.ndarray:
    return(np.random.default_rng(0).standard_normal((n, 1)))


def test_amg_iterations_do_not_grow_with_the_mesh():
    count = []
    for n in (32, 64, 128):
        A     = _poisson(n)
        b     = _rhs(A.shape[0])
        x, it = _solve(A, _build(AMGPrecond({'dtype': tf.float64}), A), b)
        assert np.linalg.norm(b - A @ x) < 1.5e-8 * np.linalg.norm(b)
        count.append(it)
    assert max(count) <= 15 and count[-1] - count[0] <= 4, count
    _, jacobi = _solve(_poisson(32), _build(JacobiPrecond({'dtype': tf.float64}), _poisson(32)), _rhs(32**2))
    assert jacobi > 5 * count[0]


def test_amg_is_symmetric_positive_definite_and_works_with_cg():
    """CG needs a symmetric positive definite preconditioner."""
    A    = _poisson(40)
    amg  = _build(AMGPrecond({'dtype': tf.float64, 'coarse_size': 50}), A)
    assert len(amg.sizes()) >= 3
    rng  = np.random.default_rng(1)
    X    = rng.standard_normal((A.shape[0], 6))
    MX   = np.hstack([amg.solve_precond_system(tf.constant(X[:, i:i + 1])).numpy() for i in range(6)])
    G    = X.T @ MX
    np.testing.assert_allclose(G, G.T, rtol=0.0, atol=1.0e-12 * np.abs(G).max())
    assert np.linalg.eigvalsh(0.5 * (G + G.T)).min() > 0.0
    b     = _rhs(A.shape[0])
    for dtype, rel in ((tf.float64, 1.0e-9), (tf.float32, 1.0e-5)):
        x, it = _solve(A, _build(AMGPrecond({'dtype': dtype}), A), b, dtype=dtype, cls=ConjGrad, rel=rel)
        assert it <= 20
        assert np.linalg.norm(b - A @ x) < 20.0 * rel * np.linalg.norm(b)


def test_amg_elasticity_needs_the_rotations():
    A, pts = _elasticity(10)
    # the test matrix itself: free of energy for a rigid motion, away from the clamp
    modes  = _rigid_modes(pts)
    inner  = np.repeat(pts[:, 0] > 0.15, 3)
    assert np.abs((A @ modes)[inner]).max() < 1.0e-12
    b      = _rhs(A.shape[0])
    count  = {}
    for name, B in (('translations', None), ('rigid', modes)):
        x, count[name] = _solve(A, _build(AMGPrecond({'dtype': tf.float64, 'block_size': 3, 'near_nullspace': B}), A), b)
        assert np.linalg.norm(b - A @ x) < 1.5e-8 * np.linalg.norm(b)
    assert count['rigid'] <= 15
    assert count['rigid'] < count['translations']


def test_aggregates_and_tentative_prolongator():
    """Every connected node is in one aggregate of nodes within distance 2 of
    its root, and the piecewise prolongator reproduces the near-kernel."""
    A, pts    = _elasticity(6)
    B         = _rigid_modes(pts)
    C         = AMGPrecond._strength(A.tobsr((3, 3)), 0.08)
    agg, nagg = AMGPrecond._aggregate(C)
    active    = np.diff(C.indptr) > 0
    assert np.all(agg[~active] == -1) and np.any(~active)
    assert np.array_equal(np.unique(agg[active]), np.arange(nagg))
    dist = csgraph.shortest_path(C, unweighted=True)
    for a in range(nagg):
        members = np.flatnonzero(agg == a)
        assert dist[np.ix_(members, members)].max(axis=1).min() <= 2
    T, Bc  = AMGPrecond._tentative(agg, nagg, B, 3)
    inside = np.repeat(active, 3)
    np.testing.assert_allclose((T @ Bc)[inside], B[inside], atol=1.0e-12)
    gram   = (T.T @ T).toarray()
    np.testing.assert_allclose(gram, np.diag(np.diag(gram)), atol=1.0e-12)


@pytest.mark.parametrize('nthreads', [1, 4])
def test_amg_update_recomputes_every_level(nthreads):
    """After an update with new values the coarse matrices are the Galerkin
    products of the new matrix, computed here densely, and the preconditioner
    is as good as one built from scratch."""
    A, pts = _elasticity(9, nu=0.2)
    config = {'dtype': tf.float64, 'block_size': 3, 'near_nullspace': _rigid_modes(pts),
              'coarse_size': 100, 'nthreads': nthreads}
    amg    = _build(AMGPrecond(config), A)
    Anew   = _elasticity(9, nu=0.35)[0]
    C      = Anew.tocoo()
    amg.update_preconditioner(C.row, C.col, C.data, C.shape[0])
    expect = Anew.toarray()
    assert len(amg._levels) >= 2
    for lvl in amg._levels:
        v = np.random.default_rng(2).standard_normal((expect.shape[0], 1))
        w = tf.raw_ops.SparseMatrixMatMul(a=lvl['A'], b=tf.constant(v)).numpy()
        np.testing.assert_allclose(w, expect @ v, atol=1.0e-11 * np.abs(w).max())
        P      = lvl['P_host'].toarray()
        expect = P.T @ expect @ P
        expect[np.diag_indices_from(expect)] += np.diag(expect) == 0.0
    np.testing.assert_allclose(amg._coarse_inverse.numpy() @ expect, np.eye(expect.shape[0]), atol=1.0e-8)
    b     = _rhs(A.shape[0])
    x, it = _solve(Anew, amg, b)
    assert np.linalg.norm(b - Anew @ x) < 1.5e-8 * np.linalg.norm(b)
    _, rebuilt = _solve(Anew, _build(AMGPrecond(config), Anew), b)
    print('iterations: refreshed {} rebuilt {}'.format(it, rebuilt))
    assert it <= rebuilt + 3


def test_amg_singular_neumann_problem():
    A     = _poisson(40, neumann=True)
    assert np.abs(A @ np.ones(A.shape[0])).max() < 1.0e-13
    b     = _rhs(A.shape[0])
    b    -= b.mean()
    x, it = _solve(A, _build(AMGPrecond({'dtype': tf.float64}), A), b)
    assert it <= 15 and np.linalg.norm(b - A @ x) < 1.5e-8 * np.linalg.norm(b)


def test_amg_on_a_matrix_that_cannot_be_coarsened():
    """A diagonal matrix has no connections: the smoother solves it alone."""
    A     = sp.diags(np.linspace(1.0, 9.0, 800)).tocsr()
    amg   = _build(AMGPrecond({'dtype': tf.float64}), A)
    assert amg.sizes() == [800]
    b     = _rhs(800)
    x, it = _solve(A, amg, b)
    assert it <= 10 and np.linalg.norm(b - A @ x) < 1.5e-8 * np.linalg.norm(b)


def test_amg_refuses_what_it_cannot_do():
    with pytest.raises(ValueError, match='block size'):
        _build(AMGPrecond({'block_size': 3}), _poisson(25))
    saddle = sp.bmat([[_poisson(25), np.ones((625, 1))], [np.ones((1, 625)), None]]).tocsr()
    with pytest.raises(ValueError, match='zero on the diagonal'):
        _build(AMGPrecond(), saddle)
    with pytest.raises(ValueError, match='smoother'):
        AMGPrecond({'smoother': 'gauss_seidel'})


def _cg(A, precond, b, graph, dtype=tf.float64, rel=1.0e-9, solver=None):
    """One ConjGrad solve with either of its two loops."""
    if solver is None:
        solver = ConjGrad({'maxiter': 2000, 'toll': 0.0, 'toll_rel': rel, 'precond': precond})
        solver.set_use_graph_loop(graph)
    C = A.tocoo()
    solver.set_matrix(tf.sparse.SparseTensor(np.stack([C.row, C.col], axis=1).astype(np.int64),
                                             tf.constant(C.data, dtype=dtype), C.shape))
    solver.set_RHS(tf.constant(b, dtype=dtype))
    solver.set_X0(tf.zeros(b.shape, dtype=dtype))
    solver.solve()
    return(solver.X().numpy(), int(solver.niters()), solver)


@pytest.mark.parametrize('graph', [False, True], ids=['per_iteration', 'graph'])
@pytest.mark.parametrize('name', ['amg', 'lu'])
def test_conjugate_gradient_with_every_preconditioner(name, graph):
    """Diffusion, the matrix of a heat step and elasticity, with both loops of
    ConjGrad."""
    stiff, pts = _elasticity(6)
    poisson    = _poisson(40)
    heat       = (sp.eye(poisson.shape[0]) + 5.0 * poisson).tocsr()
    for A, config in ((poisson, {}), (heat, {}), (stiff, {'block_size': 3, 'near_nullspace': _rigid_modes(pts)})):
        b        = _rhs(A.shape[0])
        exact    = spla.spsolve(A.tocsc(), b)[:, None]
        precond  = LUPrecond() if name == 'lu' else AMGPrecond({'dtype': tf.float64, 'coarse_size': 60, **config})
        x, it, _ = _cg(A, _build(precond, A), b, graph)
        np.testing.assert_allclose(x, exact, rtol=0.0, atol=1.0e-6 * np.abs(exact).max())
        _, plain, _ = _cg(A, _build(JacobiPrecond({'dtype': tf.float64}), A), b, graph)
        # ConjGrad tests the convergence every 5 iterations, so 5 is its minimum
        assert it <= (5 if name == 'lu' else 25) and it < plain, (it, plain)


@pytest.mark.parametrize('graph', [False, True], ids=['per_iteration', 'graph'])
@pytest.mark.parametrize('name', ['amg', 'lu'])
def test_conjugate_gradient_uses_an_updated_preconditioner(name, graph):
    """The same solver, after its matrix and its preconditioner have changed: a
    compiled loop must not go on with the old one."""
    A        = _poisson(30)
    scale    = sp.diags(np.where(np.arange(900) % 30 < 15, 1.0, 30.0))
    Anew     = (scale @ A @ scale).tocsr()
    b        = _rhs(900)
    make     = {'amg': lambda: AMGPrecond({'dtype': tf.float64, 'coarse_size': 60}), 'lu': LUPrecond}[name]
    precond  = _build(make(), A)
    _, _, cg = _cg(A, precond, b, graph)
    C        = Anew.tocoo()
    precond.update_preconditioner(C.row, C.col, C.data, C.shape[0])
    x, again, _ = _cg(Anew, None, b, graph, solver=cg)
    exact    = spla.spsolve(Anew.tocsc(), b)[:, None]
    np.testing.assert_allclose(x, exact, rtol=0.0, atol=1.0e-6 * np.abs(exact).max())
    other    = _build(make(), A)
    other.update_preconditioner(C.row, C.col, C.data, C.shape[0])
    _, fresh, _ = _cg(Anew, other, b, graph)
    assert again == fresh


@pytest.mark.parametrize('symmetric', [False, True])
def test_lu_solves_in_one_iteration(symmetric):
    """Non-symmetric and saddle-point matrices; the factors of a nearby matrix
    remain a good preconditioner."""
    rng = np.random.default_rng(3)
    K   = _poisson(12) + sp.diags(rng.uniform(0.0, 0.5, 143), 1)
    G   = sp.csr_matrix(rng.standard_normal((20, 144)))
    for A in (K.tocsr(), sp.bmat([[K, G.T], [G, None]]).tocsr()):
        b     = _rhs(A.shape[0])
        lu    = _build(LUPrecond({'symmetric_pattern': symmetric}), A)
        x, it = _solve(A, lu, b, rel=1.0e-10)
        assert it == 1
        np.testing.assert_allclose(x[:, 0], spla.spsolve(A.tocsc(), b), rtol=1.0e-7, atol=1.0e-9)
        near  = (A + sp.diags(0.01 * np.asarray(np.abs(A).sum(axis=1)).ravel())).tocsr()
        _, it = _solve(near, lu, b, rel=1.0e-10)
        assert 1 < it <= 25
        C     = near.tocoo()
        lu.update_preconditioner(C.row, C.col, C.data, C.shape[0])
        assert _solve(near, lu, b, rel=1.0e-10)[1] == 1


def test_lu_reports_a_singular_matrix():
    with pytest.raises(RuntimeError, match='singular'):
        _build(LUPrecond(), sp.csr_matrix(np.diag([1.0, 0.0, 2.0])) + sp.csr_matrix((3, 3)))


def _convection_diffusion(n: int, peclet: float) -> sp.csr_matrix:
    """the Laplacian of _poisson and a central difference of a convection along x, of mesh
    Peclet number peclet = u h / (2 D)"""
    e = np.ones(n)
    C = sp.diags([-e[:-1], e[:-1]], [-1, 1]) * peclet
    return((_poisson(n) + sp.kron(sp.eye(n), C)).tocsr())


@pytest.mark.parametrize('peclet', [0.5, 2.4, 5.0])
def test_amg_jacobi_smoother_where_convection_dominates(peclet):
    """The eigenvalues of D^-1 A are complex: the Chebyshev smoother amplifies the error
    (2.2 times per step at 2.4) and GMRES stalled from a mesh Peclet number of 1.5 on.
    One damped Jacobi sweep converged in 27, 49 and 89 iterations."""
    A     = _convection_diffusion(60, peclet)
    b     = _rhs(A.shape[0])
    x, it = _solve(A, _build(AMGPrecond({'dtype': tf.float64, 'smoother': 'jacobi'}), A), b)
    print('mesh Peclet', peclet, 'GMRES iterations with the Jacobi smoother', it)
    assert np.linalg.norm(b - A @ x) < 1.5e-8 * np.linalg.norm(b) and it < 150


@pytest.mark.parametrize('scale', [1.0, 1.0e-4])
def test_amg_auto_smoother_does_not_depend_on_the_units(scale):
    """The fixed unknowns of an assembled matrix keep a unit row: with ||A - A^T|| /
    ||A + A^T|| they made a matrix scaled by 1e-4 look symmetric (0.0013 at a mesh Peclet
    number of 2.4, 0.75 unscaled), and the Chebyshev smoother stalled. The measure of
    'auto' is the same at every scale (0.754), and so are the smoother and the
    iterations."""
    n     = 60
    A     = _convection_diffusion(n, 2.4)
    edge  = np.zeros((n, n), dtype=bool)
    edge[[0, -1], :] = edge[:, [0, -1]] = True
    keep  = sp.diags((~edge.ravel()).astype(np.float64))
    A     = (keep @ (scale * A) @ keep + sp.diags(edge.ravel().astype(np.float64))).tocsr()
    b     = keep @ _rhs(A.shape[0]) * scale
    ratio = AMGPrecond.asymmetry_of(A)
    precond = _build(AMGPrecond({'dtype': tf.float64, 'smoother': 'auto'}), A)
    x, it = _solve(A, precond, b)
    print('scale', scale, 'asymmetry', ratio, 'Jacobi', precond._jacobi, 'GMRES iterations', it)
    np.testing.assert_allclose(ratio, 0.754, atol=0.002)
    assert precond._jacobi and it < 80
    assert np.linalg.norm(b - A @ x) < 1.5e-8 * np.linalg.norm(b)


@pytest.mark.parametrize('peclet', [0.0, 0.1, 2.4])
def test_amg_auto_smoother_follows_the_asymmetry(peclet):
    """'auto': the Chebyshev smoother on a matrix close to symmetric (an asymmetry of 0 and
    0.03), the Jacobi one far from it (0.75): the iterations of the better of the two."""
    A     = _convection_diffusion(60, peclet)
    b     = _rhs(A.shape[0])
    its   = {}
    for smoother in ('chebyshev', 'jacobi', 'auto'):
        precond = _build(AMGPrecond({'dtype': tf.float64, 'smoother': smoother}), A)
        x, its[smoother] = _solve(A, precond, b, rel=1.0e-8)
    print('mesh Peclet', peclet, 'GMRES iterations', its)
    assert np.linalg.norm(b - A @ x) < 1.5e-8 * np.linalg.norm(b)
    assert its['auto'] == (its['jacobi'] if peclet > 1.0 else its['chebyshev'])
    assert its['auto'] == min(its['chebyshev'], its['jacobi'])


def test_amg_after_a_failed_build_fails_again():
    """A build that failed (a zero on the diagonal) kept the size of the matrix: the next
    update took the fine matrix for the coarsest one and inverted it, dense."""
    n = 20
    T = sp.diags([-np.ones(n - 1), 2.0 * np.ones(n), -np.ones(n - 1)], [-1, 0, 1])
    A = (sp.kron(sp.eye(n), T) + sp.kron(T, sp.eye(n))).tolil()
    A[5, 5] = 0.0
    A = A.tocoo()
    A.eliminate_zeros()
    P = AMGPrecond({'dtype': tf.float64, 'coarse_size': 50})
    for build in (P.build_preconditioner, P.update_preconditioner):
        with pytest.raises(ValueError, match='zero on the diagonal'):
            build(A.row, A.col, A.data, n * n)
        assert P.sizes() == []
