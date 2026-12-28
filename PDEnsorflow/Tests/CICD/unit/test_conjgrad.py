#!/usr/bin/env python
"""
    Tier-1 unit test for gpuSolve.linearsolvers.ConjGrad (Jacobi-preconditioned).

    Method (mirrors DEVTESTS/ConjugateGradients/ConjugateGradients.py):
      1. assemble the FEM system matrix A = alpha*M + beta*K on a small mesh;
      2. prescribe a gold-truth solution x_star (all-ones, and a fixed random
         vector);
      3. build the right-hand side b = A x_star;
      4. solve A x = b from a zero initial guess and check that the solver
         recovers x_star, and drives the relative residual down, within
         tolerance.

    A well conditioned system (alpha = beta = 1) is used so the gold-truth
    solution is recovered tightly in float32. The tolerance passed to the solver
    is relative to ||b|| (ConjGrad's absolute test is on the preconditioned
    residual norm internally). A second test drives the same solves through
    ConjGrad's own relative tolerance (toll=0, toll_rel=1e-6) instead of the
    external scaling, guarding the relative-stopping path. This also guards
    against a regression of the JacobiPrecond._V drop (build_preconditioner
    must populate self._V).

    Every test runs twice, with traced kernels (the solver's normal mode) and
    with tf.config.run_functions_eagerly(True): the CG kernels return r and p
    to the caller instead of storing them, and must give the same solve both
    ways.

    Copyright 2022-2023 Cesare Corrado (c.corrado@imperial.ac.uk)
"""
import os
os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '2')

import numpy as np
import tensorflow as tf
import pytest

from gpuSolve.entities.triangulation import Triangulation
from gpuSolve.entities.materialproperties import MaterialProperties
from gpuSolve.matrices.globalMatrices import compute_coo_pattern
from gpuSolve.matrices.localMass import localMass
from gpuSolve.matrices.localStiffness import localStiffness
from gpuSolve.matrices.globalMatrices import assemble_matrices_dict, csr_axpby
from gpuSolve.linearsolvers.conjgrad import ConjGrad
from gpuSolve.linearsolvers.jacobi_precond import JacobiPrecond


@pytest.fixture(scope='module', autouse=True, params=[False, True], ids=['traced', 'eager'])
def _execution_mode(request):
    """Run the module with traced kernels, then eagerly. Set in fixture *setup*
    (not at import time) so it holds whatever eager state another module left
    behind, then restore it."""
    prev = tf.config.functions_run_eagerly()
    tf.config.run_functions_eagerly(request.param)
    yield
    tf.config.run_functions_eagerly(bool(prev))


def _dfmass(elemtype: str, iElem: int, domain: Triangulation, matprop: MaterialProperties):
    """Empty mass-property callback."""
    return(None)


def _sigma_tensor(elemtype: str, iElem: int, domain: Triangulation, matprop: MaterialProperties) -> np.ndarray:
    """Isotropic unit diffusion tensor for the stiffness matrix."""
    fib     = domain.Fibres()[iElem, :]
    rID     = domain.Elems()[elemtype][iElem, -1]
    sigma_l = matprop.ElementProperty('sigma_l', elemtype, iElem, rID)
    sigma_t = matprop.ElementProperty('sigma_t', elemtype, iElem, rID)
    Sigma   = sigma_t * np.eye(3)
    for ii in range(3):
        for jj in range(3):
            Sigma[ii, jj] = Sigma[ii, jj] + (sigma_l - sigma_t) * fib[ii] * fib[jj]
    return(Sigma)


def _build_system_matrix(mesh_file: str, alpha: float, beta: float):
    """Assemble A = alpha*M + beta*K on mesh_file; return (A, npt)."""
    diffusl = {1: 1.0, 2: 1.0, 3: 1.0, 4: 1.0}
    diffust = {1: 1.0, 2: 1.0, 3: 1.0, 4: 1.0}

    domain = Triangulation()
    domain.readMesh(mesh_file)
    npt = domain.Pts().shape[0]

    materials = MaterialProperties()
    materials.add_element_property('sigma_l', 'region', diffusl)
    materials.add_element_property('sigma_t', 'region', diffust)
    materials.add_ud_function('mass', _dfmass)
    materials.add_ud_function('stiffness', _sigma_tensor)

    connectivity = domain.mesh_connectivity(False)
    pattern      = compute_coo_pattern(connectivity)
    lmatr        = {'mass': localMass, 'stiffness': localStiffness}
    matrices     = assemble_matrices_dict(lmatr, pattern, domain, materials, connectivity)

    A = csr_axpby(matrices['mass'], alpha, matrices['stiffness'], beta)
    materials.remove_all_element_properties()
    domain.release_connectivity()
    return(A, npt)


def _solve(A, B: tf.Tensor, npt: int, maxiter: int, toll: float, toll_rel: float = 0.0,
           use_graph_loop: bool = False):
    """Solve A x = B from a zero guess with a Jacobi-preconditioned CG.
    toll_rel is handed to ConjGrad through the config dict, so this also
    exercises the config-dict population of the new attribute.
    Returns (X, niters).
    """
    A_st    = A.to_sparse_tensor()
    solver  = ConjGrad({'maxiter': maxiter, 'toll': toll, 'toll_rel': toll_rel,
                        'verbose': False, 'use_graph_loop': use_graph_loop})
    assert solver.use_graph_loop() == use_graph_loop
    solver.set_matrix(A)
    precond = JacobiPrecond()
    precond.build_preconditioner(A_st.indices.numpy()[:, 0],
                                 A_st.indices.numpy()[:, 1],
                                 A_st.values.numpy(),
                                 int(A_st.dense_shape.numpy()[0]))
    solver.set_precond(precond)
    solver.set_X0(tf.zeros(shape=(npt, 1), dtype=tf.float32))
    solver.set_RHS(B)
    solver.solve()
    return(solver.X(), int(solver._niters))


@pytest.fixture(scope='module')
def system_matrix(data_dir):
    """Assemble A = M + K on the coarse square mesh once for the module."""
    mesh_file = os.path.join(data_dir, 'triangulated_square.pkl')
    A, npt    = _build_system_matrix(mesh_file, alpha=1.0, beta=1.0)
    return({'A': A, 'npt': npt})


@pytest.mark.parametrize('use_graph_loop', [False, True], ids=['per_iteration', 'graph_loop'])
@pytest.mark.parametrize('gold', ['ones', 'random'])
def test_cg_recovers_gold_solution(system_matrix, gold, use_graph_loop):
    """CG must recover a prescribed gold-truth solution x* from b = A x*."""
    A       = system_matrix['A']
    npt     = system_matrix['npt']
    maxiter = 1000

    if gold == 'ones':
        Xstar = np.ones(shape=(npt, 1), dtype=np.float32)
    else:
        rng   = np.random.default_rng(0)
        Xstar = rng.standard_normal(size=(npt, 1)).astype(np.float32)
    Xstar_tf = tf.constant(Xstar, dtype=tf.float32)

    # b = A x*
    B      = tf.raw_ops.SparseMatrixMatMul(a=A._matrix, b=Xstar_tf)
    b_norm = float(tf.norm(B))

    # ConjGrad's absolute convergence test is on the (preconditioned) residual
    # norm, so target a small residual relative to ||b|| by scaling the
    # tolerance from the outside.
    toll = 1.0e-6 * b_norm
    X, niters = _solve(A, B, npt, maxiter=maxiter, toll=toll, use_graph_loop=use_graph_loop)

    # relative residual ||A x - b|| / ||b|| and relative solution error
    AX      = tf.raw_ops.SparseMatrixMatMul(a=A._matrix, b=X)
    rel_res = float(tf.norm(AX - B) / b_norm)
    rel_err = float(tf.norm(X - Xstar_tf) / tf.norm(Xstar_tf))
    print('\n[CG {0}] npt={1} niters={2} rel_res={3:.3e} rel_err={4:.3e}'.format(
        gold, npt, niters, rel_res, rel_err))

    # Primary check: the solver recovers the gold-truth solution.
    assert niters < maxiter, 'CG hit maxiter ({0}) without converging'.format(maxiter)
    assert rel_err < 1.0e-3, 'gold-truth solution not recovered: rel_err={0:.3e}'.format(rel_err)
    # Loose residual sanity: for x*=ones, K annihilates the constant so ||b|| is
    # tiny and the recursively-updated CG residual drifts from the true residual
    # in float32 (true rel_res ~1e-3 while the solution itself is accurate to
    # ~3e-5). This bound only guards against gross non-convergence / divergence.
    assert rel_res < 1.0e-2, 'residual too large: rel_res={0:.3e}'.format(rel_res)


@pytest.mark.parametrize('use_graph_loop', [False, True], ids=['per_iteration', 'graph_loop'])
def test_cg_zero_system_stays_exact(system_matrix, use_graph_loop):
    """A zero right-hand side from a zero guess is already solved. The residual,
    the search direction and r.z are all exactly 0 on entry, so an unguarded
    alpha = r.z / p.Ap is 0/0 and writes NaN into X before the batched
    convergence check can stop the loop. This is what a pure-diffusion run
    meets on its first step, before any stimulus. X must stay exactly 0."""
    npt = system_matrix['npt']
    B   = tf.zeros(shape=(npt, 1), dtype=tf.float32)
    X, niters = _solve(system_matrix['A'], B, npt, maxiter=100, toll=1.0e-8,
                       use_graph_loop=use_graph_loop)
    assert np.all(np.isfinite(X.numpy())), 'CG turned a zero system into NaN'
    np.testing.assert_array_equal(X.numpy(), 0.0)
    assert niters < 100


@pytest.mark.parametrize('use_graph_loop', [False, True], ids=['per_iteration', 'graph_loop'])
@pytest.mark.parametrize('gold', ['ones', 'random'])
def test_cg_relative_tolerance(system_matrix, gold, use_graph_loop):
    """CG driven by its internal relative tolerance (toll=0, toll_rel=1e-6)
    must recover the gold-truth solution as tightly as the externally-scaled
    absolute run in test_cg_recovers_gold_solution."""
    A       = system_matrix['A']
    npt     = system_matrix['npt']
    maxiter = 1000

    if gold == 'ones':
        Xstar = np.ones(shape=(npt, 1), dtype=np.float32)
    else:
        rng   = np.random.default_rng(0)
        Xstar = rng.standard_normal(size=(npt, 1)).astype(np.float32)
    Xstar_tf = tf.constant(Xstar, dtype=tf.float32)

    # b = A x*
    B      = tf.raw_ops.SparseMatrixMatMul(a=A._matrix, b=Xstar_tf)
    b_norm = float(tf.norm(B))

    # toll=0 disables the absolute test, so the solver must stop on its own
    # relative test ||z|| < toll_rel * ||M^-1 b|| -- the scaling that
    # test_cg_recovers_gold_solution applies from the outside.
    X, niters = _solve(A, B, npt, maxiter=maxiter, toll=0.0, toll_rel=1.0e-6,
                       use_graph_loop=use_graph_loop)

    # relative residual ||A x - b|| / ||b|| and relative solution error
    AX      = tf.raw_ops.SparseMatrixMatMul(a=A._matrix, b=X)
    rel_res = float(tf.norm(AX - B) / b_norm)
    rel_err = float(tf.norm(X - Xstar_tf) / tf.norm(Xstar_tf))
    print('\n[CG rel {0}] npt={1} niters={2} rel_res={3:.3e} rel_err={4:.3e}'.format(
        gold, npt, niters, rel_res, rel_err))

    assert niters < maxiter, 'CG hit maxiter ({0}) without converging'.format(maxiter)
    assert rel_err < 1.0e-3, 'gold-truth solution not recovered: rel_err={0:.3e}'.format(rel_err)
    assert rel_res < 1.0e-2, 'residual too large: rel_res={0:.3e}'.format(rel_res)


def test_cg_defaults_to_the_eager_path():
    """The per-iteration eager path is the default (faster on meshes of 1M nodes
    and more); the graph loop is switched on explicitly for small meshes."""
    solver = ConjGrad()
    assert solver.use_graph_loop() is False
    solver.set_use_graph_loop(True)
    assert solver.use_graph_loop() is True


@pytest.mark.parametrize('use_graph_loop', [False, True], ids=['per_iteration', 'graph_loop'])
def test_cg_uses_the_matrix_assigned_last(use_graph_loop):
    """One solver, two matrices: the traced loop kept the first matrix as a
    constant and returned 1/2 for the second system instead of 1/4."""
    n      = 20
    index  = np.stack([np.arange(n), np.arange(n)], axis=1).astype(np.int64)
    solver = ConjGrad({'maxiter': 50, 'toll': 1.0e-6, 'use_graph_loop': use_graph_loop})
    for value in (2.0, 4.0):
        solver.set_matrix(tf.sparse.SparseTensor(index, tf.fill([n], value), (n, n)))
        solver.set_RHS(tf.ones((n, 1)))
        solver.set_X0(tf.zeros((n, 1)))
        solver.solve()
        np.testing.assert_allclose(solver.X().numpy(), 1.0 / value, rtol=1.0e-6)


@pytest.mark.parametrize('graph', [False, True])
def test_a_zero_right_hand_side_converges(graph):
    """With a zero right-hand side and no absolute tolerance both thresholds are zero: the
    loop tested residual < 0, ran to maxiter and reported a failure."""
    import scipy.sparse as sp
    from gpuSolve.linearsolvers import ConjGrad
    n = 100
    A = sp.diags([-np.ones(n - 1), 2.5 * np.ones(n), -np.ones(n - 1)], [-1, 0, 1]).tocoo()
    solver = ConjGrad({'maxiter': 200, 'toll': 0.0, 'toll_rel': 1.0e-6})
    solver.set_use_graph_loop(graph)
    solver.set_matrix(tf.sparse.SparseTensor(np.stack([A.row, A.col], axis=1).astype(np.int64), tf.constant(A.data), A.shape))
    solver.set_RHS(tf.zeros((n, 1), dtype=tf.float64))
    solver.set_X0(tf.zeros((n, 1), dtype=tf.float64))
    solver.solve()
    print('zero right-hand side, graph', graph, 'iterations', solver.niters())
    assert solver.converged() and solver.niters() <= 5
