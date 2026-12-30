#!/usr/bin/env python
"""
    Tier-1 unit test for gpuSolve.physics.fluids.

    Copyright 2022-2023 Cesare Corrado (c.corrado@imperial.ac.uk)
"""
import os
os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '2')

import numpy as np
import scipy.sparse.linalg as spla
import tensorflow as tf
import pytest

from nonlinear_helpers import cube_mesh, newton_order, scipy_jacobian
from gpuSolve.entities.boxmesh import box_mesh
from gpuSolve.entities.functionspace import FunctionSpace
from gpuSolve.matrices.nonlinearAssembler import NonlinearAssembler
from gpuSolve.matrices.referenceElement import quadrature, shape_functions
from gpuSolve.physics.fluids import NavierStokesForm, SlipWall


def _problem(mesh, form, **config):
    dim    = {'Trias': 2, 'Tetras': 3}[list(mesh.Elems())[0]]
    spaces = [FunctionSpace(mesh, {'order': 2, 'ncomp': dim}), FunctionSpace(mesh, {'order': 1})]
    form.set_element_size(np.full(spaces[0].vertices().shape[0], 0.2))
    return(NonlinearAssembler(spaces, form, {'quad_degree': 5, **config}))


def _newton(problem, U, toll=1.0e-11, maxiter=15):
    norms = []
    for _ in range(maxiter):
        R = problem.residual(U).numpy()
        norms.append(np.linalg.norm(R))
        if norms[-1] < toll:
            return(U, norms)
        U = U - spla.spsolve(scipy_jacobian(problem, U).tocsc(), R)[:, None]
    raise AssertionError(norms)


@pytest.mark.parametrize('dim', [2, 3])
@pytest.mark.parametrize('config', [{'mu': 0.3}, {'mu': 0.0, 'cs': 0.4, 'graddiv': 0.7},
                                    {'mu': 0.2, 'rho': 2.0, 'convection': 'convective', 'symmetric_stress': False},
                                    {'mu': 0.1, 'rho': 2.0, 'convection': 'conservative'}],
                         ids=['viscous', 'euler', 'plain', 'conservative'])
def test_jacobian(dim, config):
    form    = NavierStokesForm(config)
    problem = _problem(cube_mesh(dim, 2, distort=0.03), form)
    problem.add_boundary_form(SlipWall(3.0, form.rho(), form.divergence_factor(), form), lambda x: x[:, 0] > 1.0 - 1.0e-9)
    rng     = np.random.default_rng(0)
    U, V, A, B = rng.standard_normal((4, problem.size(), 1))
    form.set_time_scheme(0.1, 2)
    problem.set_old_states([A, B])
    JV      = scipy_jacobian(problem, U) @ V
    h       = 1.0e-6
    diff    = (problem.residual(U + h * V).numpy() - problem.residual(U - h * V).numpy()) / (2.0 * h)
    assert np.abs(JV - diff).max() < 1.0e-7 * np.abs(diff).max()


def test_smagorinsky_at_rest_is_finite():
    problem = _problem(cube_mesh(2, 2), NavierStokesForm({'mu': 0.0, 'cs': 0.1}))
    assert np.all(np.isfinite(scipy_jacobian(problem, np.zeros((problem.size(), 1))).data))


@pytest.mark.parametrize('dim', [2, 3])
def test_convection_conserves_the_energy(dim):
    """u . convection(u) = 0 for ANY velocity whose normal component is 0 on the
    boundary (skew form), also one that is not free of divergence; and with the
    slip wall for a velocity that crosses it. Not so without the skew term."""
    mesh = cube_mesh(dim, 2, distort=0.03)
    rng  = np.random.default_rng(1)
    work = {}
    for skew in (True, False):
        problem = _problem(mesh, NavierStokesForm({'mu': 0.0, 'convection': 'skew' if skew else 'convective'}), **{'quad_degree': 8})
        space   = problem.spaces()[0]
        U       = np.zeros((problem.size(), 1))
        U[:problem.offsets()[1]] = rng.standard_normal((problem.offsets()[1], 1))
        if skew:
            problem.add_boundary_form(SlipWall(0.0))
            work['leaking'] = float(tf.reduce_sum(problem.residual(U) * U))
            problem = _problem(mesh, NavierStokesForm({'mu': 0.0}), **{'quad_degree': 8})
        U[space.dofs(space.boundary_nodes())] = 0.0
        work[skew] = float(tf.reduce_sum(problem.residual(U) * U))
    assert abs(work[True]) < 1.0e-12 and abs(work['leaking']) < 1.0e-11 and abs(work[False]) > 1.0e-4, work


@pytest.mark.parametrize('dim', [2, 3])
def test_conservative_form_creates_no_momentum(dim):
    """The total force of div(u u) is the flux through the boundary, for ANY velocity, also
    one that is not free of divergence: zero once the wall term takes it away."""
    mesh  = cube_mesh(dim, 2, distort=0.03)
    total = {}
    for form in ('conservative', 'skew', 'convective'):
        flow    = NavierStokesForm({'mu': 0.0, 'rho': 1.7, 'convection': form})
        problem = _problem(mesh, flow, **{'quad_degree': 8})
        problem.add_boundary_form(SlipWall(0.0, 1.7, 1.0))
        U       = np.zeros((problem.size(), 1))
        U[:problem.offsets()[1]] = np.random.default_rng(1).standard_normal((problem.offsets()[1], 1))
        force   = problem.residual(U).numpy()[:problem.offsets()[1]].reshape(-1, dim)
        total[form] = np.abs(force.sum(axis=0)).max()
    assert total['conservative'] < 1.0e-11 and min(total['skew'], total['convective']) > 1.0e-2, total


def test_unknown_form_is_refused():
    with pytest.raises(ValueError, match='conservative'):
        NavierStokesForm({'convection': 'upwind'})


def test_poiseuille_flow_is_exact():
    """The parabolic profile and the linear pressure are in the Taylor-Hood space."""
    mesh    = box_mesh((6, 3), (2.0, 1.0))
    problem = _problem(mesh, NavierStokesForm({'mu': 0.1, 'rho': 2.0, 'symmetric_stress': False}))
    vel, pr = problem.spaces()
    x       = vel.coordinates()
    exact   = np.stack([x[:, 1] * (1.0 - x[:, 1]), np.zeros(x.shape[0])], axis=1)
    fixed   = vel.dofs(vel.boundary_nodes(lambda c: c[:, 0] < 2.0 - 1.0e-9))
    problem.set_fixed_dofs(fixed)
    U       = np.zeros((problem.size(), 1))
    U[fixed, 0] = exact.ravel()[fixed]
    U, _    = _newton(problem, U)
    np.testing.assert_allclose(U[:problem.offsets()[1], 0], exact.ravel(), atol=1.0e-12)
    # dp/dx = -2 mu, zero at the outlet
    np.testing.assert_allclose(U[problem.offsets()[1]:, 0], 0.2 * (2.0 - pr.coordinates()[:, 0]), atol=1.0e-11)


class _Manufactured(NavierStokesForm):
    """Divergence-free velocity and the force that makes it a solution, from
    automatic differentiation. Time enters as a factor."""
    @staticmethod
    def exact(x, t):
        a, b = 2.0 * x[..., 0] + 0.3, 2.0 * x[..., 1] + 0.1
        g    = 1.0 + tf.sin(t)
        if x.shape[-1] == 2:
            return(g * tf.stack([tf.sin(a) * tf.cos(b), -tf.cos(a) * tf.sin(b)], axis=-1), g * tf.cos(a + b)[..., None])
        c = 2.0 * x[..., 2]
        return(g * tf.stack([tf.sin(a) * tf.cos(b) * tf.cos(c), tf.cos(a) * tf.sin(b) * tf.cos(c),
                             -2.0 * tf.cos(a) * tf.cos(b) * tf.sin(c)], axis=-1)
               + 0.0 * x, g * tf.cos(a + b + c)[..., None])

    def body_force(self, x, params):
        dim  = x.shape[-1]
        flat = tf.reshape(x, (-1, dim))
        t    = params['time']
        with tf.GradientTape(persistent=True) as outer:
            outer.watch(flat)
            with tf.GradientTape(persistent=True) as inner:
                inner.watch(flat)
                u, p = self.exact(flat, t)
            du = inner.batch_jacobian(u, flat)
            dp = inner.gradient(p, flat)
        lap    = tf.einsum('nijj->ni', outer.batch_jacobian(du, flat))
        # (1 + sin t)' / (1 + sin t) u
        dudt   = tf.cos(t) / (1.0 + tf.sin(t)) * u if self._a0 != 0.0 else 0.0
        return(tf.reshape(self._rho * (dudt + tf.linalg.matvec(du, u)) - self._mu * lap + dp, tf.shape(x)))


def _errors(problem, U, time):
    vel, pr = problem.spaces()
    dim     = vel.ncomp()
    x, _    = quadrature(vel.elemtype(), 5)
    N, Nv   = [shape_functions(vel.elemtype(), k, x)[0] for k in (2, 1)]
    xq      = np.einsum('qa,eaJ->eqJ', Nv, vel.coordinates()[vel.vertices()][:, :, :dim])
    u, p    = _Manufactured.exact(tf.constant(xq), tf.constant(time, tf.float64))
    n       = problem.offsets()[1]
    uq      = np.einsum('qa,eai->eqi', N, U[:n].reshape(-1, dim)[vel.element_nodes()])
    pq      = np.einsum('qa,ea->eq', Nv, U[n:, 0][pr.element_nodes()]) - p[..., 0]
    dx      = np.asarray(problem._groups[0]['arrays']['wdx'])
    # the pressure is defined up to a constant, set here by the error of one node
    pq      = pq - np.sum(dx * pq) / np.sum(dx)
    return(np.sqrt(np.sum(dx[..., None] * (uq - u)**2)), np.sqrt(np.sum(dx * pq**2)))


def _exact_vector(problem, time):
    vel, pr = problem.spaces()
    t       = tf.constant(time, tf.float64)
    u       = _Manufactured.exact(tf.constant(vel.coordinates()[:, :vel.ncomp()]), t)[0]
    p       = _Manufactured.exact(tf.constant(pr.coordinates()[:, :vel.ncomp()]), t)[1]
    return(np.concatenate([np.ravel(u), np.ravel(p)])[:, None])


@pytest.mark.parametrize('dim,sizes,mu', [(2, (6, 12), 0.05), (3, (2, 4), 0.2)])
def test_steady_convergence(dim, sizes, mu):
    """Velocity h^3, pressure h^2, quadratic Newton."""
    err = []
    for n in sizes:
        problem = _problem(cube_mesh(dim, n, distort=0.03), _Manufactured({'mu': mu, 'rho': 1.5}))
        vel     = problem.spaces()[0]
        exact   = _exact_vector(problem, 0.0)
        # the velocity on the whole boundary leaves the pressure free: fix one value
        fixed   = np.append(vel.dofs(vel.boundary_nodes()), problem.offsets()[1])
        problem.set_fixed_dofs(fixed)
        U        = np.zeros_like(exact)
        U[fixed] = exact[fixed]
        U, norms = _newton(problem, U)
        # a linear method gives 1; few iterations before the round-off here
        assert newton_order(norms) > 1.5, norms
        err.append(_errors(problem, U, 0.0))
    rate = np.log2(np.array(err[0]) / np.array(err[1]))
    print('dim {}: errors {} rates {}'.format(dim, err, rate))
    assert rate[0] > 2.6 and rate[1] > 1.6


@pytest.mark.parametrize('order,expect', [(1, 1.0), (2, 2.0)])
def test_time_convergence(order, expect):
    """BDF1 and BDF2 against the exact solution at t = 1, on a mesh fine enough
    for the error in time to dominate."""
    form    = _Manufactured({'mu': 0.1})
    problem = _problem(cube_mesh(2, 10), form)
    vel     = problem.spaces()[0]
    fixed   = np.append(vel.dofs(vel.boundary_nodes()), problem.offsets()[1])
    problem.set_fixed_dofs(fixed)
    err     = []
    for nt in (4, 8):
        dt     = 1.0 / nt
        U, Old = _exact_vector(problem, 0.0), _exact_vector(problem, -dt)
        form.set_time_scheme(dt, order)
        for k in range(nt):
            t        = (k + 1) * dt
            form.set_time(t)
            problem.set_old_states([U, Old][:order])
            exact    = _exact_vector(problem, t)
            new      = U.copy()
            new[fixed] = exact[fixed]
            new, _   = _newton(problem, new, 1.0e-10)
            U, Old   = new, U
        err.append(_errors(problem, U, 1.0)[0])
    print('order', order, 'errors', err, 'rate', np.log2(err[0] / err[1]))
    assert abs(np.log2(err[0] / err[1]) - expect) < 0.35


@pytest.mark.parametrize('symmetric', [True, False])
def test_slip_wall_is_exact_on_a_flow_of_the_space(symmetric):
    """Stokes flow u = (x, -y), p = 0, along the slip wall y = 0, the velocity imposed on the
    other sides: the elements represent it exactly, and so does the wall with the viscous
    normal stress. Without it the error was 3e-2, 1.6e-2, 7.8e-3 on 4, 8, 16 cells, and the
    pressure range 2.15 did not converge."""
    from gpuSolve.physics import NavierStokesSolver

    def exact(x, t=0.0):
        return(np.stack([x[:, 0], -x[:, 1]], axis=1))
    for n in (4, 8):
        solver = NavierStokesSolver({'mu': 1.0, 'rho': 0.0, 'symmetric_stress': symmetric, 'preconditioner': 'direct'})
        solver.set_mesh(box_mesh((n, n)))
        solver.impose(lambda x: (x[:, 0] < 1.0e-9) | (x[:, 0] > 1.0 - 1.0e-9) | (x[:, 1] > 1.0 - 1.0e-9), exact)
        # 10 c mu/h, c = 2 with the symmetric stress (see SlipWall)
        solver.add_slip_wall(lambda x: x[:, 1] < 1.0e-9, (20.0 if symmetric else 10.0) * n)
        assert solver.solve_steady()
        error = np.abs(solver.velocity() - exact(solver.space().coordinates())).max()
        print('slip wall, symmetric', symmetric, n, 'cells: error', error, 'pressure range', np.ptp(solver.pressure()))
        assert error < 1.0e-11 and np.ptp(solver.pressure()) < 1.0e-9


@pytest.mark.parametrize('symmetric', [True, False])
def test_the_slip_penalty_keeps_the_viscous_block_positive(symmetric):
    """Below about 10 c mu/h the viscous block of a slip wall is not positive and the flow
    goes wrong with no failure to see (6.3 away from a uniform flow of speed 1); the exact
    flow of the test above does not show it, any penalty reproduces it. The smallest
    eigenvalue of the symmetric part of the free velocity block of a channel: positive at
    15 c mu/h, the advice of SlipWall, negative at 3 c mu/h."""
    import scipy.sparse as sp
    from gpuSolve.physics import NavierStokesSolver
    n, c   = 4, (2.0 if symmetric else 1.0)
    lowest = []
    for factor in (3.0, 15.0):
        solver = NavierStokesSolver({'mu': 1.0, 'rho': 1.0, 'symmetric_stress': symmetric, 'preconditioner': 'direct'})
        solver.set_mesh(box_mesh((2 * n, n), (2.0, 1.0)))
        solver.impose(lambda x: x[:, 0] < 1.0e-9, (1.0, 0.0))
        solver.add_slip_wall(lambda x: np.minimum(x[:, 1], 1.0 - x[:, 1]) < 1.0e-9, factor * c * n)
        solver.finalize_for_run()
        A      = solver.Assembler()
        values = A.jacobian_values(np.zeros((A.size(), 1))).numpy()
        rows, cols = A.pattern()
        J      = sp.csr_matrix((values, (rows, cols)), shape=(A.size(), A.size()))
        free   = np.setdiff1d(np.arange(solver.space().size()), A.fixed_dofs())
        K      = J[free][:, free].toarray()
        lowest.append(np.linalg.eigvalsh(0.5 * (K + K.T))[0])
    print('symmetric stress', symmetric, 'smallest eigenvalue at 3 and 15 c mu/h', lowest)
    assert lowest[0] < 0.0 < lowest[1]


def test_the_continuation_gives_back_the_viscosity_and_scales_the_slip_penalty():
    """The continuation of solve_steady raises mu: an error in it left the raised mu in
    the form (0.04 for 0.01), and the penalty of a slip wall stayed that of the given mu
    (15 c mu/h was 3.75 c mu/h at 4 mu, below the limit)."""
    from gpuSolve.physics import NavierStokesSolver
    solver = NavierStokesSolver({'mu': 0.01, 'preconditioner': 'direct'})
    solver.set_mesh(box_mesh((4, 4)))
    solver.impose(lambda x: np.minimum(x[:, 0], 1.0 - x[:, 0]) < 1.0e-9)
    solver.impose(lambda x: x[:, 1] < 1.0e-9)
    solver.impose(lambda x: x[:, 1] > 1.0 - 1.0e-9, (1.0, 0.0))
    solver.add_slip_wall(lambda x: np.minimum(x[:, 0], 1.0 - x[:, 0]) < 1.0e-9, 1.2)
    solver.finalize_for_run()
    newton  = solver.NonlinearSolver()
    solve   = newton.solve
    scales  = []

    def failing(U):
        scales.append((solver.Form().mu(), solver._SlipForms[0].scale()))
        if len(scales) == 1:
            # the first one does not converge: the continuation raises mu
            maxiter, newton._maxiter = newton._maxiter, 0
            try:
                return(solve(U))
            finally:
                newton._maxiter = maxiter
        raise FloatingPointError('a singular factor')

    newton.solve = failing
    with pytest.raises(FloatingPointError):
        solver.solve_steady()
    print('mu and scale of the penalty at each solve', scales)
    assert scales == [(0.01, 1.0), (0.04, 4.0)]
    assert solver.Form().mu() == 0.01 and solver._SlipForms[0].scale() == 1.0


def test_a_steady_solve_that_fails_keeps_the_present_state():
    """solve_steady returned False with the flow of a larger viscosity in place (1.09
    away from the state before), and the equations of the steady problem."""
    from gpuSolve.physics import NavierStokesSolver
    solver = NavierStokesSolver({'mu': 0.01, 'preconditioner': 'direct'})
    solver.set_mesh(box_mesh((6, 6)))
    solver.impose(None)
    solver.impose(lambda x: x[:, 1] > 1.0 - 1.0e-9, (1.0, 0.0))
    solver.finalize_for_run()
    start  = solver.U()
    newton = solver.NonlinearSolver()
    solve  = newton.solve

    def only_viscous(U):
        # converges only at a viscosity 3 times the given one
        maxiter = newton._maxiter
        if solver.Form().mu() < 0.03:
            newton._maxiter = 0
        try:
            return(solve(U))
        finally:
            newton._maxiter = maxiter

    newton.solve = only_viscous
    assert not solver.solve_steady()
    assert solver.U() is start and solver.Form().mu() == 0.01


def test_the_steps_after_a_steady_flow_set_up_their_preconditioner():
    """The first step after solve_steady used the preconditioner of the steady problem
    (no time term): 640 GMRES iterations, 40 with a new one. An unknown preconditioner
    name became AMG with no word."""
    from gpuSolve.physics import NavierStokesSolver

    def cavity(preconditioner):
        solver = NavierStokesSolver({'mu': 0.01, 'dt': 0.002, 'preconditioner': preconditioner, 'linear_toll': 1.0e-8})
        solver.set_mesh(box_mesh((8, 8)))
        solver.impose(None)
        solver.impose(lambda x: x[:, 1] > 1.0 - 1.0e-9, lambda x, t: np.stack([(1.0 + 20.0 * t) * np.ones(x.shape[0]), 0.0 * x[:, 0]], axis=1))
        solver.finalize_for_run()
        return(solver)

    steady = cavity('lu')
    assert steady.solve_steady()
    fresh  = cavity('lu')
    fresh.set_U(steady.U())
    assert steady.step() and fresh.step()
    print('GMRES iterations of the first step', sum(steady.NonlinearSolver().linear_history()), sum(fresh.NonlinearSolver().linear_history()))
    assert sum(steady.NonlinearSolver().linear_history()) <= sum(fresh.NonlinearSolver().linear_history()) + 2
    with pytest.raises(ValueError, match='jacobi'):
        cavity('jacobi')


def test_a_failed_set_up_keeps_the_space_of_order_1(monkeypatch):
    """After a set-up that failed, the checks of the next one built the space of
    order 1 again (0.75 s on 384k tetrahedra)."""
    from gpuSolve.physics import NavierStokesSolver
    import gpuSolve.physics.navierStokesSolver as module
    solver = NavierStokesSolver({'mu': 0.01, 'preconditioner': 'direct'})
    solver.set_mesh(box_mesh((4, 4)))
    solver.impose(None)
    first  = solver._facets_of_mesh()

    def broken(*args, **kwargs):
        raise RuntimeError('no assembler')

    monkeypatch.setattr(module, 'NonlinearAssembler', broken)
    with pytest.raises(RuntimeError):
        solver.finalize_for_run()
    monkeypatch.undo()
    assert solver._facets_of_mesh() is first
    solver.finalize_for_run()
    assert solver.spaces()[1] is first
