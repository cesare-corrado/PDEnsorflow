#!/usr/bin/env python
"""
    Tier-1 unit test for the solid in motion: inertia, viscosity, viscoelastic support.

    Copyright 2022-2023 Cesare Corrado (c.corrado@imperial.ac.uk)
"""
import os
os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '2')

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
import pytest
import tensorflow as tf

from nonlinear_helpers import cube_mesh, scipy_jacobian
from gpuSolve.entities.boxmesh import box_mesh
from gpuSolve.entities.functionspace import FunctionSpace
from gpuSolve.matrices.nonlinearAssembler import NonlinearAssembler
from gpuSolve.physics import ElasticitySolver
from gpuSolve.physics.mechanics import HyperelasticForm, NeoHooke, TimeScheme, TissueSupport


def _bottom(x):
    return(x[:, 1] < 1.0e-9)


def _oscillator(method, rho_inf, dt, steps, damping, stiffness, u=0.0):
    """a + damping v + stiffness u = 0 from u, v = 1: the displacements and the last velocity"""
    scheme = TimeScheme(True, rho_inf, method)
    scheme.reset(tf.constant([[1.0]], dtype=tf.float64))
    u, path, speed = tf.constant([[u]], dtype=tf.float64), [], []
    for _ in range(steps):
        rate, v0, accel, a0 = scheme.start(dt, u)
        u = scheme.finish(-(a0 + damping * v0) / (accel + damping * rate + stiffness))
        path.append(u.numpy().item())
        speed.append(scheme.velocity().numpy().item())
    return(path, speed)


@pytest.mark.parametrize('method', ['bossak', 'generalized_alpha'])
@pytest.mark.parametrize('rho_inf', [0.0, 0.5, 1.0])
def test_scheme_on_an_oscillator(method, rho_inf):
    """a + 0.4 v + 9 u = 0 from u = 0, v = 1: second order also for the velocity, and the
    fastest vibrations are multiplied by rho_inf at each step."""
    decay, freq = 0.2, np.sqrt(9.0 - 0.04)

    def run(dt, steps, damping, stiffness, u=0.0):
        path, speed = _oscillator(method, rho_inf, dt, steps, damping, stiffness, u)
        return(path, speed[-1])
    error = []
    for n in (100, 200, 400):
        path, v = run(1.0 / n, n, 0.4, 9.0)
        error.append((abs(path[-1] - np.exp(-decay) * np.sin(freq) / freq),
                      abs(v - np.exp(-decay) * (np.cos(freq) - decay * np.sin(freq) / freq))))
    order = np.log2(np.array(error[:-1]) / np.array(error[1:]))
    assert order.min() > 1.85, order
    fast, _ = run(1.0, 40, 0.0, 1.0e8, 1.0)
    if rho_inf == 0.0:
        assert abs(fast[-1]) < 1.0e-6 * abs(fast[0]) + 1.0e-12
    else:
        # a double eigenvalue: the ratio tends to rho_inf slowly
        assert abs(abs(fast[-1] / fast[-2]) - rho_inf) < 0.06


def test_generalized_alpha_damps_slow_vibrations_less():
    """u'' + u = 0 with 10 steps per period: for the same rho_inf the method of Chung and
    Hulbert keeps more of the amplitude than the one of Bossak, and with rho_inf = 1 both
    keep all of it after the first step (the amplitude of the oscillator is
    sqrt(u^2 + v^2)). The mid-point rule keeps it in the first step too."""
    dt, steps = 2.0 * np.pi / 10.0, 200
    loss = {}
    for method in ('bossak', 'generalized_alpha'):
        for rho_inf in (0.5, 1.0):
            path, speed = _oscillator(method, rho_inf, dt, steps, 0.0, 1.0)
            loss[method, rho_inf] = (1.0 - np.hypot(path[-1], speed[-1]) / np.hypot(path[0], speed[0]),
                                     1.0 - np.hypot(path[0], speed[0]))
    print(loss)
    assert abs(loss['generalized_alpha', 1.0][0]) < 1.0e-12 and abs(loss['bossak', 1.0][0]) < 1.0e-12
    assert abs(loss['generalized_alpha', 1.0][1]) < 1.0e-12 and loss['bossak', 1.0][1] > 0.1
    assert 0.0 < loss['generalized_alpha', 0.5][0] < 0.6 * loss['bossak', 0.5][0]


@pytest.mark.parametrize('dim,mixed', [(2, True), (3, False)])
def test_jacobian(dim, mixed):
    """Inertia, viscosity and support, against finite differences of the residual."""
    mesh   = cube_mesh(dim, 2, distort=0.03)
    spaces = [FunctionSpace(mesh, {'order': 2, 'ncomp': dim})] + ([FunctionSpace(mesh, {'order': 1})] if mixed else [])
    form   = HyperelasticForm(NeoHooke({'mu': 3.0}), {'kappa': 20.0, 'mixed': mixed, 'rho': 1.3, 'viscosity': 0.7})
    form.set_rates(5.0, 40.0)
    tissue = TissueSupport({'stiffness': 1.1, 'damping': 0.2, 'normal_stiffness': 3.0, 'normal_damping': 0.4})
    tissue.set_rate(5.0)
    problem = NonlinearAssembler(spaces, form)
    problem.add_boundary_form(tissue, _bottom)
    rng    = np.random.default_rng(0)
    U, V, v0, a0 = rng.standard_normal((4, problem.size(), 1))
    problem.set_old_states([v0, a0])
    U, h   = 0.02 * U, 1.0e-6
    diff   = (problem.residual(U + h * V).numpy() - problem.residual(U - h * V).numpy()) / (2.0 * h)
    assert np.abs(scipy_jacobian(problem, U) @ V - diff).max() < 1.0e-6 * np.abs(diff).max()


def test_a_rotation_dissipates_nothing():
    """The viscous stress is zero in a rigid rotation, whatever its velocity."""
    mesh   = cube_mesh(3, 2)
    space  = FunctionSpace(mesh, {'order': 1, 'ncomp': 3})
    form   = HyperelasticForm(NeoHooke({'mu': 1.0}), {'viscosity': 10.0})
    form.set_rates(0.0, 0.0)
    problem = NonlinearAssembler([space], form)
    x      = space.coordinates()
    R      = np.array([[np.cos(0.7), -np.sin(0.7), 0.0], [np.sin(0.7), np.cos(0.7), 0.0], [0.0, 0.0, 1.0]])
    spin   = np.array([[0.0, -2.0, 0.5], [2.0, 0.0, 1.0], [-0.5, -1.0, 0.0]])
    velocity = (x @ R.T @ spin.T).reshape(-1, 1)
    problem.set_old_states([velocity, 0.0 * velocity])
    assert np.abs(problem.residual((x @ R.T - x).reshape(-1, 1))).max() < 1.0e-12


@pytest.mark.parametrize('method,rho_inf', [('bossak', 0.0), ('bossak', 0.5), ('generalized_alpha', 0.5),
                                            ('generalized_alpha', 1.0)])
def test_shear_wave_of_finite_amplitude(method, rho_inf):
    """u = A sin(pi y/2) cos(w t) along x, incompressible neo-Hooke, w = pi/2 sqrt(mu/rho):
    an exact solution for any A. The pressure is mu/3 (A pi/2 cos(pi y/2) cos(w t))^2. The
    stress P = mu (F - F^-T) has no component along x on the sides, so that they are free
    there: nothing but the inertia moves the solid.
    The initial displacement is not exactly incompressible on the mesh: it starts fast
    vibrations that the mid-point rule (rho_inf = 1) does not damp. Their velocity changes
    sign at every step, grows as dt goes down and decreases with h (measured at the node
    of the largest error, 32 steps: 1.9e-3 with 6 elements, 6.9e-4 with 12; 9.3e-4 with 16
    steps and 6 elements). There only the displacement is of second order."""
    mu, rho, A = 2.0, 1.5, 0.4
    k, w       = 0.5 * np.pi, 0.5 * np.pi * np.sqrt(mu / rho)
    error      = []
    for n in (8, 16, 32):
        solver = ElasticitySolver({'kappa': None, 'rho': rho, 'rho_inf': rho_inf, 'time_scheme': method,
                                   'preconditioner': 'lu'})
        solver.set_mesh(box_mesh((1, 6), (0.1, 1.0)))
        solver.set_material(NeoHooke({'mu': mu}))
        solver.impose(lambda x: np.minimum(x[:, 0], 0.1 - x[:, 0]) < 1.0e-9, 0.0, 1)
        solver.impose(_bottom)
        solver.finalize_for_run()
        y      = solver.space().coordinates()[:, 1:2]
        U      = np.zeros((solver.Assembler().size(), 1))
        U[:2 * y.shape[0]:2] = A * np.sin(k * y)
        solver.set_U(U)
        for _ in range(n):
            assert solver.advance(1.0 / n)
        assert abs(solver.time() - 1.0) < 1.0e-12
        exact  = np.hstack([A * np.sin(k * y), 0.0 * y])
        slope  = A * k * np.cos(k * solver.Domain().Pts()[:, 1]) * np.cos(w)
        error.append((np.abs(solver.displacement() - np.cos(w) * exact).max(), np.abs(solver.velocity() + w * np.sin(w) * exact).max(),
                      np.abs(solver.acceleration() + w**2 * np.cos(w) * exact).max(),
                      np.abs(solver.pressure() - mu / 3.0 * slope**2).max()))
    error      = np.array(error)
    print(method, 'rho_inf', rho_inf, error, np.log2(error[:-1] / error[1:]))
    checked    = 1 if rho_inf == 1.0 else 2
    assert np.log2(error[1:2, :checked] / error[2:, :checked]).min() > 1.7 and error[-1, 0] < 5.0e-3


def test_block_on_a_viscoelastic_tissue():
    """An almost rigid block pushed against the tissue. Without inertia every step is the one
    of the backward Euler method for damping u' + stiffness u = pressure; with inertia
    the block is an oscillator with damping."""
    stiffness, damping, pressure, height, dt = 2.0, 1.5, 0.3, 0.5, 0.1

    def block(rho):
        solver = ElasticitySolver({'kappa': 2.0e5, 'mixed': False, 'rho': rho, 'preconditioner': 'lu', 'toll': 1.0e-9})
        solver.set_mesh(box_mesh((2, 1), (1.0, height)))
        solver.set_material(NeoHooke({'mu': 1.0e5}))
        solver.impose(lambda x: np.minimum(x[:, 0], 1.0 - x[:, 0]) < 1.0e-9, 0.0, 0)
        solver.add_pressure(lambda x: x[:, 1] > height - 1.0e-9, pressure)
        # one half in every direction, one half along the normal
        solver.add_support(_bottom, {'stiffness': 0.5 * stiffness, 'normal_stiffness': 0.5 * stiffness,
                                     'damping': 0.5 * damping, 'normal_damping': 0.5 * damping})
        return(solver)
    solver, u = block(0.0), 0.0
    for _ in range(6):
        assert solver.advance(dt, load=1.0)
        u = (damping * u - dt * pressure) / (damping + dt * stiffness)
        np.testing.assert_allclose(solver.displacement()[:, 1], u, atol=1.0e-5)
    # solve gives the equilibrium, and forgets the velocity
    assert solver.solve() and np.abs(solver.velocity()).max() == 0.0
    np.testing.assert_allclose(solver.displacement()[:, 1], -pressure / stiffness, atol=1.0e-5)

    solver = block(4.0)
    mass   = 4.0 * height
    decay  = 0.5 * damping / mass
    freq   = np.sqrt(stiffness / mass - decay**2)
    for _ in range(20):
        assert solver.advance(dt, load=1.0)
    exact  = -pressure / stiffness * (1.0 - np.exp(-2.0 * decay) * (np.cos(2.0 * freq) + decay / freq * np.sin(2.0 * freq)))
    print('oscillator', solver.displacement()[:, 1].min(), solver.displacement()[:, 1].max(), exact)
    np.testing.assert_allclose(solver.displacement()[:, 1], exact, rtol=0.01)


def test_free_flight():
    """No force and no support: the body keeps its velocity, exactly."""
    solver = ElasticitySolver({'rho': 1.0, 'kappa': None, 'preconditioner': 'lu'})
    solver.set_mesh(cube_mesh(2, 2))
    solver.set_material(NeoHooke({'mu': 5.0}))
    solver.finalize_for_run()
    solver.set_velocity(np.tile([0.3, -0.2], (solver.space().nnodes(), 1)))
    for _ in range(4):
        assert solver.advance(0.25)
    np.testing.assert_allclose(solver.displacement(), np.tile([0.3, -0.2], (solver.space().nnodes(), 1)), atol=1.0e-9)
    np.testing.assert_allclose(solver.velocity(), np.tile([0.3, -0.2], (solver.space().nnodes(), 1)), atol=1.0e-8)


@pytest.mark.parametrize('method', ['bossak', 'generalized_alpha'])
def test_a_failed_step_changes_nothing(method):
    """A step that cannot converge leaves displacement, load and time as they were."""
    solver = ElasticitySolver({'rho': 1.0, 'kappa': None, 'preconditioner': 'lu', 'maxiter': 8, 'time_scheme': method})
    solver.set_mesh(cube_mesh(2, 2))
    solver.set_material(NeoHooke({'mu': 5.0}))
    solver.impose(_bottom)
    load   = solver.add_pressure(lambda x: x[:, 1] > 1.0 - 1.0e-9, 0.5)
    assert solver.advance(0.1, load=1.0) and solver.advance(0.1)
    state  = (solver.U().numpy(), solver.velocity(), solver.time(), solver.reaction(_bottom))
    load.set_pressure(1.0e7)
    assert not solver.advance(0.1)
    load.set_pressure(0.5)
    np.testing.assert_array_equal(solver.U().numpy(), state[0])
    np.testing.assert_array_equal(solver.velocity(), state[1])
    assert solver.time() == state[2] and solver.load() == 1.0
    # the equations of the last step stay those of reaction(): with the rates of the
    # failed step it changed (a free residual of 0.04)
    np.testing.assert_allclose(solver.reaction(_bottom), state[3], rtol=1.0e-9, atol=1.0e-12)
    assert solver.advance(0.1)


def _angular_momentum(solver) -> float:
    """int rho x ^ v of a 2D solid, with its consistent mass matrix"""
    field  = solver.space()
    form   = HyperelasticForm(NeoHooke({'mu': 1.0}), {'rho': 1.0, 'mixed': False})
    mass   = NonlinearAssembler([field], form)
    form.set_rates(0.0, 1.0)
    mass.set_old_states([np.zeros((field.size(), 1))] * 2)
    M      = scipy_jacobian(mass, np.zeros((field.size(), 1)))
    form.set_rates(0.0, 0.0)
    M      = M - scipy_jacobian(mass, np.zeros((field.size(), 1)))
    x      = field.coordinates()[:, :2] + solver.displacement()
    p      = (M @ solver.velocity().reshape(-1, 1)).reshape(-1, 2)
    return(float(np.sum(x[:, 0] * p[:, 1] - x[:, 1] * p[:, 0])))


@pytest.mark.parametrize('method', ['bossak', 'generalized_alpha'])
def test_mid_point_rule_keeps_the_angular_momentum(method):
    """A free square that spins, and stretches as it does. With rho_inf = 1 the generalized-
    alpha method is the mid-point rule: the angular momentum stays the same to round-off
    (Simo and Tarnow 1992); the trapezoidal rule (Bossak, rho_inf = 1) changes it."""
    solver = ElasticitySolver({'rho': 1.0, 'kappa': 30.0, 'rho_inf': 1.0, 'time_scheme': method,
                               'preconditioner': 'lu', 'toll': 1.0e-13, 'toll_rel': 1.0e-12})
    solver.set_mesh(cube_mesh(2, 3, distort=0.05))
    solver.set_material(NeoHooke({'mu': 1.0}))
    solver.finalize_for_run()
    x      = solver.space().coordinates()[:, :2] - 0.5
    solver.set_velocity(1.5 * np.stack([-x[:, 1], x[:, 0]], axis=1))
    start  = _angular_momentum(solver)
    change = []
    for _ in range(8):
        assert solver.advance(0.2)
        change.append(abs(_angular_momentum(solver) / start - 1.0))
    print(method, start, change)
    if method == 'generalized_alpha':
        assert max(change) < 1.0e-9
    else:
        assert max(change) > 1.0e-5


def test_configuration_errors():
    with pytest.raises(ValueError, match='rho_inf'):
        TimeScheme(True, 1.5)
    with pytest.raises(ValueError, match='method'):
        TimeScheme(True, 0.5, 'newmark')


@pytest.mark.parametrize('mixed', [False, True])
def test_jacobian_with_mass_damping(mixed):
    """The mass damping in the residual and in its derivative, against differences."""
    dim    = 3
    mesh   = cube_mesh(dim, 2, distort=0.03)
    spaces = [FunctionSpace(mesh, {'order': 2, 'ncomp': dim})] + ([FunctionSpace(mesh, {'order': 1})] if mixed else [])
    form   = HyperelasticForm(NeoHooke({'mu': 3.0}), {'kappa': 20.0, 'mixed': mixed, 'rho': 1.3, 'mass_damping': 0.9})
    form.set_rates(5.0, 40.0)
    problem = NonlinearAssembler(spaces, form)
    rng    = np.random.default_rng(1)
    U, V, v0, a0 = rng.standard_normal((4, problem.size(), 1))
    problem.set_old_states([v0, a0])
    U, h   = 0.02 * U, 1.0e-6
    diff   = (problem.residual(U + h * V).numpy() - problem.residual(U - h * V).numpy()) / (2.0 * h)
    assert np.abs(scipy_jacobian(problem, U) @ V - diff).max() < 1.0e-6 * np.abs(diff).max()


def test_the_stiffness_of_the_damping_is_that_of_the_volume():
    """stiffness_values: the derivative of the residual of the volume at rest, without the
    inertia and the loads of the boundary; set_jacobian_addition adds to the Jacobian."""
    mesh    = cube_mesh(3, 2, distort=0.03)
    space   = FunctionSpace(mesh, {'order': 1, 'ncomp': 3})
    form    = HyperelasticForm(NeoHooke({'mu': 3.0}), {'kappa': 20.0, 'rho': 1.3})
    problem = NonlinearAssembler([space], form)
    problem.add_boundary_form(TissueSupport({'normal_stiffness': 3.0}), _bottom)
    rng     = np.random.default_rng(2)
    U, V    = rng.standard_normal((2, problem.size(), 1))
    U, h    = 0.02 * U, 1.0e-6
    K       = sp.csr_matrix((problem.stiffness_values(U).numpy(), problem.pattern()), shape=(problem.size(),) * 2)
    alone   = NonlinearAssembler([space], form)
    diff    = (alone.residual(U + h * V).numpy() - alone.residual(U - h * V).numpy()) / (2.0 * h)
    assert np.abs(K @ V - diff).max() < 1.0e-6 * np.abs(diff).max()
    base    = scipy_jacobian(problem, U)
    problem.set_jacobian_addition(0.5 * problem.stiffness_values(U))
    np.testing.assert_allclose((scipy_jacobian(problem, U) - base).toarray(), 0.5 * K.toarray(), atol=1.0e-12)
    problem.set_jacobian_addition(None)
    # to round-off: on a GPU the sums of the assembly are atomic, in no fixed order
    assert abs(scipy_jacobian(problem, U) - base).max() < 1.0e-12 * abs(base).max()


@pytest.mark.parametrize('method', ['bossak', 'generalized_alpha'])
def test_mass_damping_slows_a_free_flight(method):
    """A free body in uniform motion: no elastic force, so every point follows
    a + mass_damping v = 0 with the scheme (the oscillator above with no stiffness). The
    stiffness damping does nothing: K v = 0 for a translation."""
    solver = ElasticitySolver({'rho': 1.0, 'kappa': 30.0, 'mixed': False, 'order': 1, 'preconditioner': 'lu',
                               'time_scheme': method, 'mass_damping': 0.8, 'stiffness_damping': 0.3,
                               'toll': 1.0e-11, 'toll_rel': 0.0})
    solver.set_mesh(cube_mesh(2, 2))
    solver.set_material(NeoHooke({'mu': 5.0}))
    solver.finalize_for_run()
    v0     = np.array([0.3, -0.2])
    solver.set_velocity(np.tile(v0, (solver.space().nnodes(), 1)))
    path, speed = _oscillator(method, 0.5, 0.25, 4, 0.8, 0.0)
    for _ in range(4):
        assert solver.advance(0.25)
    np.testing.assert_allclose(solver.displacement(), np.tile(path[-1] * v0, (solver.space().nnodes(), 1)), atol=1.0e-9)
    np.testing.assert_allclose(solver.velocity(), np.tile(speed[-1] * v0, (solver.space().nnodes(), 1)), atol=1.0e-8)
    assert speed[-1] < 0.5


def test_stiffness_damping_relaxes_with_its_time_constant():
    """Without inertia, stiffness_damping K u' + K u = f: every mode relaxes with the
    time constant stiffness_damping, and a step of the backward Euler method multiplies
    the distance to the equilibrium by 1 / (1 + dt / stiffness_damping). Exact for a
    linear K; the load is small, so the rest is of the order of the strain."""
    beta, dt = 0.4, 0.1
    solver = ElasticitySolver({'kappa': 30.0, 'mixed': False, 'order': 1, 'preconditioner': 'lu',
                               'stiffness_damping': beta, 'toll': 1.0e-12, 'toll_rel': 0.0})
    solver.set_mesh(cube_mesh(3, 2, distort=0.03))
    solver.set_material(NeoHooke({'mu': 5.0}))
    solver.impose(lambda x: x[:, 2] < 1.0e-9)
    solver.add_pressure(lambda x: x[:, 2] > 1.0 - 1.0e-9, 1.0e-4)
    solver.finalize_for_run()
    assert solver.solve(1.0)
    final  = solver.displacement()
    assert solver.solve(0.0)
    for n in range(1, 6):
        assert solver.advance(dt, load=1.0)
        expected = final * (1.0 - (1.0 + dt / beta)**(-n))
        np.testing.assert_allclose(solver.displacement(), expected, atol=1.0e-3 * np.abs(final).max())


def test_stiffness_damping_in_the_mixed_form():
    """With mixed (the default) the damping is stiffness_damping K_uu u', with K_uu the
    block of the displacement in the stiffness: the equation of the pressure is not
    damped. In the linear range a backward Euler step from rest solves
    (J + stiffness_damping / dt K_uu) U1 = J U*, with J the Jacobian and U* the
    equilibrium. The step failed at once before: the velocity had the rows of the
    displacement only."""
    beta, dt = 0.4, 0.1
    solver   = ElasticitySolver({'kappa': 30.0, 'mixed': True, 'order': 2, 'preconditioner': 'lu',
                                 'stiffness_damping': beta, 'toll': 1.0e-12, 'toll_rel': 0.0})
    solver.set_mesh(cube_mesh(2, 3, distort=0.03))
    solver.set_material(NeoHooke({'mu': 5.0}))
    solver.impose(lambda x: x[:, 1] < 1.0e-9)
    solver.add_pressure(lambda x: x[:, 1] > 1.0 - 1.0e-9, 1.0e-4)
    solver.finalize_for_run()
    assert solver.solve(1.0)
    final    = solver.U().numpy()
    problem  = solver.Assembler()
    J        = scipy_jacobian(problem, final)
    assert solver.solve(0.0)
    free     = sp.diags(problem.free_mask().numpy().ravel())
    K        = free @ sp.csr_matrix((problem.stiffness_values(solver.U()).numpy(), problem.pattern()), shape=J.shape) @ free
    assert solver.advance(dt, load=1.0)
    expected = spla.spsolve((J + (beta / dt) * K).tocsc(), J @ final)
    n        = solver.space().size()
    error    = np.abs(solver.U().numpy()[:n, 0] - expected[:n]).max() / np.abs(final[:n]).max()
    print('mixed stiffness damping: error of the step', error)
    assert error < 1.0e-4


def test_acceleration_of_the_mid_point_rule():
    """u'' = -4 u from u = v = 1. The mid-point rule needs no old acceleration, and its
    first step does not know it: the acceleration from the displacement alone was a_new +
    a_old, an error of about 4 that never decayed. The change of the velocity is the
    acceleration of the equation at the middle of the step: -4 (u_old + u_new) / 2, of
    second order there."""
    k, error = 4.0, []
    for n in (100, 200):
        dt     = 1.0 / n
        scheme = TimeScheme(True, 1.0, 'generalized_alpha')
        scheme.reset(tf.constant([[1.0]], dtype=tf.float64))
        u, gap, worst = tf.constant([[1.0]], dtype=tf.float64), 0.0, 0.0
        for step in range(n):
            rate, v0, accel, a0 = scheme.start(dt, u)
            old = u
            u   = scheme.finish(-a0 / (accel + k))
            a   = scheme.acceleration().numpy().item()
            gap = max(gap, abs(a + 0.5 * k * (u + old).numpy().item()))
            t   = (step + 0.5) * dt
            worst = max(worst, abs(a + k * (np.cos(2.0 * t) + 0.5 * np.sin(2.0 * t))))
        error.append(worst)
        assert gap < 1.0e-9
    print('mid-point acceleration: error', error)
    assert error[0] < 1.0e-3 and np.log2(error[0] / error[1]) > 1.9


@pytest.mark.parametrize('scheme,rho_inf,damping,active', [('bossak', 0.5, 0.0, False), ('generalized_alpha', 0.5, 0.0, False),
                                                           ('generalized_alpha', 1.0, 0.0, False), ('bossak', 0.5, 0.5, False),
                                                           ('generalized_alpha', 0.5, 0.0, True), ('generalized_alpha', 1.0, 0.0, True)])
def test_reactions_are_those_of_the_equations_of_the_step(scheme, rho_inf, damping, active):
    """reaction() after a step evaluated the residual at u_new with the rates and the
    pressure of w (generalized-alpha: the clamp force had the wrong sign with rho_inf = 1),
    and without the damping of the stiffness. Evaluated as the step solved it, the
    residual is zero on the free unknowns; at u_new without the damping it was not (the
    Bossak method without damping, where the two are the same, is the control). With an
    active tension that rises, the generalized-alpha method needs the tension of w too:
    with that of the end of the step the free residual was 0.17 to 0.25."""
    from gpuSolve.physics.mechanics import ActiveStress, PrescribedTension
    clamp  = lambda x: x[:, 0] < 1.0e-9
    solver = ElasticitySolver({'kappa': 50.0, 'mixed': False, 'order': 1, 'rho': 1.0, 'time_scheme': scheme, 'rho_inf': rho_inf,
                               'stiffness_damping': damping, 'preconditioner': 'lu', 'toll': 1.0e-11, 'toll_rel': 1.0e-12})
    mesh   = box_mesh((8, 2, 2), (4.0, 1.0, 1.0))
    solver.set_mesh(mesh)
    solver.set_material(NeoHooke({'mu': 5.0}))
    solver.impose(clamp)
    solver.add_pressure(lambda x: x[:, 2] < 1.0e-9, 0.02)
    if active:
        nelem   = mesh.Elems()['Tetras'].shape[0]
        tension = PrescribedTension(0.0, nelem)
        solver.set_active_stress(ActiveStress(tension, {'fibres': np.tile([1.0, 0.0, 0.0], (nelem, 1))}))
    solver.finalize_for_run()
    free = solver.Assembler().free_mask().numpy()[:, 0]
    worst, naive = 0.0, 0.0
    for step in range(5):
        if active:
            tension.set_tension(2.0 * (step + 1))
        assert solver.advance(0.05, load=1.0)
        R     = solver._solved_residual().numpy()[:, 0]
        worst = max(worst, np.abs(R * free).max())
        naive = max(naive, np.abs(solver.Assembler().reactions(solver.U()).numpy()[:, 0] * free).max())
        np.testing.assert_allclose(solver.reaction(clamp), np.sum(R[:free.size].reshape(-1, 3)[solver.space().boundary_nodes(clamp)], axis=0))
    print(scheme, rho_inf, damping, 'free residual of the reactions', worst, 'at u_new', naive)
    assert worst < 1.0e-9
    assert (naive > 1.0e-3) == (scheme == 'generalized_alpha' or damping > 0.0)


def test_a_new_mesh_starts_at_rest():
    """The time scheme kept the velocity of the old mesh after set_mesh: the first step on
    the new one mixed vectors of two sizes."""
    solver = ElasticitySolver({'kappa': 50.0, 'mixed': False, 'order': 1, 'rho': 1.0, 'preconditioner': 'lu'})
    solver.set_material(NeoHooke({'mu': 5.0}))
    solver.impose(lambda x: x[:, 0] < 1.0e-9)
    solver.set_mesh(box_mesh((2, 1, 1)))
    solver.finalize_for_run()
    solver.set_velocity(np.ones((solver.space().nnodes(), 3)))
    solver.set_mesh(box_mesh((3, 1, 1), (1.5, 1.0, 1.0)))
    solver.finalize_for_run()
    assert solver.advance(0.05)
    print('largest velocity after a step from rest', np.abs(solver.velocity()).max())
    assert np.abs(solver.velocity()).max() < 1.0e-12


def test_a_new_mesh_drops_the_state_of_the_old_one():
    """set_mesh kept the pressures of the springs moved to rest (sized for the old mesh:
    finalize_for_run failed), and, on a mesh of the same size, the displacement and the
    load of the old one."""
    top    = lambda x: x[:, 2] > 1.0 - 1.0e-9
    solver = ElasticitySolver({'kappa': 50.0, 'mixed': False, 'order': 1, 'preconditioner': 'lu'})
    solver.set_mesh(box_mesh((2, 2, 2)))
    solver.set_material(NeoHooke({'mu': 1.0}))
    solver.impose(lambda x: x[:, 2] < 1.0e-9)
    solver.add_support(top, {'normal_stiffness': 3.0}, resettable=True)
    solver.add_pressure(top, 0.1)
    solver.finalize_for_run()
    assert solver.solve()
    solver.reset_supports()
    solver.set_mesh(box_mesh((3, 2, 2)))
    solver.finalize_for_run()
    assert solver.support_pressures()[0].values().shape == (solver.space().element_nodes().shape[0],)
    assert np.abs(solver.displacement()).max() == 0.0 and solver.load() == 0.0 and solver.time() == 0.0
    assert solver.solve()
    solver.set_mesh(box_mesh((3, 2, 2), (2.0, 1.0, 1.0)))
    solver.finalize_for_run()
    assert np.abs(solver.displacement()).max() == 0.0 and solver.load() == 0.0


def test_the_reaction_of_a_tension_with_a_history():
    """TanhTension changes during a step, PrescribedTension does not. After a first step
    of implicit Euler the reaction interpolated the tension with the af of the next step
    (a free residual of 1.6e-2, 6.3e-2 after solve), and a failed step dropped the
    tension of the last one (6.0e-2)."""
    from gpuSolve.physics.mechanics import ActiveStress, NeoHooke, TanhTension
    clamp   = lambda x: x[:, 0] < 1.0e-9
    solver  = ElasticitySolver({'kappa': 50.0, 'mixed': False, 'order': 1, 'rho': 1.0, 'time_scheme': 'generalized_alpha',
                                'rho_inf': 0.5, 'preconditioner': 'lu', 'toll': 1.0e-11, 'toll_rel': 1.0e-12})
    mesh    = box_mesh((4, 1, 1), (4.0, 1.0, 1.0))
    solver.set_mesh(mesh)
    solver.set_material(NeoHooke({'mu': 5.0}))
    solver.impose(clamp)
    nelem   = mesh.Elems()['Tetras'].shape[0]
    tension = TanhTension(nelem, {'Tpeak': 5.0, 'tau_c0': 10.0, 't_emd': 0.0, 'tau_r': 50.0, 't_dur': 200.0})
    solver.set_active_stress(ActiveStress(tension, {'fibres': np.tile([1.0, 0.0, 0.0], (nelem, 1))}))
    solver.finalize_for_run()
    free    = solver.Assembler().free_mask().numpy()[:, 0]

    def residual():
        return(np.abs(solver._solved_residual().numpy()[:, 0] * free).max())

    found   = []
    for _ in range(2):
        assert solver.advance(2.0, load=1.0)
        found.append(residual())
    reaction = solver.reaction(clamp)
    find, solver._find = solver._find, lambda *args, **kwargs: False
    assert not solver.advance(2.0, load=1.0)
    solver._find = find
    found.append(residual())
    np.testing.assert_allclose(solver.reaction(clamp), reaction, rtol=0.0, atol=1.0e-11)
    assert solver.solve(1.0) and solver.advance(2.0, load=1.0)
    found.append(residual())
    print('free residuals: first step, second, after a failed step, first after solve', found)
    assert max(found) < 1.0e-10


def test_a_new_mesh_takes_the_given_cavity_pressures():
    """set_mesh kept the last pressure of the cavities (a beat ends with its own): solve
    loaded the new mesh with it, not with the one given to add_cavity."""
    solver = ElasticitySolver({'kappa': 50.0, 'mixed': False, 'order': 1})
    solver.set_mesh(box_mesh((2, 2, 2)))
    cavity = solver.add_cavity(lambda x: x[:, 2] > 1.0 - 1.0e-9, 0.5)
    cavity.set_pressure(2.0)
    solver.set_mesh(box_mesh((3, 2, 2)))
    assert np.array_equal(solver.cavity_pressures(), [0.5])


def _tensed_beam(tension_of, scheme='generalized_alpha', **config):
    """ a clamped beam with fibres along it, the tension tension_of(nelem) """
    from gpuSolve.physics.mechanics import ActiveStress, NeoHooke
    solver  = ElasticitySolver({'kappa': 50.0, 'mixed': False, 'order': 1, 'rho': 1.0, 'time_scheme': scheme,
                                'rho_inf': 0.5, 'preconditioner': 'lu', 'toll': 1.0e-11, 'toll_rel': 1.0e-12, **config})
    mesh    = box_mesh((4, 1, 1), (4.0, 1.0, 1.0))
    solver.set_mesh(mesh)
    solver.set_material(NeoHooke({'mu': 5.0}))
    solver.impose(lambda x: x[:, 0] < 1.0e-9)
    nelem   = mesh.Elems()['Tetras'].shape[0]
    tension = tension_of(nelem)
    solver.set_active_stress(ActiveStress(tension, {'fibres': np.tile([1.0, 0.0, 0.0], (nelem, 1))}))
    solver.finalize_for_run()
    return(solver, tension)


def test_solve_sees_a_new_tension_and_drops_the_step():
    """solve() did not see a set_tension (the assembler had the element data of the last
    step: a tip 0.26 where it is 0.70), and with no Newton iteration its reaction() was
    that of the last step."""
    from gpuSolve.physics.mechanics import PrescribedTension
    clamp           = lambda x: x[:, 0] < 1.0e-9
    solver, tension = _tensed_beam(lambda nelem: PrescribedTension(1.0, nelem))
    assert solver.solve()
    first           = solver.displacement()[:, 0].min()
    tension.set_tension(3.0)
    assert solver.solve()
    again           = solver.displacement()[:, 0].min()
    solver._Assembler.update_element_data()
    assert solver.solve()
    print('tip after set_tension and solve', first, again, solver.displacement()[:, 0].min())
    assert again < 2.0 * first and np.isclose(again, solver.displacement()[:, 0].min(), rtol=1.0e-9)
    # steps with af = 1/3 (the first one is implicit Euler); then a solve with no iteration
    for _ in range(3):
        assert solver.advance(2.0, load=1.0)
    solver.NonlinearSolver().set_toll(1.0e3)
    assert solver.solve()
    # a part of the clamp: on all of it the reactions of the tension sum to zero
    part   = lambda x: np.logical_and(clamp(x), x[:, 1] < 0.5)
    static = solver.Assembler().reactions(solver.U()).numpy()[:solver.space().size()].reshape(-1, 3)
    np.testing.assert_allclose(solver.reaction(part), np.sum(static[solver.space().boundary_nodes(part)], axis=0), rtol=1.0e-12, atol=1.0e-11)


def test_the_reaction_of_a_step_keeps_its_prescribed_tension():
    """PrescribedTension had no state: after a step of the generalized-alpha method a
    set_tension changed the reaction of that step (4.47 away, a free residual of 1.55)."""
    from gpuSolve.physics.mechanics import PrescribedTension
    clamp           = lambda x: x[:, 0] < 1.0e-9
    solver, tension = _tensed_beam(lambda nelem: PrescribedTension(1.0, nelem))
    for _ in range(2):
        assert solver.advance(2.0, load=1.0)
    reaction        = solver.reaction(clamp)
    tension.set_tension(10.0)
    np.testing.assert_allclose(solver.reaction(clamp), reaction, rtol=0.0, atol=1.0e-11)


@pytest.mark.parametrize('error', [FloatingPointError, KeyboardInterrupt])
def test_an_error_in_a_step_gives_back_the_last_one(error):
    """An error in a step left it half done: the tension 2 ms ahead of the solid for the
    rest of the run, the interpolation of w in place. An interruption (Ctrl-C) too."""
    from gpuSolve.physics.mechanics import TanhTension
    solver, tension = _tensed_beam(lambda nelem: TanhTension(nelem, {'Tpeak': 5.0, 'tau_c0': 10.0, 't_emd': 0.0, 'tau_r': 50.0, 't_dur': 200.0}))
    for _ in range(2):
        assert solver.advance(2.0, load=1.0)
    U, rates        = solver.U(), solver._rates

    def broken(*args, **kwargs):
        raise error()

    find, solver._find = solver._find, broken
    with pytest.raises(error):
        solver.advance(2.0, load=1.0)
    solver._find    = find
    assert tension.time() == solver.time() == 4.0 and solver.U() is U and solver._rates == rates
    assert solver._Active.interpolation()[0][0, 0] == 0.0
    assert solver.advance(2.0, load=1.0) and tension.time() == solver.time() == 6.0


@pytest.mark.parametrize('rho', [1.0, 0.0])
def test_a_failed_step_after_a_new_tension_keeps_the_reaction(rho):
    """With Bossak, or without inertia, the reaction of a step was evaluated with the
    tension of now: a set_tension, then a step that failed (it gives back the tension,
    and the assembler sees it), and the last step had a free residual of 3.0."""
    from gpuSolve.physics.mechanics import PrescribedTension
    clamp           = lambda x: x[:, 0] < 1.0e-9
    solver, tension = _tensed_beam(lambda nelem: PrescribedTension(1.0, nelem), 'bossak', rho=rho)
    for _ in range(2):
        assert solver.advance(2.0, load=1.0)
    reaction        = solver.reaction(clamp)
    tension.set_tension(10.0)

    def broken(*args, **kwargs):
        raise FloatingPointError('a singular factor')

    find, solver._find = solver._find, broken
    with pytest.raises(FloatingPointError):
        solver.advance(2.0, load=1.0)
    solver._find    = find
    np.testing.assert_allclose(solver.reaction(clamp), reaction, rtol=0.0, atol=1.0e-11)
    free            = solver.Assembler().free_mask().numpy()[:, 0]
    assert np.abs(solver._solved_residual().numpy()[:, 0] * free).max() < 1.0e-10


def test_an_error_in_a_solve_gives_back_the_loads():
    """An error in a solve in steps of the load left the loads at the target of the
    attempt, the load factor at the last one found."""
    solver = ElasticitySolver({'kappa': 50.0, 'mixed': False, 'order': 1, 'preconditioner': 'lu', 'load_step': 0.25})
    solver.set_mesh(box_mesh((4, 1, 1), (4.0, 1.0, 1.0)))
    from gpuSolve.physics.mechanics import NeoHooke
    solver.set_material(NeoHooke({'mu': 5.0}))
    solver.impose(lambda x: x[:, 0] < 1.0e-9)
    solver.add_pressure(lambda x: x[:, 0] > 4.0 - 1.0e-9, 1.0)
    solver.finalize_for_run()
    solve   = solver.NonlinearSolver().solve
    count   = []

    def failing(U):
        count.append(1)
        if len(count) == 2:
            raise FloatingPointError('a singular factor')
        return(solve(U))

    solver.NonlinearSolver().solve = failing
    with pytest.raises(FloatingPointError):
        solver.solve(1.0)
    solver.NonlinearSolver().solve = solve
    print('load factor after the error', solver.load())
    R = solver.Assembler().residual(solver.U()).numpy()[:, 0] * solver.Assembler().free_mask().numpy()[:, 0]
    assert 0.0 < solver.load() < 1.0 and np.abs(R).max() < 1.0e-8


@pytest.mark.parametrize('scheme', ['bossak', 'generalized_alpha'])
def test_a_new_set_up_keeps_the_reaction_and_a_new_active_stress_has_its_own(scheme):
    """A second finalize_for_run built a form without the rates of the step: its reaction
    lost the inertia (a free residual of 1.3e-2). A new active stress, or none, was given
    the state of the tension of the last step, and reaction() failed; then it had the rates
    of the step with the new tension (0.081 became -0.251). It stays that of the step."""
    from gpuSolve.physics.mechanics import ActiveStress, LandTension, PrescribedTension
    clamp           = lambda x: x[:, 0] < 1.0e-9
    solver, tension = _tensed_beam(lambda nelem: PrescribedTension(1.0, nelem), scheme)
    for _ in range(2):
        assert solver.advance(2.0, load=1.0)
    reaction        = solver.reaction(clamp)
    solver.finalize_for_run()
    np.testing.assert_allclose(solver.reaction(clamp), reaction, rtol=1.0e-12, atol=1.0e-12)
    nelem           = box_mesh((4, 1, 1), (4.0, 1.0, 1.0)).Elems()['Tetras'].shape[0]
    for active in (None, ActiveStress(LandTension(), {'fibres': np.tile([1.0, 0.0, 0.0], (nelem, 1))}),
                   ActiveStress(PrescribedTension(1.0, nelem), {'fibres': np.tile([1.0, 0.0, 0.0], (nelem, 1))})):
        solver.set_active_stress(active)
        np.testing.assert_allclose(solver.reaction(clamp), reaction, rtol=1.0e-12, atol=1.0e-12)
        solver.finalize_for_run()
        np.testing.assert_allclose(solver.reaction(clamp), reaction, rtol=1.0e-12, atol=1.0e-12)
    # the next step has its own equations, those of the new model: the kept reactions go
    assert solver.advance(2.0, load=1.0)
    after           = solver.reaction(clamp)
    solver._kept_reactions = None
    np.testing.assert_allclose(after, solver.reaction(clamp), rtol=0.0, atol=1.0e-11)


def test_a_given_state_has_no_prediction():
    """set_U kept the last step: the linear predictor extrapolated from a step that had
    nothing to do with the given state (5 Newton iterations instead of 4)."""
    from gpuSolve.physics.mechanics import PrescribedTension
    iterations = {}
    for predictor in ('constant', 'linear'):
        solver, tension = _tensed_beam(lambda nelem: PrescribedTension(1.0, nelem), 'bossak', predictor=predictor,
                                       toll=1.0e-14, toll_rel=1.0e-6)
        for k in range(4):
            tension.set_tension(1.0 + k)
            assert solver.advance(2.0, load=1.0)
        solver.set_U(0.5 * solver.U())
        assert solver.advance(2.0, load=1.0)
        iterations[predictor] = solver.NonlinearSolver().niters()
    print('Newton iterations after set_U', iterations)
    assert iterations['linear'] == iterations['constant']


def test_a_step_given_back_leaves_no_interpolation_of_the_tension():
    """An interrupted first step of the generalized-alpha method gave back the
    interpolation of the tension, but its element data stayed in the assembler and a
    later solve used it (a tip -0.026487 where it is -0.026312)."""
    from gpuSolve.physics.mechanics import TanhTension
    config = {'ldOn': 1, 'Tpeak': 20.0, 'tau_c0': 5.0, 't_emd': 0.0, 'lambda_0': 0.9, 'ld': 5.0}
    tips   = []
    for interrupted in (False, True):
        solver, tension = _tensed_beam(lambda nelem: TanhTension(nelem, config), 'generalized_alpha', rho_inf=1.0)
        tension.set_time(50.0)
        if interrupted:
            find = solver._find

            def broken(*args, **kwargs):
                raise KeyboardInterrupt()

            solver._find = broken
            with pytest.raises(KeyboardInterrupt):
                solver.advance(2.0, load=1.0)
            solver._find = find
        assert solver.solve()
        tips.append(solver.displacement()[:, 0].min())
    print('tip of a new solver and after an interrupted step', tips)
    assert abs(tips[1] - tips[0]) < 1.0e-12


@pytest.mark.parametrize('scheme', ['bossak', 'generalized_alpha'])
def test_every_setter_keeps_the_reaction_of_the_step(scheme):
    """A pressure or a support added after a step changed its reaction (0.24 and 0.04 at
    the clamp, a free residual of 0.24 and 0.41); so did a new material after a solve
    (a free residual of 0.47)."""
    from gpuSolve.physics.mechanics import NeoHooke, PrescribedTension
    clamp = lambda x: x[:, 0] < 1.0e-9
    face  = lambda x: x[:, 2] < 1.0e-9
    for setter in ('add_pressure', 'add_support', 'set_material'):
        solver, _ = _tensed_beam(lambda nelem: PrescribedTension(1.0, nelem), scheme)
        assert solver.advance(1.0, load=1.0) and solver.advance(1.0, load=1.0)
        if setter == 'set_material':
            assert solver.solve()
        before    = solver.reaction(clamp)
        if setter == 'add_pressure':
            solver.add_pressure(face, 0.5)
        elif setter == 'add_support':
            solver.add_support(face, {'stiffness': 3.0, 'damping': 1.0})
        else:
            solver.set_material(NeoHooke({'mu': 10.0}))
        print(scheme, setter, 'change of the reaction', np.abs(solver.reaction(clamp) - before).max())
        np.testing.assert_allclose(solver.reaction(clamp), before, rtol=0.0, atol=1.0e-11)


@pytest.mark.parametrize('scheme', ['bossak', 'generalized_alpha'])
def test_a_solve_then_a_failed_step_keeps_the_reaction(scheme):
    """After a solve, a new tension and a step that fails (or is interrupted) left the
    equations of the new tension: reaction() moved from 1e-15 to 1.0 at the clamp (a free
    residual of 0.33)."""
    import contextlib
    import io
    from gpuSolve.physics.mechanics import PrescribedTension
    clamp = lambda x: x[:, 0] < 1.0e-9
    for mode, given in (('fail', False), ('interrupt', False), ('fail', True), ('interrupt', True)):
        solver, tension = _tensed_beam(lambda nelem: PrescribedTension(1.0, nelem), scheme)
        with contextlib.redirect_stdout(io.StringIO()):
            assert solver.solve()
            if given:
                # a step, then its state given again: nothing was kept (1.0 at the clamp)
                assert solver.advance(1.0, load=1.0)
                solver.set_U(tf.identity(solver.U()))
        before  = solver.reaction(clamp)
        tension.set_tension(2.0)
        newton  = solver.NonlinearSolver()
        solve   = newton.solve
        if mode == 'fail':
            newton._maxiter = 0
            with contextlib.redirect_stdout(io.StringIO()):
                assert not solver.advance(1.0, load=1.0)
        else:
            def interrupt(U0):
                raise KeyboardInterrupt
            newton.solve = interrupt
            with pytest.raises(KeyboardInterrupt):
                solver.advance(1.0, load=1.0)
            newton.solve = solve
        print(scheme, mode, 'set_U', given, 'change of the reaction', np.abs(solver.reaction(clamp) - before).max())
        np.testing.assert_allclose(solver.reaction(clamp), before, rtol=0.0, atol=1.0e-11)


def test_a_new_mesh_with_a_given_state_has_no_old_reactions():
    """set_mesh, then set_U before the set-up: the set-up kept the reactions of the old mesh
    (0.005 at the clamp, where a new solver gives 0)."""
    import contextlib
    import io
    from gpuSolve.physics.mechanics import NeoHooke

    def beam(length):
        solver = ElasticitySolver({'kappa': 50.0, 'mixed': False, 'order': 1, 'preconditioner': 'lu'})
        solver.impose(lambda x: x[:, 0] < 1.0e-9)
        solver.set_material(NeoHooke({'mu': 5.0}))
        solver.add_pressure(lambda x: x[:, 2] < 1.0e-9, 0.01)
        solver.set_mesh(box_mesh((5, 1, 1), (length, 1.0, 1.0)))
        return(solver)
    clamp  = lambda x: x[:, 0] < 1.0e-9
    solver = beam(5.0)
    with contextlib.redirect_stdout(io.StringIO()):
        assert solver.solve()
    rest   = tf.zeros_like(solver.U())
    solver.set_mesh(box_mesh((5, 1, 1), (10.0, 1.0, 1.0)))
    solver.set_U(rest)
    fresh  = beam(10.0)
    print('reaction at rest on the new mesh', solver.reaction(clamp), 'new solver', fresh.reaction(clamp))
    np.testing.assert_allclose(solver.reaction(clamp), fresh.reaction(clamp), rtol=0.0, atol=1.0e-11)
    # the same mesh object again: a start at rest too
    with contextlib.redirect_stdout(io.StringIO()):
        assert fresh.solve()
    fresh.set_mesh(fresh.Domain())
    fresh.set_U(rest)
    print('reaction at rest on the same mesh', fresh.reaction(clamp))
    np.testing.assert_allclose(fresh.reaction(clamp), 0.0, rtol=0.0, atol=1.0e-11)


@pytest.mark.parametrize('mode', ['fail', 'interrupt'])
def test_a_solve_that_does_not_move_the_solid_keeps_its_motion(mode):
    """A solve that failed or was interrupted dropped the velocity of the run (0.35 to 0)
    and the reaction of the last step (a free residual of 0.084)."""
    import contextlib
    import io
    from gpuSolve.physics.mechanics import PrescribedTension
    clamp = lambda x: x[:, 0] < 1.0e-9
    solver, tension = _tensed_beam(lambda nelem: PrescribedTension(1.0, nelem), 'bossak')
    with contextlib.redirect_stdout(io.StringIO()):
        assert solver.advance(0.5, load=1.0)
        tension.set_tension(1.5)
        assert solver.advance(0.5, load=1.0)
    before   = solver.reaction(clamp)
    velocity = solver.velocity()
    newton   = solver.NonlinearSolver()
    if mode == 'fail':
        newton._maxiter = 0
        with contextlib.redirect_stdout(io.StringIO()):
            assert not solver.solve(1.0)
    else:
        def interrupt(U0):
            raise KeyboardInterrupt
        newton.solve = interrupt
        with pytest.raises(KeyboardInterrupt):
            solver.solve(1.0)
    print(mode, 'velocity', np.abs(solver.velocity()).max(), 'change of the reaction', np.abs(solver.reaction(clamp) - before).max())
    np.testing.assert_array_equal(solver.velocity(), velocity)
    np.testing.assert_allclose(solver.reaction(clamp), before, rtol=0.0, atol=1.0e-11)


def _pressed_beam(scheme: str, pressure: float):
    """ a clamped beam with a pressure on its bottom """
    from gpuSolve.physics.mechanics import NeoHooke
    solver = ElasticitySolver({'kappa': 50.0, 'mixed': False, 'order': 1, 'rho': 1.0, 'time_scheme': scheme,
                               'rho_inf': 0.5, 'preconditioner': 'lu', 'toll': 1.0e-12, 'toll_rel': 1.0e-12})
    solver.set_mesh(box_mesh((4, 1, 1), (4.0, 1.0, 1.0)))
    solver.set_material(NeoHooke({'mu': 5.0}))
    solver.impose(lambda x: x[:, 0] < 1.0e-9)
    form   = solver.add_pressure(lambda x: x[:, 2] < 1.0e-9, pressure)
    solver.finalize_for_run()
    return(solver, form)


@pytest.mark.parametrize('scheme', ['generalized_alpha', 'bossak'])
def test_a_pressure_given_at_each_step_is_a_load_that_changes(scheme):
    """A pressure given with set_pressure at each step is the load p(t) = L(t) p0: w of the
    generalized-alpha method took the value of the end of the step, a first-order method
    (1.05e-3 from the solution at dt 0.05, 1.00e-4 with the load)."""
    import contextlib
    import io
    tips = []
    for route in ('load', 'set_pressure'):
        solver, form = _pressed_beam(scheme, 0.05 if route == 'load' else 0.0)
        with contextlib.redirect_stdout(io.StringIO()):
            for i in range(1, 5):
                if route == 'load':
                    assert solver.advance(0.5, load=i / 4.0)
                else:
                    form.set_pressure(0.05 * i / 4.0)
                    assert solver.advance(0.5, load=1.0)
        deflection = solver.displacement()[:, 2]
        tips.append(deflection[np.argmax(np.abs(deflection))])
    print(scheme, 'tips', tips)
    assert abs(tips[0]) > 1.0e-3
    np.testing.assert_allclose(tips[1], tips[0], rtol=1.0e-9, atol=0.0)


@pytest.mark.parametrize('scheme', ['generalized_alpha', 'bossak'])
def test_the_reaction_of_a_step_keeps_its_pressure_its_activation_and_its_state(scheme):
    """After a step, set_pressure (5.0e-3), set_activation (0.68) and the same state given
    with set_U (0.20 with the generalized-alpha method) changed reaction(), and a failed
    step kept the change."""
    import contextlib
    import io
    from gpuSolve.physics.mechanics import TanhTension
    clamp = lambda x: x[:, 0] < 1.0e-9
    solver, form = _pressed_beam(scheme, 0.02)
    with contextlib.redirect_stdout(io.StringIO()):
        for _ in range(3):
            assert solver.advance(0.1, load=1.0)
    before = solver.reaction(clamp)
    form.set_pressure(0.04)
    np.testing.assert_allclose(solver.reaction(clamp), before, rtol=0.0, atol=1.0e-12)
    solver.set_U(tf.identity(solver.U()))
    np.testing.assert_allclose(solver.reaction(clamp), before, rtol=0.0, atol=1.0e-12)
    solver.NonlinearSolver()._maxiter = 0
    with contextlib.redirect_stdout(io.StringIO()):
        assert not solver.advance(0.1, load=1.0)
    np.testing.assert_allclose(solver.reaction(clamp), before, rtol=0.0, atol=1.0e-12)
    config = {'Tpeak': 5.0, 'tau_c0': 10.0, 't_emd': 0.0, 'tau_r': 50.0, 't_dur': 200.0}
    solver, tension = _tensed_beam(lambda nelem: TanhTension(nelem, config), scheme)
    with contextlib.redirect_stdout(io.StringIO()):
        for _ in range(3):
            assert solver.advance(2.0, load=1.0)
    before = solver.reaction(clamp)
    tension.set_activation(3.0)
    np.testing.assert_allclose(solver.reaction(clamp), before, rtol=0.0, atol=1.0e-12)


def test_an_interrupted_reaction_gives_back_the_tension():
    """An error in reaction() left the tension of w of the last step: the next solve gave a
    tip of -0.26 where it is -0.88."""
    import contextlib
    import io
    from gpuSolve.physics.mechanics import PrescribedTension
    tips = []
    for interrupted in (False, True):
        solver, tension = _tensed_beam(lambda nelem: PrescribedTension(1.0, nelem))
        with contextlib.redirect_stdout(io.StringIO()):
            for _ in range(2):
                assert solver.advance(1.0, load=1.0)
        tension.set_tension(4.0)
        if interrupted:
            assembler = solver.Assembler()
            update    = assembler.update_element_data
            def broken():
                raise KeyboardInterrupt
            assembler.update_element_data = broken
            with pytest.raises(KeyboardInterrupt):
                solver.reaction(lambda x: x[:, 0] < 1.0e-9)
            assembler.update_element_data = update
        with contextlib.redirect_stdout(io.StringIO()):
            assert solver.solve()
        tips.append(solver.displacement()[:, 0].min())
    np.testing.assert_allclose(tips[1], tips[0], rtol=0.0, atol=1.0e-12)


def test_a_solve_stopped_after_a_load_step_is_the_start_of_the_steps():
    """A solve that stopped after some load steps (it failed, or was interrupted) left the
    pressure of the start of the next step at that of the set-up: with rho_inf = 1 the tip
    was 8% away from that of a solve to the same load."""
    import contextlib
    import io
    from gpuSolve.physics.mechanics import NeoHooke
    tips = []
    for route in ('clean', 'interrupted', 'failed'):
        solver = ElasticitySolver({'kappa': 50.0, 'mixed': False, 'order': 1, 'rho': 1.0, 'time_scheme': 'generalized_alpha',
                                   'rho_inf': 1.0, 'preconditioner': 'lu', 'toll': 1.0e-12, 'toll_rel': 1.0e-12, 'load_step': 0.5})
        solver.set_mesh(box_mesh((4, 1, 1), (4.0, 1.0, 1.0)))
        solver.set_material(NeoHooke({'mu': 5.0}))
        solver.impose(lambda x: x[:, 0] < 1.0e-9)
        solver.add_pressure(lambda x: x[:, 2] < 1.0e-9, 0.05)
        solver.finalize_for_run()
        newton = solver.NonlinearSolver()
        solve  = newton.solve
        calls  = [0]
        def second(*args):
            calls[0] += 1
            if calls[0] == 2:
                if route == 'interrupted':
                    raise KeyboardInterrupt
                newton._maxiter = 0
            return(solve(*args))
        with contextlib.redirect_stdout(io.StringIO()):
            if route == 'clean':
                assert solver.solve(0.5)
            else:
                newton.solve = second
                if route == 'interrupted':
                    with pytest.raises(KeyboardInterrupt):
                        solver.solve(1.0)
                else:
                    assert not solver.solve(1.0)
                newton.solve, newton._maxiter = solve, 50
            assert solver.load() == 0.5
            for _ in range(3):
                assert solver.advance(0.5, load=0.5)
        deflection = solver.displacement()[:, 2]
        tips.append(deflection[np.argmax(np.abs(deflection))])
    print('tips', tips)
    np.testing.assert_allclose(tips[1:], [tips[0], tips[0]], rtol=1.0e-10, atol=0.0)


def test_the_reaction_of_a_solve_keeps_its_pressure_and_an_added_pressure_starts_at_zero():
    """After a solve, set_pressure changed reaction() (1.0e-2); a pressure added between two
    steps acted at w with its value of the end (1.17e-2 from the same pressure set from 0)."""
    import contextlib
    import io
    clamp = lambda x: x[:, 0] < 1.0e-9
    solver, form = _pressed_beam('generalized_alpha', 0.02)
    with contextlib.redirect_stdout(io.StringIO()):
        assert solver.solve(1.0)
    before = solver.reaction(clamp)
    form.set_pressure(0.04)
    np.testing.assert_allclose(solver.reaction(clamp), before, rtol=0.0, atol=1.0e-12)
    results = []
    for route in ('set_pressure', 'added'):
        from gpuSolve.physics.mechanics import NeoHooke
        solver = ElasticitySolver({'kappa': 50.0, 'mixed': False, 'order': 1, 'rho': 1.0, 'time_scheme': 'generalized_alpha',
                                   'rho_inf': 0.5, 'preconditioner': 'lu', 'toll': 1.0e-12, 'toll_rel': 1.0e-12})
        solver.set_mesh(box_mesh((4, 1, 1), (4.0, 1.0, 1.0)))
        solver.set_material(NeoHooke({'mu': 5.0}))
        solver.impose(clamp)
        solver.add_pressure(lambda x: x[:, 1] < 1.0e-9, 0.01)
        bottom = solver.add_pressure(lambda x: x[:, 2] < 1.0e-9, 0.0) if route == 'set_pressure' else None
        solver.finalize_for_run()
        with contextlib.redirect_stdout(io.StringIO()):
            for i in range(6):
                if i == 3 and route == 'set_pressure':
                    bottom.set_pressure(0.05)
                elif i == 3:
                    solver.add_pressure(lambda x: x[:, 2] < 1.0e-9, 0.05)
                assert solver.advance(0.5, load=1.0)
        results.append(solver.displacement())
    print('added against set from 0', np.abs(results[1] - results[0]).max(), 'max u', np.abs(results[0]).max())
    np.testing.assert_allclose(results[1], results[0], rtol=0.0, atol=1.0e-12)


def test_an_interrupted_reset_of_the_supports_keeps_their_stiffness():
    """An error in reset_supports() left the springs with no normal stiffness."""
    import contextlib
    import io
    from gpuSolve.physics.mechanics import NeoHooke
    solver  = ElasticitySolver({'kappa': 50.0, 'mixed': False, 'order': 1, 'preconditioner': 'lu'})
    solver.set_mesh(box_mesh((2, 1, 1), (2.0, 1.0, 1.0)))
    solver.set_material(NeoHooke({'mu': 5.0}))
    solver.impose(lambda x: x[:, 0] < 1.0e-9)
    support = solver.add_support(lambda x: x[:, 2] > 1.0 - 1.0e-9, {'stiffness': 0.0, 'damping': 0.0, 'normal_stiffness': 2.0,
                                                                   'normal_damping': 0.0}, resettable=True)
    solver.add_pressure(lambda x: x[:, 2] < 1.0e-9, 0.2)
    solver.finalize_for_run()
    with contextlib.redirect_stdout(io.StringIO()):
        assert solver.solve(1.0)
    assembler = solver.Assembler()
    reactions = assembler.reactions
    def without_springs(U):
        if support.normal_stiffness() == 0.0:
            raise KeyboardInterrupt
        return(reactions(U))
    assembler.reactions = without_springs
    with pytest.raises(KeyboardInterrupt):
        solver.reset_supports()
    assembler.reactions = reactions
    assert support.normal_stiffness() == 2.0


def test_a_new_mesh_starts_the_clock_of_the_tension_again():
    """set_mesh dropped the state of the tension but not the clock of TanhTension: the first
    step of the new run had a tension of 9.9 kPa where a new run has 2.1."""
    import contextlib
    import io
    from gpuSolve.physics.mechanics import ActiveStress, NeoHooke, TanhTension
    mesh    = box_mesh((4, 1, 1), (4.0, 1.0, 1.0))
    nelem   = mesh.Elems()['Tetras'].shape[0]
    tension = TanhTension(nelem, {'Tpeak': 10.0, 't_emd': 0.0, 'activation': 0.0})
    solver  = ElasticitySolver({'kappa': 50.0, 'mixed': False, 'order': 1, 'preconditioner': 'lu'})
    solver.set_mesh(mesh)
    solver.set_material(NeoHooke({'mu': 5.0}))
    solver.impose(lambda x: x[:, 0] < 1.0e-9)
    solver.set_active_stress(ActiveStress(tension, {'fibres': np.tile([1.0, 0.0, 0.0], (nelem, 1))}))
    solver.finalize_for_run()
    with contextlib.redirect_stdout(io.StringIO()):
        for _ in range(5):
            assert solver.advance(20.0)
        solver.set_mesh(box_mesh((4, 1, 1), (4.0, 1.0, 1.0)))
        solver.finalize_for_run()
        assert solver.advance(20.0)
    fresh = TanhTension(nelem, {'Tpeak': 10.0, 't_emd': 0.0, 'activation': 0.0})
    fresh.advance(20.0, None)
    assert tension.time() == 20.0
    np.testing.assert_allclose(tension.point_data()['tanh_T'], fresh.point_data()['tanh_T'], rtol=1.0e-14)


def test_a_failed_first_step_and_a_mesh_file(tmp_path):
    """A first step that failed left the tension model started with its calcium, and the
    next one did not start it again: after a failed step of 20 ms, ten steps of 1 ms had a
    tip 36 times that of a new run. The solvers given a mesh_file_name read it before
    their own attributes: ElasticitySolver failed in its __init__."""
    import contextlib
    import io
    from gpuSolve.physics import NavierStokesSolver, PressureCorrectionSolver
    from gpuSolve.physics.mechanics import ActiveStress, LandTension

    def make():
        solver = ElasticitySolver({'kappa': 50.0, 'mixed': False, 'order': 1, 'preconditioner': 'lu', 'toll': 1.0e-11, 'toll_rel': 1.0e-12})
        mesh   = box_mesh((4, 1, 1), (4.0, 1.0, 1.0))
        solver.set_mesh(mesh)
        solver.set_material(NeoHooke({'mu': 5.0}))
        solver.impose(lambda x: x[:, 0] < 1.0e-9)
        nelem  = mesh.Elems()['Tetras'].shape[0]
        solver.set_active_stress(ActiveStress(LandTension(), {'fibres': np.tile([1.0, 0.0, 0.0], (nelem, 1))}))
        solver.finalize_for_run()
        return(solver)
    calcium = lambda t: 0.1 + 0.9 * min(t / 20.0, 1.0)
    with contextlib.redirect_stdout(io.StringIO()):
        fresh = make()
        for k in range(10):
            assert fresh.advance(1.0, calcium(k + 1.0))
        retried = make()
        find    = retried._find
        retried._find = lambda *args, **kwargs: False
        assert not retried.advance(20.0, calcium(20.0))
        retried._find = find
        for k in range(10):
            assert retried.advance(1.0, calcium(k + 1.0))
    np.testing.assert_allclose(retried.displacement(), fresh.displacement(), rtol=0.0, atol=1.0e-13)
    # a solve before the next step: the model started at the calcium of the failed step
    # acted (113 kPa, a tip of -0.16 where a new solver has 0)
    with contextlib.redirect_stdout(io.StringIO()):
        failed = make()
        failed._find = lambda *args, **kwargs: False
        assert not failed.advance(20.0, 1.0)
        del failed._find
        assert failed.solve(1.0)
    assert np.abs(failed._Active.Tension().point_data()['active_T']).max() == 0.0
    np.testing.assert_allclose(failed.displacement(), 0.0, atol=1.0e-13)

    mesh = box_mesh((3, 1, 1), (3.0, 1.0, 1.0))
    mesh.saveMesh(str(tmp_path / 'box'))
    name = str(next(tmp_path.glob('box*')))
    for kind, config in ((ElasticitySolver, {'order': 1, 'mixed': False, 'preconditioner': 'lu'}),
                         (NavierStokesSolver, {'mu': 1.0}), (PressureCorrectionSolver, {'mu': 1.0})):
        solver = kind(dict(config, mesh_file_name=name))
        np.testing.assert_array_equal(np.asarray(solver.Domain().Pts()), np.asarray(mesh.Pts()))


def test_two_openings_that_touch(monkeypatch):
    """Two openings of a lining that share a vertex were one, with one cap whose apex is
    the mean of both rings: a volume 2.2% away, with no word. Then they were refused; now
    each has its own cap, as when they are apart."""
    from gpuSolve.physics.mechanics import CavityVolume

    def lining(holes):
        def select(x):
            keep = np.ones(x.shape[0], dtype=bool)
            for low, high in holes:
                keep &= ~np.all((x > np.asarray(low) - 1.0e-9) & (x < np.asarray(high) + 1.0e-9), axis=1)
            return(keep)
        return(select)
    space  = FunctionSpace(box_mesh((4, 4, 4)), {'order': 1, 'ncomp': 3})
    apart  = CavityVolume(lining([((0.0, 0.0, 0.0), (0.0, 0.5, 0.5)), ((0.0, 0.75, 0.0), (0.5, 1.0, 0.0))]))
    apart.setup(space)
    assert apart.openings() == 2
    np.testing.assert_allclose(apart.volume(np.zeros((space.nnodes(), 3))), 1.0, rtol=1.0e-13)
    for order in (1, 2):
        bent   = FunctionSpace(box_mesh((4, 4, 4)), {'order': order, 'ncomp': 3})
        touch  = CavityVolume(lining([((0.0, 0.0, 0.0), (0.0, 0.5, 0.5)), ((0.0, 0.5, 0.0), (0.5, 1.0, 0.0))]))
        touch.setup(bent)
        assert touch.openings() == 2
        # the whole box (the caps close the two openings, whatever the mesh)
        whole  = CavityVolume(lambda x: np.ones(x.shape[0], dtype=bool))
        whole.setup(bent)
        rng    = np.random.default_rng(order)
        u      = 0.02 * rng.standard_normal((bent.nnodes(), 3))
        np.testing.assert_allclose(touch.volume(np.zeros((bent.nnodes(), 3))), 1.0, rtol=1.0e-13)
        # moved, the caps of the touching openings still close them: the same volume as the
        # whole box when its two openings are pushed flat back (a displacement zero on them)
        x      = bent.coordinates()
        holes  = [((0.0, 0.0, 0.0), (0.0, 0.5, 0.5)), ((0.0, 0.5, 0.0), (0.5, 1.0, 0.0))]
        on     = ~np.any([np.all((x > np.asarray(low) - 1.0e-9) & (x < np.asarray(high) + 1.0e-9), axis=1)
                          for low, high in holes], axis=0)
        np.testing.assert_allclose(touch.volume(u * on[:, None]), whole.volume(u * on[:, None]), rtol=1.0e-12)
        # the exact derivative, by differences
        du     = 1.0e-6 * rng.standard_normal((bent.nnodes(), 3))
        change = (touch.volume(u + du) - touch.volume(u - du)) / 2.0
        np.testing.assert_allclose(change, np.sum(touch.gradient(u).reshape(-1, 3) * du), rtol=1.0e-7)
    # a set-up that fails leaves no cavity: half set up (the caps of the old mesh) it gave
    # the volume of a surface that they do not close
    other  = FunctionSpace(box_mesh((4, 4, 4), (2.0, 2.0, 2.0)), {'order': 1, 'ncomp': 3})

    def broken(*args):
        raise ValueError('no caps')

    monkeypatch.setattr(CavityVolume, '_close', broken)
    with pytest.raises(ValueError, match='no caps'):
        apart.setup(other)
    monkeypatch.undo()
    with pytest.raises(RuntimeError, match='not set up'):
        apart.volume(np.zeros((other.nnodes(), 3)))
    # the other public results too: the force on the caps was zeros of the new mesh
    U = np.zeros((other.size(), 1))
    for result in (lambda: apart.cap_residual(U), lambda: apart.cap_jacobian(U), apart.lining_sign,
                   lambda: apart.lining_gradient(np.zeros((other.nnodes(), 3))),
                   lambda: apart.cap_gradient(np.zeros((other.nnodes(), 3)))):
        with pytest.raises(RuntimeError, match='not set up'):
            result()


def test_lids_of_two_openings_in_one_hole():
    """Two valves in one hole, with no tissue between them: the search finds one ring. With
    config lids (the rims in order, as the lid_vtx_file of the reference simulator) each
    has its own cone; the chord between them is run once each way. The rims may be given
    either way round; lids that do not close the lining are refused."""
    from gpuSolve.physics.mechanics import CavityVolume
    low, high = (0.0, 0.0, 0.0), (0.0, 1.0, 0.5)

    def lining(x):
        return(~np.all((x > np.asarray(low) - 1.0e-9) & (x < np.asarray(high) + 1.0e-9), axis=1))

    def rim(space, y0, y1, z0, z1):
        """ the vertices on the border of the rectangle [y0,y1] x [z0,z1] of x = 0, in order """
        corners = [(y0, z0), (y1, z0), (y1, z1), (y0, z1), (y0, z0)]
        walk    = []
        for (ya, za), (yb, zb) in zip(corners[:-1], corners[1:]):
            steps = int(round(max(abs(yb - ya), abs(zb - za)) / 0.25))
            walk += [(ya + (yb - ya) * t / steps, za + (zb - za) * t / steps) for t in range(steps)]
        x = space.coordinates()[:np.max(space.vertices()) + 1]
        return([int(np.argmin(np.sum((x - [0.0, y, z])**2, axis=1))) for y, z in walk])
    for order in (1, 2):
        space  = FunctionSpace(box_mesh((4, 4, 4)), {'order': order, 'ncomp': 3})
        search = CavityVolume(lining)
        search.setup(space)
        assert search.openings() == 1
        left, right = rim(space, 0.0, 0.5, 0.0, 0.5), rim(space, 0.5, 1.0, 0.0, 0.5)
        cavity = CavityVolume(lining, {'lids': [left, right[::-1]]})
        cavity.setup(space)
        assert cavity.openings() == 2
        whole  = CavityVolume(lambda x: np.ones(x.shape[0], dtype=bool))
        whole.setup(space)
        x      = space.coordinates()
        hole   = np.all((x > np.asarray(low) - 1.0e-9) & (x < np.asarray(high) + 1.0e-9), axis=1)
        rng    = np.random.default_rng(order)
        u      = 0.02 * rng.standard_normal((space.nnodes(), 3))
        np.testing.assert_allclose(cavity.volume(np.zeros((space.nnodes(), 3))), 1.0, rtol=1.0e-13)
        # the hole pushed flat back: the volume of the whole box
        np.testing.assert_allclose(cavity.volume(u * ~hole[:, None]), whole.volume(u * ~hole[:, None]), rtol=1.0e-12)
        # moved, two cones are not one: the volume differs from the one of the search
        assert abs(cavity.volume(u) - search.volume(u)) > 1.0e-6
        du     = 1.0e-6 * rng.standard_normal((space.nnodes(), 3))
        change = (cavity.volume(u + du) - cavity.volume(u - du)) / 2.0
        np.testing.assert_allclose(change, np.sum(cavity.gradient(u).reshape(-1, 3) * du), rtol=1.0e-7)
        for lids, message in (([left], 'do not close'), ([left[:2], right], '3 or more'),
                              ([left[:1] + [left[2], left[1]] + left[3:], right], 'not in order')):
            with pytest.raises(ValueError, match=message):
                CavityVolume(lining, {'lids': lids}).setup(space)


def test_a_closed_lining_in_two_dimensions():
    """A closed curve in 2D could not be set up (the mean nodes of no opening raised),
    while a closed surface in 3D could."""
    from gpuSolve.physics.mechanics import CavityVolume
    for order in (1, 2):
        space  = FunctionSpace(box_mesh((4, 4), (2.0, 1.0)), {'order': order, 'ncomp': 2})
        cavity = CavityVolume(lambda x: np.ones(x.shape[0], dtype=bool))
        cavity.setup(space)
        assert cavity.openings() == 0
        np.testing.assert_allclose(cavity.volume(np.zeros((space.nnodes(), 2))), 2.0, rtol=1.0e-13)
        # under u = 0.1 x the area grows by 1.1^2
        x = space.coordinates()[:, :2]
        np.testing.assert_allclose(cavity.volume(0.1 * x), 2.0 * 1.21, rtol=1.0e-13)


def test_the_target_of_a_predicted_step_under_a_ramp_of_the_load():
    """With the linear predictor the Newton target is the first residual of the step
    without it; it was taken under the load of the last step, and a ramp of the load had
    another target (12% away)."""
    from gpuSolve.physics.mechanics import PrescribedTension
    first = []
    for predictor in ('constant', 'linear'):
        solver, tension = _tensed_beam(lambda nelem: PrescribedTension(1.0, nelem), 'bossak', toll_rel=1.0e-6)
        # a load that the load factor scales: a pressure on the top
        solver.add_pressure(lambda x: x[:, 2] > 1.0 - 1.0e-9, 0.05)
        for k in range(3):
            tension.set_tension(1.0 + k)
            assert solver.advance(2.0, load=1.0)
        # the same states; the prediction for the next step only
        solver._predictor = predictor
        given = solver.NonlinearSolver().set_reference_residual
        seen  = []

        def kept(value, given=given, seen=seen):
            if value is not None:
                seen.append(value)
            given(value)
        solver.NonlinearSolver().set_reference_residual = kept
        assert solver.advance(2.0, load=1.5)
        first.append(seen[0] if predictor == 'linear' else solver.NonlinearSolver().residual_history()[0])
    print('first residual without the prediction, target with it', first)
    np.testing.assert_allclose(first[1], first[0], rtol=1.0e-10)


def test_a_second_set_up_that_fails_is_not_ready(monkeypatch):
    """A second set-up interrupted in a boundary form left the new form with the old
    solver and assembler, marked ready: the next solve gave a tip 21% away. A component
    above the dimension is refused by impose once the mesh is known."""
    import gpuSolve.matrices.nonlinearAssembler as assembly
    from gpuSolve.physics.mechanics import NeoHooke
    tips = []
    for interrupted in (False, True):
        solver = ElasticitySolver({'kappa': 50.0, 'preconditioner': 'lu', 'body_force': (0.0, 0.0, -0.01)})
        solver.set_mesh(box_mesh((6, 2, 2), (6.0, 1.0, 1.0)))
        solver.set_material(NeoHooke({'mu': 1.0}))
        solver.impose(lambda x: x[:, 0] < 1.0e-9)
        solver.add_pressure(lambda x: x[:, 2] > 1.0 - 1.0e-9, 0.002)
        solver.finalize_for_run()
        assert solver.solve(0.5)
        if interrupted:
            add = assembly.NonlinearAssembler.add_boundary_form

            def broken(self, *args, **kwargs):
                raise KeyboardInterrupt('interrupted')
            monkeypatch.setattr(assembly.NonlinearAssembler, 'add_boundary_form', broken)
            with pytest.raises(KeyboardInterrupt):
                solver.finalize_for_run()
            monkeypatch.setattr(assembly.NonlinearAssembler, 'add_boundary_form', add)
        assert solver.solve(1.0)
        tips.append(solver.displacement()[np.argmax(solver.space().coordinates()[:, 0]), 2])
    np.testing.assert_allclose(tips[1], tips[0], rtol=1.0e-9)

    plane = ElasticitySolver({'kappa': 50.0, 'preconditioner': 'lu'})
    plane.set_mesh(box_mesh((2, 2)))
    with pytest.raises(ValueError, match='for a field of 2'):
        plane.impose(lambda x: x[:, 0] < 1.0e-9, 0.0, [0, 2])


def test_selections_that_take_nothing_and_a_region_out_of_range(capsys):
    """A selection that took no node or facet made every later set-up fail, and nothing
    could remove it. One number per component from a function was refused. A material
    outside its region that overflowed gave NaN in the region that is there."""
    import tensorflow as tf
    from gpuSolve.physics.mechanics import HolzapfelOgden, NeoHooke, RegionMaterial
    solver = ElasticitySolver({'kappa': 50.0, 'preconditioner': 'lu', 'body_force': (0.0, 0.0, -0.01)})
    solver.set_mesh(box_mesh((4, 2, 2), (4.0, 1.0, 1.0)))
    solver.set_material(NeoHooke({'mu': 1.0}))
    solver.impose(lambda x: x[:, 0] < 1.0e-9, lambda x, t: np.array([0.0, 0.0, 0.0]))
    assert solver.solve()
    solver.impose(lambda x: x[:, 0] < -5.0)
    with pytest.raises(ValueError, match='selects no node'):
        solver.finalize_for_run()
    assert solver.solve()
    with pytest.raises(ValueError, match='selects no node'):
        solver.impose(np.zeros(0, dtype=np.int64))
    for add in (lambda s: s.add_pressure(lambda x: x[:, 0] < -5.0, 0.01),
                lambda s: s.add_support(lambda x: x[:, 0] < -5.0, {'stiffness': 1.0}),
                lambda s: s.add_cavity(lambda x: x[:, 0] < -5.0)):
        with pytest.raises(ValueError, match='takes no boundary facet'):
            add(solver)
    # kept from an old mesh where it took facets: dropped by set_mesh
    solver.add_pressure(lambda x: x[:, 0] > 3.0 - 1.0e-9, 0.01)
    capsys.readouterr()
    solver.set_mesh(box_mesh((2, 2, 2), (2.0, 1.0, 1.0)))
    assert 'are dropped' in capsys.readouterr().out
    assert solver.solve()

    fibres = np.tile([1.0, 0.0, 0.0], (2, 1))
    sheets = np.tile([0.0, 1.0, 0.0], (2, 1))
    mixed  = RegionMaterial({'materials': [NeoHooke({'mu': 1.0}), HolzapfelOgden({'fibres': fibres, 'sheets': sheets})],
                             'index': np.array([0, 1])})
    data   = {key: tf.constant(np.asarray(value, dtype=np.float64)) for key, value in mixed.element_data().items()}
    F      = np.diag([3.0, 1.0 / np.sqrt(3.0), 1.0 / np.sqrt(3.0)])
    _, S, D = mixed.stress(tf.constant(np.stack([F.T @ F, np.eye(3)])[:, None]), tf.constant(np.ones((2, 1))), data, True)
    assert np.all(np.isfinite(S.numpy())) and np.all(np.isfinite(D.numpy()))


def test_an_interrupted_start_of_the_damping_leaves_no_damping():
    """An error after the start of the stiffness damping of a step, before its try, left
    the damping: the next solve kept its force (a tip 22% away)."""
    from gpuSolve.physics.mechanics import NeoHooke
    tips = []
    for broken in (False, True):
        solver = ElasticitySolver({'kappa': 50.0, 'preconditioner': 'lu', 'rho': 1.0e-2, 'stiffness_damping': 0.5,
                                   'body_force': (0.0, 0.0, -0.01)})
        solver.set_mesh(box_mesh((4, 2, 2), (4.0, 1.0, 1.0)))
        solver.set_material(NeoHooke({'mu': 1.0}))
        solver.impose(lambda x: x[:, 0] < 1.0e-9)
        solver.finalize_for_run()
        assert solver.solve(0.5)
        assert solver.advance(1.0)
        if broken:
            assembler = solver.Assembler()
            addition  = assembler.set_jacobian_addition

            def interrupted(values):
                if values is not None:
                    raise KeyboardInterrupt('interrupted')
                return(addition(values))
            assembler.set_jacobian_addition = interrupted
            with pytest.raises(KeyboardInterrupt):
                solver.advance(1.0)
            assembler.set_jacobian_addition = addition
        assert solver.solve(1.0)
        tips.append(solver.displacement()[np.argmax(solver.space().coordinates()[:, 0]), 2])
    np.testing.assert_allclose(tips[1], tips[0], rtol=1.0e-12)


def test_a_moved_mesh_drops_the_selections_and_one_value_from_a_function():
    """set_Pts and set_mesh with the same object kept the facets of the old nodes: a
    pressure that took nothing stayed. A function of one value for one component was
    refused."""
    from gpuSolve.physics.mechanics import NeoHooke
    mesh   = box_mesh((4, 2, 2), (4.0, 1.0, 1.0))
    solver = ElasticitySolver({'kappa': 50.0, 'preconditioner': 'lu'})
    solver.set_mesh(mesh)
    solver.set_material(NeoHooke({'mu': 1.0}))
    solver.impose(lambda x: x[:, 0] < 1.0e-9)
    solver.add_pressure(lambda x: x[:, 0] > 4.0 - 1.0e-9, 0.01)
    assert solver.solve()
    mesh.set_Pts(mesh.Pts() * 0.5)
    solver.set_mesh(mesh)
    solver.impose(lambda x: x[:, 0] > 2.0 - 1.0e-9, lambda x, t: np.array([0.1]), [0])
    assert solver.solve()
    np.testing.assert_allclose(solver.displacement()[:, 0].max(), 0.1, rtol=1.0e-12)

    turned = ElasticitySolver({'kappa': 50.0, 'preconditioner': 'lu'})
    turned.set_mesh(box_mesh((1, 1), (1.0, 1.0)))
    with pytest.raises(ValueError, match='a condition of shape'):
        turned._condition_values(lambda x, t: np.stack([x[:, 0], 2.0 * x[:, 0]]), np.array([[0.0, 0.0], [1.0, 0.0]]), 0.0, 2)
    np.testing.assert_allclose(turned._condition_values(lambda x, t: np.stack([x[:, 0], 2.0 * x[:, 0]], axis=1),
                                                        np.array([[0.0, 0.0], [1.0, 0.0]]), 0.0, 2), [[0.0, 0.0], [1.0, 2.0]])


def test_amg_in_single_precision_gives_the_same_solution():
    """amg_dtype 'float32' (opt-in) runs the V-cycle in single precision: the solution is
    that of the float64 V-cycle to the tolerance of Newton."""
    from gpuSolve.physics.mechanics import NeoHooke
    tips = []
    for dtype in ('float64', 'float32'):
        solver = ElasticitySolver({'kappa': 50.0, 'preconditioner': 'amg', 'amg_dtype': dtype, 'body_force': (0.0, 0.0, -0.01),
                                   'toll': 1.0e-10, 'toll_rel': 0.0})
        solver.set_mesh(box_mesh((4, 2, 2), (4.0, 1.0, 1.0)))
        solver.set_material(NeoHooke({'mu': 1.0}))
        solver.impose(lambda x: x[:, 0] < 1.0e-9)
        assert solver.solve()
        tips.append(solver.displacement()[np.argmax(solver.space().coordinates()[:, 0]), 2])
    np.testing.assert_allclose(tips[1], tips[0], rtol=1.0e-8)
    with pytest.raises(ValueError, match='amg_dtype'):
        solver = ElasticitySolver({'preconditioner': 'amg', 'amg_dtype': 'float16'})
        solver.set_mesh(box_mesh((2, 2, 2)))
        solver.set_material(NeoHooke({'mu': 1.0}))
        solver.impose(lambda x: x[:, 0] < 1.0e-9)
        solver.finalize_for_run()


@pytest.mark.parametrize('method,rho', [('bossak', 0.5), ('generalized_alpha', 0.6)])
def test_second_order_with_a_dt_that_changes(method, rho):
    """Steps of dt and dt/2 in turn on u'' + 0.3 u' + 4 u = sin t: the kept acceleration
    belonged to the time of the old dt, and the order fell toward 1 (1.25 to 1.08 for
    Bossak); moved to the new dt it is 2. A step solved again is not moved twice."""
    from gpuSolve.physics.mechanics.time_scheme import TimeScheme
    from scipy.integrate import solve_ivp
    exact = solve_ivp(lambda t, y: [y[1], np.sin(t) - 0.3 * y[1] - 4.0 * y[0]], (0.0, 3.0), [1.0, 0.0],
                      rtol=1.0e-12, atol=1.0e-12).y[0, -1]

    def run(n, again=False):
        scheme = TimeScheme(True, rho, method)
        scheme.reset(tf.constant([[0.0]], dtype=tf.float64))
        u, t = tf.constant([[1.0]], dtype=tf.float64), 0.0
        steps = np.array([1.0 if i % 2 == 0 else 0.5 for i in range(n)])
        for dt in steps * 3.0 / steps.sum():
            af = scheme.alpha_f()
            for _ in range(2 if again else 1):
                rate, v0, accel, a0 = scheme.start(dt, u)
            force = (1.0 - af) * np.sin(t + dt) + af * np.sin(t)
            u = scheme.finish((force - a0 - 0.3 * v0) / (accel + 0.3 * rate + 4.0))
            t += dt
        return(abs(float(u[0, 0]) - exact))

    errors = [run(n) for n in (160, 320, 640)]
    orders = np.log2(np.array(errors[:-1]) / np.array(errors[1:]))
    assert np.all(orders > 1.9), orders
    assert run(160, again=True) == errors[0]
