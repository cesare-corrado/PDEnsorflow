#!/usr/bin/env python
"""
    Tier-1 unit test for PressureCorrectionSolver and for the forms that it uses.

    Copyright 2022-2023 Cesare Corrado (c.corrado@imperial.ac.uk)
"""
import os
os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '2')

import numpy as np
import tensorflow as tf
import pytest

from nonlinear_helpers import cube_mesh, scipy_jacobian
from gpuSolve.entities.boxmesh import box_mesh
from gpuSolve.entities.functionspace import FunctionSpace
from gpuSolve.matrices.blockForm import BlockForm
from gpuSolve.matrices.nonlinearAssembler import NonlinearAssembler
from gpuSolve.physics import NavierStokesSolver, PressureCorrectionSolver
from gpuSolve.physics.fluids import MomentumForm, NavierStokesForm, SlipMomentum, SlipWall

STREAM = np.array([1.0, 0.5])


def _walls(x):
    return(np.minimum(x[:, 1], 1.0 - x[:, 1]) < 1.0e-9)


def _left(x):
    return(x[:, 0] < 1.0e-9)


def _parabola(x, t=0.0):
    return(np.stack([x[:, 1] * (1.0 - x[:, 1]), 0.0 * x[:, 1]], axis=1))


def _vortex(x):
    return(np.stack([np.sin(np.pi * x[:, 0]) * np.cos(np.pi * x[:, 1]), -np.cos(np.pi * x[:, 0]) * np.sin(np.pi * x[:, 1])], axis=1))


def _lid(x, t):
    """Smooth in space and in time."""
    speed = 16.0 * np.sin(np.pi * t)**2 * x[:, 0] * (1.0 - x[:, 0]) * x[:, 1] * (1.0 - x[:, 1])
    return(np.stack([speed, 0.0 * speed, 0.0 * speed], axis=1))


def _flow_forms(dim, convection='skew'):
    """The equations with every term on, at a time step of order 2."""
    mesh  = cube_mesh(dim, 2, distort=0.04)
    vel   = FunctionSpace(mesh, {'order': 2, 'ncomp': dim})
    pre   = FunctionSpace(mesh, {'order': 1})
    form  = NavierStokesForm({'rho': 1.3, 'mu': 0.2, 'cs': 0.2, 'graddiv': 0.3, 'convection': convection, 'body_force': (0.4,) * dim})
    form.set_element_size(np.full(vel.vertices().shape[0], 0.5))
    form.set_time_scheme(0.1, 2)
    return(vel, pre, form)


@pytest.mark.parametrize('convection', ['skew', 'conservative'])
@pytest.mark.parametrize('dim', [2, 3])
def test_momentum_is_the_navier_stokes_equation_with_the_velocity_frozen(dim, convection):
    """With w = u the linear equation and the gradient of p give the residual of
    NavierStokesForm; the equation is linear, so its matrix gives exact differences."""
    vel, pre, form = _flow_forms(dim, convection)
    factor = form.divergence_factor()
    rng    = np.random.default_rng(1)
    u, d   = rng.normal(size=(2, vel.size(), 1))
    p      = rng.normal(size=(pre.size(), 1))
    old    = rng.normal(size=(2, vel.size(), 1))
    full   = NonlinearAssembler([vel, pre], form)
    full.add_boundary_form(SlipWall(3.0, 1.3, factor, form))
    full.set_old_states([np.vstack([o, 0.0 * p]) for o in old])
    alone  = NonlinearAssembler([vel], MomentumForm(form))
    alone.add_boundary_form(SlipMomentum(3.0, 1.3, factor, form))
    _, a1, a2 = form.time_coefficients()
    alone.set_old_states([u, a1 * old[0] + a2 * old[1]])
    block  = NonlinearAssembler([vel, pre], BlockForm(form, (1, 0)))
    block.add_boundary_form(BlockForm(SlipWall(3.0, 1.3, factor), (1, 0)))
    D      = scipy_jacobian(block, np.zeros((block.size(), 1)))[vel.size():, :vel.size()]
    exact  = full.residual(np.vstack([u, p])).numpy()
    np.testing.assert_allclose(alone.residual(u).numpy() + D.T @ p, exact[:vel.size()], atol=1.0e-11)
    np.testing.assert_allclose(D @ u, exact[vel.size():], atol=1.0e-12)
    A      = scipy_jacobian(alone, u)
    np.testing.assert_allclose(alone.residual(u + d).numpy() - alone.residual(u).numpy(), A @ d, atol=1.0e-10)


def _moving_vortex(dt, n=12, nu=0.05, rho=2.0, **config):
    """A decaying vortex carried by a stream: an exact solution that changes in time.
    Returns the errors on the velocity and on the pressure, and the solver."""
    def velocity(x, t):
        return(STREAM + np.exp(-2.0 * np.pi**2 * nu * t) * _vortex(x[:, :2] - STREAM * t))

    def pressure(x, t):
        a = 2.0 * np.pi * (x[:, :2] - STREAM * t)
        return(0.25 * rho * np.sum(np.cos(a), axis=1) * np.exp(-4.0 * np.pi**2 * nu * t))
    solver = PressureCorrectionSolver({'mu': nu * rho, 'rho': rho, 'dt': dt, 'linear_toll': 1.0e-7, **config})
    solver.set_mesh(box_mesh((n, n)))
    solver.impose(None, velocity)
    solver.set_initial_condition(lambda x: velocity(x, 0.0), 0.0, lambda x: pressure(x, 0.0))
    for _ in range(int(round(0.4 / dt))):
        assert solver.step()
    du     = solver.velocity() - velocity(solver.space().coordinates(), solver.ctime())
    dp     = solver.pressure() - pressure(solver.Domain().Pts(), solver.ctime())
    return(np.sqrt(np.mean(du**2)), np.std(dp), solver)


@pytest.mark.parametrize('rotational', [True, False])
def test_second_order_in_time(rotational):
    coarse = _moving_vortex(0.1, rotational=rotational)
    fine   = _moving_vortex(0.05, rotational=rotational)
    print('velocity', coarse[0], fine[0], 'pressure', coarse[1], fine[1], 'div', coarse[2].divergence(), fine[2].divergence())
    assert np.log2(coarse[0] / fine[0]) > 1.7 and np.log2(coarse[1] / fine[1]) > 1.4
    assert fine[0] < 0.012
    # the mass is conserved better with a smaller step
    assert fine[2].divergence() < 0.4 * coarse[2].divergence()
    assert fine[2].pressure()[fine[2]._pinned[0]] == 0.0


@pytest.mark.parametrize('precond', ['jacobi', 'amg', 'lu'])
def test_channel_reaches_the_steady_flow(precond):
    """Open end. The steady state of the method is the one of the monolithic equations:
    no splitting error is left, and the force on the walls is exact."""
    solver = PressureCorrectionSolver({'mu': 0.5, 'symmetric_stress': False, 'dt': 0.1, 'preconditioner': precond, 'linear_toll': 1.0e-6})
    solver.set_mesh(box_mesh((8, 4), (2.0, 1.0)))
    solver.impose(_left, _parabola)
    solver.impose(_walls)
    for _ in range(60):
        assert solver.step()
    x      = solver.space().coordinates()
    np.testing.assert_allclose(solver.velocity(), _parabola(x), atol=1.0e-6)
    np.testing.assert_allclose(solver.pressure(), 1.0 * (2.0 - solver.Domain().Pts()[:, 0]), atol=1.0e-5)
    assert solver.divergence() < 1.0e-5
    # the pressure drop 2 pushes the fluid, the walls hold it
    np.testing.assert_allclose(solver.reaction(None)[0], 0.0, atol=1.0e-4)
    # no force on the open end, its two corners excluded: they belong to the walls
    free   = np.setdiff1d(solver._open_nodes, solver.space().boundary_nodes(_walls))
    assert free.shape[0] == 3
    np.testing.assert_allclose(solver.Assembler().reactions(solver.U()).numpy()[free * 2], 0.0, atol=1.0e-5)


def test_approaches_the_monolithic_solver():
    """Lid-driven cavity in 3D from rest, at t = 0.4: the difference between the two
    methods is the error of splitting, and vanishes with the time step."""
    gap = []
    for dt in (0.1, 0.05, 0.025):
        flow = []
        for kind in (NavierStokesSolver, PressureCorrectionSolver):
            solver = kind({'mu': 0.05, 'dt': dt, 'linear_toll': 1.0e-6})
            solver.set_mesh(box_mesh((3, 3, 3)))
            solver.impose(None)
            solver.impose(lambda x: x[:, 2] > 1.0 - 1.0e-9, _lid)
            for _ in range(int(round(0.4 / dt))):
                assert solver.step()
            flow.append(solver.velocity())
        gap.append(np.sqrt(np.mean((flow[1] - flow[0])**2)) / np.sqrt(np.mean(flow[0]**2)))
    print('relative difference', gap)
    assert gap[1] < 0.6 * gap[0] and gap[2] < 0.5 * gap[1]


@pytest.mark.parametrize('wall', ['component', 'weak'])
def test_euler_vortex(wall):
    """mu = 0 with slip walls of the two kinds: the vortex does not change."""
    solver = PressureCorrectionSolver({'mu': 0.0, 'graddiv': 0.1, 'dt': 0.02})
    solver.set_mesh(box_mesh((8, 8)))
    if wall == 'component':
        for i in range(2):
            solver.impose(lambda x, i=i: np.minimum(x[:, i], 1.0 - x[:, i]) < 1.0e-9, 0.0, i)
    else:
        solver.add_slip_wall(None, 10.0)
    solver.set_initial_condition(_vortex)
    energy = [solver.kinetic_energy()]
    for _ in range(10):
        assert solver.step()
        energy.append(solver.kinetic_energy())
    error  = np.abs(solver.velocity() - _vortex(solver.space().coordinates())).max()
    print(wall, 'energy', energy[0], energy[-1], 'error', error)
    assert error < 0.05 and max(energy) < energy[0] * (1.0 + 1.0e-3)


def test_what_is_refused(capsys):
    solver = PressureCorrectionSolver({'preconditioner': 'direct'})
    solver.set_mesh(box_mesh((2, 2)))
    solver.impose(None)
    with pytest.raises(ValueError, match='jacobi'):
        solver.finalize_for_run()
    solver = PressureCorrectionSolver({'mu': 0.01, 'linear_maxiter': 1})
    solver.set_mesh(box_mesh((4, 4)))
    solver.impose(None)
    solver.impose(lambda x: x[:, 1] > 1.0 - 1.0e-9, (1.0, 0.0))
    with pytest.raises(NotImplementedError):
        solver.solve_steady()
    # a linear solver stopped too early: the state is kept
    assert not solver.step()
    assert solver.ctime() == 0.0 and float(tf.norm(solver.U())) == 0.0


@pytest.mark.parametrize('total', [False, True])
def test_given_pressures_give_the_steady_flow_of_the_monolithic_solver(total):
    """A channel driven by a pressure drop, with the symmetric stress (the default). The
    pressure at the given points has the viscous part of the normal stress too: the
    steady flow is the one of NavierStokesSolver, whose condition is on the normal
    stress. Imposing p = P at the points left 3e-2 of a speed of 0.13, and 0.23 on the
    pressure."""
    flow = []
    for kind in (NavierStokesSolver, PressureCorrectionSolver):
        config = {'mu': 0.5, 'dt': 0.5, 'linear_toll': 1.0e-8}
        config.update({'preconditioner': 'direct'} if kind is NavierStokesSolver else {'sweeps': 4})
        solver = kind(config)
        solver.set_mesh(box_mesh((6, 3), (2.0, 1.0)))
        solver.impose(_walls)
        solver.impose_pressure(_left, 1.0, total)
        solver.impose_pressure(lambda x: x[:, 0] > 2.0 - 1.0e-9, 0.0, total)
        if kind is NavierStokesSolver:
            assert solver.solve_steady()
        else:
            for _ in range(20):
                assert solver.step()
        flow.append((solver.velocity(), solver.pressure()))
    gap = (np.abs(flow[1][0] - flow[0][0]).max(), np.abs(flow[1][1] - flow[0][1]).max())
    print('given pressure, total', total, 'gap to the monolithic flow', gap, 'speed', np.abs(flow[0][0]).max())
    assert np.abs(flow[0][0]).max() > 0.1 and gap[0] < 1.0e-7 and gap[1] < 1.0e-6


def test_standard_form_with_an_open_end_is_reported(capsys):
    """phi = 0 on an open end keeps p there at its first value without the rotational term:
    the flow is not the monolithic one (3.6e-2 of a speed of 0.13 in a channel)."""
    for rotational, expected in ((False, True), (True, False)):
        solver = PressureCorrectionSolver({'mu': 0.5, 'rotational': rotational})
        solver.set_mesh(box_mesh((4, 2), (2.0, 1.0)))
        solver.impose(_left, _parabola)
        solver.impose(_walls)
        solver.finalize_for_run()
        assert ('rotational False and an open boundary' in capsys.readouterr().out) == expected


@pytest.mark.parametrize('total', [False, True])
def test_a_restart_from_the_steady_flow_stays_there(total):
    """set_initial_condition with the pressure of a flow: at the given points its viscous
    part is what it holds beyond the given value. The first step took all of it as given,
    and the steady flow of NavierStokesSolver moved by 6.8e-3 of a speed of 0.13 (9e-2 on
    the pressure)."""
    flow = NavierStokesSolver({'mu': 0.5, 'linear_toll': 1.0e-10, 'preconditioner': 'direct'})
    run  = PressureCorrectionSolver({'mu': 0.5, 'dt': 0.5, 'linear_toll': 1.0e-10, 'sweeps': 4})
    for solver in (flow, run):
        solver.set_mesh(box_mesh((6, 3), (2.0, 1.0)))
        solver.impose(_walls)
        solver.impose_pressure(_left, 1.0, total)
        solver.impose_pressure(lambda x: x[:, 0] > 2.0 - 1.0e-9, 0.0, total)
    assert flow.solve_steady()
    run.finalize_for_run()
    run.set_initial_condition(flow.velocity(), 0.0, flow.pressure())
    assert run.step()
    gap = (np.abs(run.velocity() - flow.velocity()).max(), np.abs(run.pressure() - flow.pressure()).max())
    print('restart, total', total, 'gap after a step', gap)
    assert gap[0] < 1.0e-7 and gap[1] < 1.0e-6


def test_a_given_pressure_on_a_running_flow_keeps_it():
    """A static pressure of 0 given on the open half of the outlet of a steady flow is
    the same condition: the first step took the given part of the pressure of the first
    step of the run (1e-2 away), then all the pressure at the new points (1.8e-2). The
    points given before keep their given part, the new ones take 0."""
    run = PressureCorrectionSolver({'mu': 0.5, 'dt': 0.5, 'linear_toll': 1.0e-10, 'sweeps': 4})
    run.set_mesh(box_mesh((6, 4), (2.0, 1.0)))
    run.impose(_walls)
    run.impose_pressure(_left, 1.0, False)
    run.impose_pressure(lambda x: (x[:, 0] > 2.0 - 1.0e-9) & (x[:, 1] < 0.5), 0.0, False)
    run.finalize_for_run()
    for _ in range(60):
        assert run.step()
    steady = run.velocity()
    assert run.step() and np.abs(run.velocity() - steady).max() < 1.0e-8
    run.impose_pressure(lambda x: (x[:, 0] > 2.0 - 1.0e-9) & (x[:, 1] > 0.5), 0.0, False)
    assert run.step()
    gap = np.abs(run.velocity() - steady).max()
    print('a step after the new given pressure', gap, 'speed', np.abs(steady).max())
    assert gap < 1.0e-8


def test_the_rotational_term_of_the_symmetric_stress():
    """div 2 mu eps(u) = -mu curl curl u + 2 mu grad div u: the rotational term is 2 mu div
    u. A channel driven by a pressure that grows from 0, against the monolithic solver at
    the same step: the gap on the velocity was 1.6e-2 with mu div u, 6.2e-3 with 2 mu."""
    P    = lambda t: 2.0 * np.sin(np.pi * t)**2
    flow = []
    for kind in (NavierStokesSolver, PressureCorrectionSolver):
        config = {'mu': 0.1, 'dt': 0.1, 'linear_toll': 1.0e-10}
        config.update({'preconditioner': 'direct'} if kind is NavierStokesSolver else {'sweeps': 2})
        solver = kind(config)
        solver.set_mesh(box_mesh((8, 4), (2.0, 1.0)))
        solver.impose(_walls)
        solver.impose_pressure(_left, P, False)
        solver.impose_pressure(lambda x: x[:, 0] > 2.0 - 1.0e-9, 0.0, False)
        solver.finalize_for_run()
        for _ in range(6):
            assert solver.step()
        flow.append((solver.velocity(), solver.pressure()))
    gap = (np.abs(flow[1][0] - flow[0][0]).max(), np.abs(flow[1][1] - flow[0][1]).max())
    print('rising pressure drop, gap to the monolithic flow', gap)
    assert gap[0] < 7.0e-3 and gap[1] < 2.0e-2


def test_a_fluid_at_rest_stays_at_rest():
    """The mass solve of the projection has a zero right-hand side at rest: CG reported it
    as not converged, and step() failed."""
    solver = PressureCorrectionSolver({'mu': 0.1})
    solver.set_mesh(box_mesh((3, 3, 3)))
    solver.impose(None)
    solver.finalize_for_run()
    for _ in range(2):
        assert solver.step()
    assert np.abs(solver.velocity()).max() == 0.0


@pytest.mark.parametrize('kind', [NavierStokesSolver, PressureCorrectionSolver])
def test_a_failed_step_keeps_the_equations_of_the_last_one(kind):
    """A step that fails left the given pressures at t + dt and, in the monolithic solver,
    the old states of the failed step: reaction() then mixed them with the present
    state."""
    solver = kind({'mu': 0.5, 'dt': 0.2, 'linear_toll': 1.0e-8, **({'preconditioner': 'direct'} if kind is NavierStokesSolver else {})})
    solver.set_mesh(box_mesh((6, 3), (2.0, 1.0)))
    solver.impose(_walls)
    pressure = solver.impose_pressure(_left, lambda t: 1.0 + t, False)
    solver.impose_pressure(lambda x: x[:, 0] > 2.0 - 1.0e-9, 0.0, False)
    for _ in range(2):
        assert solver.step()
    before = solver.reaction(_walls)
    if kind is NavierStokesSolver:
        solver.NonlinearSolver()._maxiter = 0
    else:
        solver._VelocityMass.set_maxiter(1)
    assert not solver.step()
    after  = solver.reaction(_walls)
    print(kind.__name__, 'reaction of the walls before', before, 'after a failed step', after)
    np.testing.assert_allclose(after, before, rtol=1.0e-12, atol=1.0e-14)


def test_pressure_correction_refuses_a_flow_without_density():
    """The correction is grad(phi)/(rho a0): with rho = 0 every step failed with no reason."""
    solver = PressureCorrectionSolver({'rho': 0.0})
    solver.set_mesh(box_mesh((2, 2)))
    solver.impose(None)
    with pytest.raises(ValueError, match='rho'):
        solver.finalize_for_run()


@pytest.mark.parametrize('kind', [NavierStokesSolver, PressureCorrectionSolver])
def test_an_error_in_a_step_keeps_the_equations_of_the_last_one(kind):
    """A failed step put back the data and the equations of the last one, but not an
    error raised in it (a singular factor): reaction() then mixed the two steps."""
    solver = kind({'mu': 0.5, 'dt': 0.2, 'linear_toll': 1.0e-8, **({'preconditioner': 'direct'} if kind is NavierStokesSolver else {})})
    solver.set_mesh(box_mesh((6, 3), (2.0, 1.0)))
    solver.impose(_walls)
    solver.impose_pressure(_left, lambda t: 1.0 + t, False)
    solver.impose_pressure(lambda x: x[:, 0] > 2.0 - 1.0e-9, 0.0, False)
    for _ in range(2):
        assert solver.step()
    before = solver.reaction(_walls)

    def broken(*args, **kwargs):
        raise FloatingPointError('a singular factor')

    if kind is NavierStokesSolver:
        solver.NonlinearSolver().solve = broken
    else:
        solver._sweep = broken
    with pytest.raises(FloatingPointError):
        solver.step()
    np.testing.assert_allclose(solver.reaction(_walls), before, rtol=1.0e-12, atol=1.0e-14)
    assert np.isclose(solver.ctime(), 0.4)


@pytest.mark.parametrize('kind', [NavierStokesSolver, PressureCorrectionSolver])
def test_an_interruption_of_a_step_keeps_the_equations_of_the_last_one(kind):
    """Only an Exception gave back the equations of the last step: after a
    KeyboardInterrupt in a step reaction() moved by 2e-2."""
    solver = kind({'mu': 0.5, 'dt': 0.2, 'linear_toll': 1.0e-8, **({'preconditioner': 'direct'} if kind is NavierStokesSolver else {})})
    solver.set_mesh(box_mesh((6, 3), (2.0, 1.0)))
    solver.impose(_walls)
    solver.impose_pressure(_left, lambda t: 1.0 + t, False)
    solver.impose_pressure(lambda x: x[:, 0] > 2.0 - 1.0e-9, 0.0, False)
    for _ in range(2):
        assert solver.step()
    before = solver.reaction(_walls)

    def stopped(*args, **kwargs):
        raise KeyboardInterrupt()

    if kind is NavierStokesSolver:
        solver.NonlinearSolver().solve = stopped
    else:
        solver._sweep = stopped
    with pytest.raises(KeyboardInterrupt):
        solver.step()
    np.testing.assert_allclose(solver.reaction(_walls), before, rtol=1.0e-12, atol=1.0e-14)
    assert np.isclose(solver.ctime(), 0.4)


@pytest.mark.parametrize('kind', [NavierStokesSolver, PressureCorrectionSolver])
def test_a_second_set_up_keeps_the_flow_and_its_history(kind):
    """A second finalize_for_run (an impose, a slip wall) dropped the history of
    PressureCorrectionSolver: its next step took the velocities that are not projected,
    a flow 3e-2 away. A new mesh of another size made the next step fail on the old
    state of both solvers."""
    def build():
        solver = kind({'mu': 0.05, 'dt': 0.05, 'linear_toll': 1.0e-11, 'toll': 1.0e-12,
                       **({'preconditioner': 'direct'} if kind is NavierStokesSolver else {'sweeps': 2, 'poisson_toll': 1.0e-11})})
        solver.set_mesh(box_mesh((8, 4), (2.0, 1.0)))
        solver.impose(_walls)
        solver.impose_pressure(_left, lambda t: 1.0 + 0.5 * np.sin(3.0 * t), True)
        solver.impose_pressure(lambda x: x[:, 0] > 2.0 - 1.0e-9, 0.0, False)
        return(solver)

    first, again = build(), build()
    for _ in range(3):
        assert first.step() and again.step()
    reaction     = again.reaction(_walls)
    again.finalize_for_run()
    # and the equations of the last step: the new form started at time 0 (3.9% away)
    np.testing.assert_allclose(again.reaction(_walls), reaction, rtol=1.0e-12, atol=1.0e-14)
    for _ in range(3):
        assert first.step() and again.step()
    gap = np.abs(first.velocity() - again.velocity()).max() / np.abs(first.velocity()).max()
    print(kind.__name__, 'after a second set-up', gap)
    assert gap < 1.0e-10
    again.set_mesh(box_mesh((10, 5), (2.0, 1.0)))
    if kind is PressureCorrectionSolver:
        # a set-up that fails once after the new mesh kept the history of the old one
        build = again._build_poisson

        def once(*args):
            again._build_poisson = build
            raise RuntimeError('an error in the set-up')

        again._build_poisson = once
        with pytest.raises(RuntimeError):
            again.finalize_for_run()
    again.finalize_for_run()
    assert again.step()
    # a mesh with as many unknowns starts at rest too (the old flow was read on its nodes)
    again.set_mesh(box_mesh((10, 5), (4.0, 0.5)))
    again.finalize_for_run()
    assert np.abs(again.U().numpy()).max() == 0.0


def _driven(kind, mesh):
    """ a channel driven by a given pressure that changes in time """
    solver = kind({'mu': 0.05, 'dt': 0.05, **({'preconditioner': 'direct'} if kind is NavierStokesSolver else {})})
    solver.set_mesh(mesh)
    solver.impose(_walls)
    solver.impose_pressure(_left, lambda t: 1.0 + 0.5 * np.sin(3.0 * t), True)
    solver.impose_pressure(lambda x: x[:, 0] > x[:, 0].max() - 1.0e-9, 0.0, False)
    return(solver)


@pytest.mark.parametrize('kind', [NavierStokesSolver, PressureCorrectionSolver])
def test_what_a_set_up_keeps_and_drops(kind):
    """A set-up that failed and was tried again lost the equations of the last step
    (reaction 4.2% away); a new mesh of as many unknowns with set_U kept the equations
    (and, in the pressure correction, the history: a step 60% away); a new initial
    condition kept the equations of the last step and the data of its time."""
    solver = _driven(kind, box_mesh((8, 4), (2.0, 1.0)))
    for _ in range(3):
        assert solver.step()
    before = solver.reaction(_walls)
    build  = solver._new_preconditioner

    def once(*args):
        solver._new_preconditioner = build
        raise RuntimeError('an error in the set-up')

    solver._new_preconditioner = once
    with pytest.raises(RuntimeError):
        solver.finalize_for_run()
    solver.finalize_for_run()
    np.testing.assert_allclose(solver.reaction(_walls), before, rtol=1.0e-12, atol=1.0e-14)
    # a new mesh of as many unknowns, and its own state given with set_U
    mesh   = box_mesh((8, 4), (4.0, 0.5))
    size   = solver.U().shape[0]
    solver.set_mesh(mesh)
    solver.set_U(np.zeros((size, 1)))
    solver.finalize_for_run()
    fresh  = _driven(kind, mesh)
    fresh.finalize_for_run()
    fresh.set_initial_condition(lambda x: np.zeros((x.shape[0], 2)), solver.ctime())
    np.testing.assert_allclose(solver.reaction(_walls), fresh.reaction(_walls), rtol=1.0e-12, atol=1.0e-14)
    assert solver.step() and fresh.step()
    gap    = np.abs(solver.velocity() - fresh.velocity()).max() / np.abs(fresh.velocity()).max()
    print(kind.__name__, 'a step after the new mesh, against a new solver', gap)
    assert gap < 1.0e-10
    # a new initial condition: the equations of a start at rest at its time
    solver.set_initial_condition(lambda x: np.zeros((x.shape[0], 2)), 0.7)
    other  = _driven(kind, mesh)
    other.finalize_for_run()
    other.set_initial_condition(lambda x: np.zeros((x.shape[0], 2)), 0.7)
    np.testing.assert_allclose(solver.reaction(_walls), other.reaction(_walls), rtol=1.0e-12, atol=1.0e-14)


@pytest.mark.parametrize('kind', [NavierStokesSolver, PressureCorrectionSolver])
def test_a_given_state_starts_with_no_history(kind):
    """set_U kept the old velocity of BDF2 and, in the pressure correction, the old
    corrections: the next step was 118% (10 times the flow) away from a start at rest
    from the same state. A selection that takes no facet made every later set-up fail;
    sweeps 0 and time_order 3 failed in a step; a pressure of the wrong size left the
    new velocity at the new time."""
    mesh   = box_mesh((8, 4), (2.0, 1.0))
    solver = _driven(kind, mesh)
    for _ in range(3):
        assert solver.step()
    fresh  = _driven(kind, mesh)
    fresh.finalize_for_run()
    fresh.set_initial_condition(lambda x: np.zeros((x.shape[0], 2)), solver.ctime())
    solver.set_U(fresh.U())
    np.testing.assert_allclose(solver.reaction(_walls), fresh.reaction(_walls), rtol=1.0e-12, atol=1.0e-14)
    assert solver.step() and fresh.step()
    gap    = np.abs(solver.velocity() - fresh.velocity()).max() / np.abs(fresh.velocity()).max()
    print(kind.__name__, 'a step after set_U, against a start at rest', gap)
    # to the tolerances of the solvers (the old preconditioner is kept): 2e-8, and 4e-6
    # with the Poisson tolerance 1e-6 of the pressure correction
    assert gap < 1.0e-4
    with pytest.raises(ValueError, match='no boundary facet'):
        solver.add_slip_wall(lambda x: x[:, 0] > 5.0, 10.0)
    with pytest.raises(ValueError, match='no boundary facet'):
        solver.impose(lambda x: x[:, 0] > 5.0)
    with pytest.raises(ValueError, match='set_U'):
        solver.set_U(np.zeros((10, 1)))
    assert solver.step()
    # before the first set-up and after a new mesh
    other  = kind({'mu': 0.1})
    other.set_mesh(mesh)
    with pytest.raises(ValueError, match='no boundary facet'):
        other.add_slip_wall(lambda x: x[:, 0] > 5.0, 10.0)
    solver.set_mesh(box_mesh((6, 3), (2.0, 1.0)))
    with pytest.raises(ValueError, match='no boundary facet'):
        solver.impose_pressure(lambda x: x[:, 0] > 5.0, 0.0)
    # an initial condition that fails keeps a state given with set_U (it went)
    size   = fresh.U().shape[0]
    given  = _driven(kind, mesh)
    given.set_U(0.3 * np.ones((size, 1)))
    with pytest.raises(ValueError):
        given.set_initial_condition(np.zeros((7, 2)), 0.0)
    np.testing.assert_array_equal(given.U(), 0.3 * np.ones((size, 1)))
    # as set_U gives it to a ready solver: a second set-up keeps the equations of the
    # step (the flag left set moved the reaction by 5.6%)
    assert given.step()
    reaction = given.reaction(_walls)
    given.finalize_for_run()
    np.testing.assert_allclose(given.reaction(_walls), reaction, rtol=0.0, atol=1.0e-11)
    # with no given state the state of the set-up stays (None: every later call failed)
    bare   = _driven(kind, mesh)
    with pytest.raises(ValueError):
        bare.set_initial_condition(np.zeros((7, 2)), 0.0)
    assert bare.U() is not None and bare.step()
    fresh  = _driven(kind, mesh)
    fresh.set_U(np.zeros((10, 1)))
    with pytest.raises(ValueError, match='set_U'):
        fresh.finalize_for_run()
    # an initial condition takes its place (its set-up failed the same way)
    fresh.set_initial_condition(lambda x: np.zeros((x.shape[0], 2)), 0.0)
    assert fresh.step()
    time   = solver.ctime()
    if kind is PressureCorrectionSolver:
        with pytest.raises(ValueError, match='pressures for'):
            solver.set_initial_condition(lambda x: np.zeros((x.shape[0], 2)), 0.0, np.zeros(3))
        assert solver.ctime() == time
        for sweeps in (0, 2.5):
            with pytest.raises(ValueError, match='sweeps'):
                kind({'sweeps': sweeps})
    with pytest.raises(ValueError, match='time_order'):
        kind({'time_order': 3})


def test_a_restart_with_a_pressure_then_a_given_pressure():
    """A restart from the steady flow with its pressure, then a static 0 given on the open
    outlet (the same condition): with no given pressure at the restart the first step
    took all the pressure there as given (1.7e-2 of the speed away)."""
    flow = NavierStokesSolver({'mu': 0.5, 'linear_toll': 1.0e-10, 'preconditioner': 'direct'})
    run  = PressureCorrectionSolver({'mu': 0.5, 'dt': 0.5, 'linear_toll': 1.0e-10, 'sweeps': 4})
    for solver in (flow, run):
        solver.set_mesh(box_mesh((6, 4), (2.0, 1.0)))
        solver.impose(_walls)
        solver.impose(_left, _parabola)
    assert flow.solve_steady()
    run.finalize_for_run()
    run.set_initial_condition(flow.velocity(), 0.0, flow.pressure())
    run.impose_pressure(lambda x: x[:, 0] > 2.0 - 1.0e-9, 0.0, False)
    assert run.step()
    gap = np.abs(run.velocity() - flow.velocity()).max()
    print('a step after the restart and the given pressure', gap, 'speed', np.abs(flow.velocity()).max())
    assert gap < 1.0e-8


def test_given_pressures_on_the_same_facets_or_on_walls():
    """Two given pressures on the same facets: NavierStokesSolver adds them, the pressure
    correction made a third flow (1.3e-2 away), and refuses them now. A selection that also
    takes wall facets put the given value into free rows of the Poisson problem (2.4e-2 of
    the speed); it changes nothing now, as in NavierStokesSolver."""
    solver = PressureCorrectionSolver({'mu': 0.5, 'dt': 0.5})
    solver.set_mesh(box_mesh((6, 3), (2.0, 1.0)))
    solver.impose_pressure(_left, 1.0, False)
    with pytest.raises(ValueError, match='shares facets'):
        solver.impose_pressure(lambda x: x[:, 0] < 0.2, 0.5, False)
    # on a slip wall (5.7e-2 from NavierStokesSolver), in both orders
    with pytest.raises(ValueError, match='slip wall'):
        solver.add_slip_wall(lambda x: x[:, 0] < 0.2, 30.0)
    solver.add_slip_wall(lambda x: x[:, 1] > 1.0 - 1.0e-9, 30.0)
    with pytest.raises(ValueError, match='slip wall'):
        solver.impose_pressure(lambda x: x[:, 0] > 1.8, 0.0, False)
    # of the same value they may meet
    solver.impose_pressure(lambda x: x[:, 1] < 1.0e-9, 1.0, False)
    # two of different values that meet at an open point (0.5 of the speed at a corner),
    # refused at the set-up; at a point of a wall only they may (they were refused)
    corner = PressureCorrectionSolver({'mu': 0.5, 'dt': 0.5})
    corner.set_mesh(box_mesh((6, 3), (2.0, 1.0)))
    corner.impose_pressure(_left, 1.0, False)
    corner.impose_pressure(lambda x: x[:, 1] < 1.0e-9, 0.3, False)
    with pytest.raises(ValueError, match='meet at a point'):
        corner.finalize_for_run()
    # the later one was dropped: the next set-up runs (it raised again and again)
    corner.finalize_for_run()
    # in a run, refused when given, and the run goes on
    with pytest.raises(ValueError, match='meet at a point'):
        corner.impose_pressure(lambda x: x[:, 1] > 1.0 - 1.0e-9, 0.3, False)
    assert corner.step()
    wall   = PressureCorrectionSolver({'mu': 0.5, 'dt': 0.5})
    wall.set_mesh(box_mesh((6, 3), (2.0, 1.0)))
    wall.impose(_walls)
    wall.impose_pressure(lambda x: x[:, 0] < 0.2, 1.0, False)
    wall.impose_pressure(lambda x: (x[:, 0] > 0.2) & (x[:, 0] < 0.6) & _walls(x), 0.0, False)
    wall.finalize_for_run()
    # before a mesh, and on the whole boundary: checked at the set-up (they raised)
    other  = PressureCorrectionSolver({'mu': 0.5, 'dt': 0.5})
    other.impose_pressure(None, 0.0, False)
    other.add_slip_wall(_walls, 30.0)
    other.set_mesh(box_mesh((6, 3), (2.0, 1.0)))
    with pytest.raises(ValueError, match='slip wall'):
        other.finalize_for_run()
    flows = []
    for select in (_left, lambda x: x[:, 0] < 0.2):
        solver = PressureCorrectionSolver({'mu': 0.0, 'dt': 0.05, 'linear_toll': 1.0e-10, 'graddiv': 0.1, 'sweeps': 6})
        solver.set_mesh(box_mesh((6, 3), (2.0, 1.0)))
        solver.impose(_walls)
        solver.impose_pressure(select, 0.5, False)
        solver.impose_pressure(lambda x: x[:, 0] > 2.0 - 1.0e-9, 0.0, False)
        for _ in range(10):
            assert solver.step()
        flows.append(solver.velocity())
    print('wall facets in the selection change the velocity by', np.abs(flows[0] - flows[1]).max())
    np.testing.assert_allclose(flows[1], flows[0], rtol=0.0, atol=1.0e-12)


def test_given_pressures_without_viscosity_with_grad_div():
    """With mu = 0 and graddiv > 0 the points of a given pressure took P without the part of
    the rotational term: the flow of a nozzle stayed 1.7e-2 of the speed away from that of
    NavierStokesSolver, whatever the sweeps."""
    mesh   = box_mesh((8, 4), (2.0, 1.0), transform=lambda x: np.stack([x[:, 0], x[:, 1] * (1.0 - 0.15 * x[:, 0])], axis=1))
    flows  = []
    for kind in (NavierStokesSolver, PressureCorrectionSolver):
        config = {'mu': 0.0, 'graddiv': 1.0, 'dt': 0.02, 'linear_toll': 1.0e-11}
        config.update({'preconditioner': 'direct', 'toll': 1.0e-12} if kind is NavierStokesSolver else {'sweeps': 10, 'poisson_toll': 1.0e-12})
        solver = kind(config)
        solver.set_mesh(mesh)
        solver.impose(lambda x: x[:, 1] < 1.0e-9, 0.0, 1)
        solver.add_slip_wall(lambda x: x[:, 1] > 1.0 - 0.15 * x[:, 0] - 1.0e-6, 30.0)
        solver.impose_pressure(_left, 1.0, False)
        solver.impose_pressure(lambda x: x[:, 0] > 2.0 - 1.0e-9, 0.0, False)
        for _ in range(3):
            assert solver.step()
        flows.append(solver.velocity())
    gap = np.abs(flows[1] - flows[0]).max() / np.abs(flows[0]).max()
    print('gap to NavierStokesSolver', gap)
    assert gap < 1.0e-7


def test_a_pressure_that_takes_wall_facets_and_a_set_up_that_fails(capsys):
    """A given pressure whose selection takes wall facets took the corner of the open facet
    of another pressure: the two were refused (and, let through, the corner took the wrong
    value: 0.60 of the speed). A set-up that failed left a form at time 0 (reaction() 1.8%
    away). With mu = 0 and graddiv = 0 an open boundary with no given pressure had no warning
    (6.4e-2 from NavierStokesSolver)."""
    right = lambda x: x[:, 0] > 2.0 - 1.0e-9
    flows = []
    for select in (_left, lambda x: _left(x) | (x[:, 1] < 1.0e-9)):
        solver = PressureCorrectionSolver({'mu': 0.5, 'dt': 0.05, 'linear_toll': 1.0e-11, 'sweeps': 10, 'poisson_toll': 1.0e-12})
        solver.set_mesh(box_mesh((6, 3), (2.0, 1.0)))
        solver.impose(_walls)
        solver.impose_pressure(select, 1.0, False)
        solver.impose_pressure(right, 0.0, False)
        for _ in range(3):
            assert solver.step()
        flows.append(solver.velocity())
    np.testing.assert_allclose(flows[1], flows[0], rtol=0.0, atol=1.0e-12)
    for kind in (NavierStokesSolver, PressureCorrectionSolver):
        solver = kind({'mu': 0.5, 'dt': 0.05})
        solver.set_mesh(box_mesh((6, 3), (2.0, 1.0)))
        solver.impose(lambda x: x[:, 1] < 1.0e-9)
        lid    = lambda x: x[:, 1] > 1.0 - 1.0e-9
        solver.impose(lid, (1.0, 0.0))
        solver.impose_pressure(_left, 1.0, False)
        for _ in range(3):
            assert solver.step()
        before = solver.reaction(lid)
        if kind is PressureCorrectionSolver:
            solver.impose_pressure(lambda x: (x[:, 0] > 2.0 - 1.0e-9) & (x[:, 1] > 0.4), 0.0, False)
            solver.impose_pressure(lambda x: (x[:, 0] > 2.0 - 1.0e-9) & (x[:, 1] < 0.4), 0.2, False)
        else:
            solver.impose(lambda x: x[:, 1] < 1.0e-9)
            solver._preconditioner = 'unknown'
        with pytest.raises(ValueError):
            solver.finalize_for_run()
        np.testing.assert_allclose(solver.reaction(lid), before, rtol=0.0, atol=1.0e-12)
    capsys.readouterr()
    euler = PressureCorrectionSolver({'mu': 0.0, 'dt': 0.05})
    euler.set_mesh(box_mesh((6, 3), (2.0, 1.0)))
    euler.impose(_walls)
    euler.impose(_left, _parabola)
    euler.finalize_for_run()
    assert 'mu = 0, graddiv = 0 and an open boundary' in capsys.readouterr().out


def test_the_force_of_a_slip_wall_and_a_failed_set_up():
    """reaction() left out the force of a slip wall (no fixed unknown): a fluid at rest on a
    slip floor had a reaction of 0, where its weight is 1. A failed set-up left its own
    forms: a pressure it dropped stayed in reaction() (2.8%), and a state given with set_U
    read the given pressures at time 0 (11.5%)."""
    bottom = lambda x: x[:, 1] < 1.0e-9
    sides  = lambda x: np.minimum(x[:, 0], 1.0 - x[:, 0]) < 1.0e-9
    for kind in (NavierStokesSolver, PressureCorrectionSolver):
        for slip in (False, True):
            solver = kind({'mu': 1.0, 'dt': 0.1, 'body_force': (0.0, -1.0)})
            solver.set_mesh(box_mesh((8, 8)))
            solver.impose(sides)
            if slip:
                solver.add_slip_wall(bottom, 240.0)
            else:
                solver.impose(bottom)
            for _ in range(4):
                assert solver.step()
            # the projection starts with a transient of its splitting (0.86, then 0.99 also
            # with a no-slip floor)
            toll = 1.0e-8 if kind is NavierStokesSolver else 1.0e-2
            np.testing.assert_allclose(solver.reaction(bottom), [0.0, 1.0], atol=toll)
            np.testing.assert_allclose(solver.reaction(lambda x: np.ones(x.shape[0], dtype=bool)), [0.0, 1.0], atol=toll)

    lid    = lambda x: x[:, 1] > 1.0 - 1.0e-9
    solver = PressureCorrectionSolver({'mu': 0.5, 'dt': 0.05})
    solver.set_mesh(box_mesh((6, 3), (2.0, 1.0)))
    solver.impose(bottom)
    solver.impose(lid, (1.0, 0.0))
    solver.impose_pressure(_left, 1.0, False)
    for _ in range(3):
        assert solver.step()
    before = solver.reaction(bottom)
    solver.impose_pressure(lambda x: (x[:, 0] > 2.0 - 1.0e-9) & (x[:, 1] > 0.4), 0.0, False)
    solver.impose_pressure(lambda x: (x[:, 0] > 2.0 - 1.0e-9) & (x[:, 1] < 0.4), 0.2, False)
    with pytest.raises(ValueError):
        solver.finalize_for_run()
    np.testing.assert_allclose(solver.reaction(bottom), before, rtol=0.0, atol=1.0e-12)

    solver = NavierStokesSolver({'mu': 0.5, 'dt': 0.05})
    solver.set_mesh(box_mesh((6, 3), (2.0, 1.0)))
    solver.impose(bottom)
    solver.impose(lid, (1.0, 0.0))
    solver.impose_pressure(_left, lambda t: 1.0 + 10.0 * t, False)
    for _ in range(3):
        assert solver.step()
    U = solver.U()
    solver.set_U(U)
    ready = solver.reaction(bottom)
    solver.impose(bottom)
    solver.set_U(U)
    solver._preconditioner = 'unknown'
    with pytest.raises(ValueError):
        solver.finalize_for_run()
    np.testing.assert_allclose(solver.reaction(bottom), ready, rtol=0.0, atol=1.0e-12)


def test_a_state_given_before_a_set_up_and_an_initial_condition_that_fails():
    """A state given with set_U to a solver that is not ready kept the old states of the
    last step in reaction() (4e-4 away for the same state); an initial condition whose
    set-up failed left the forms of that set-up at time 0 (11.5%)."""
    bottom = lambda x: x[:, 1] < 1.0e-9
    lid    = lambda x: x[:, 1] > 1.0 - 1.0e-9
    for kind in (NavierStokesSolver, PressureCorrectionSolver):
        solver = kind({'mu': 0.5, 'dt': 0.05})
        solver.set_mesh(box_mesh((6, 3), (2.0, 1.0)))
        solver.impose(bottom)
        solver.impose(lid, (1.0, 0.0))
        solver.impose_pressure(_left, lambda t: 1.0 + 10.0 * t, False)
        for _ in range(3):
            assert solver.step()
        U     = solver.U()
        solver.set_U(U)
        ready = solver.reaction(bottom)
        solver.impose(bottom)
        solver.set_U(U)
        np.testing.assert_allclose(solver.reaction(bottom), ready, rtol=0.0, atol=1.0e-12)
        good  = solver._preconditioner
        solver._preconditioner = 'unknown'
        with pytest.raises(ValueError):
            solver.set_initial_condition(lambda x: np.zeros((x.shape[0], 2)), solver.ctime())
        np.testing.assert_allclose(solver.reaction(bottom), ready, rtol=0.0, atol=1.0e-12)
        solver._preconditioner = good
        solver.finalize_for_run()
        np.testing.assert_allclose(solver.reaction(bottom), ready, rtol=0.0, atol=1.0e-12)


def test_a_dropped_total_pressure_errors_kept_and_arrays_on_the_device(tmp_path):
    """The coupling of a total pressure stayed after a set-up that dropped it (4.6% of the
    speed on a mesh of as many nodes); the error of a failed initial condition was hidden
    by one of the given state that came back (of the wrong size, or None after a new mesh);
    a derived class with no __init__ did not read mesh_file_name; the element arrays can
    stay on the device (device_arrays), with the same results."""
    walls = lambda x: np.minimum(x[:, 1], 1.0 - x[:, 1]) < 1.0e-9
    right = lambda x: x[:, 0] > 2.0 - 1.0e-9
    low   = lambda x: (x[:, 0] < 1.0e-9) & (x[:, 1] < 0.45)
    high  = lambda x: (x[:, 0] < 1.0e-9) & (x[:, 1] > 0.55)
    knots = np.array([0.0, 0.1, 0.2, 0.3, 0.38, 0.5, 0.62, 0.7, 0.8, 0.9, 1.0])

    def warp(x):
        x       = x.copy()
        x[:, 1] = np.interp(x[:, 1], np.linspace(0.0, 1.0, 11), knots)
        return(x)
    other  = box_mesh((10, 10), (2.0, 1.0), warp)
    solver = PressureCorrectionSolver({'mu': 0.1, 'dt': 0.05})
    solver.set_mesh(box_mesh((10, 10), (2.0, 1.0)))
    solver.impose(walls)
    solver.impose(right, 0.0, 1)
    solver.impose_pressure(low, 1.0, False)
    solver.impose_pressure(high, 0.5, True)
    assert solver.step()
    solver.set_mesh(other)
    with pytest.raises(ValueError, match='meet'):
        solver.finalize_for_run()
    fresh = PressureCorrectionSolver({'mu': 0.1, 'dt': 0.05})
    fresh.set_mesh(other)
    fresh.impose(walls)
    fresh.impose(right, 0.0, 1)
    fresh.impose_pressure(low, 1.0, False)
    for _ in range(4):
        assert solver.step() and fresh.step()
    np.testing.assert_allclose(solver.velocity(), fresh.velocity(), rtol=0.0, atol=1.0e-12)

    bottom = lambda x: x[:, 1] < 1.0e-9
    for kind in (NavierStokesSolver, PressureCorrectionSolver):
        solver = kind({'mu': 0.5, 'dt': 0.05})
        solver.set_mesh(box_mesh((6, 3), (2.0, 1.0)))
        solver.impose(bottom)
        solver.set_U(np.zeros(7))
        solver._preconditioner = 'unknown'
        with pytest.raises(ValueError, match='preconditioner'):
            solver.set_initial_condition(lambda x: np.zeros((x.shape[0], 2)))
        solver = kind({'mu': 0.5, 'dt': 0.05})
        solver.set_mesh(box_mesh((6, 3), (2.0, 1.0)))
        solver.impose(bottom)
        solver.set_U(np.zeros(182))
        solver.set_mesh(box_mesh((6, 3), (2.0, 1.0)))
        with pytest.raises(ValueError, match='broadcast'):
            solver.set_initial_condition(np.zeros((5, 2)))

    class Derived(NavierStokesSolver):
        def _finish_set_up(self, kept):
            pass
    mesh = box_mesh((3, 2))
    mesh.saveMesh(str(tmp_path / 'square'))
    name = str(next(tmp_path.glob('square*')))
    assert Derived({'mesh_file_name': name}).Domain() is not None

    flows = []
    for kind in (NavierStokesSolver, PressureCorrectionSolver):
        for on_device in (False, True):
            solver = kind({'mu': 0.5, 'dt': 0.05, 'device_arrays': on_device})
            solver.set_mesh(box_mesh((6, 3), (2.0, 1.0)))
            solver.impose(walls)
            solver.impose_pressure(_left, 1.0, False)
            for _ in range(2):
                assert solver.step()
            flows.append(solver.velocity())
        np.testing.assert_allclose(flows[-1], flows[-2], rtol=1.0e-13, atol=1.0e-15)


def test_selections_that_could_never_be_removed(tmp_path):
    """Two pressures on the same facets, or one on a slip wall, given before the mesh were
    refused at every set-up, and a selection that takes no facet of a new mesh made every
    set-up fail: nothing could remove them. A derived class with an __init__ of its own did
    not read mesh_file_name. With nothing to solve in a sweep, iterations() gave the
    velocity iterations of an earlier one."""
    walls = lambda x: np.minimum(x[:, 1], 1.0 - x[:, 1]) < 1.0e-9
    for slip in (False, True):
        solver = PressureCorrectionSolver({'mu': 0.5, 'dt': 0.05})
        if slip:
            solver.add_slip_wall(_left, 10.0)
        else:
            solver.impose_pressure(_left, 1.0, False)
        solver.impose_pressure(_left, 0.5, False)
        solver.set_mesh(box_mesh((6, 3), (2.0, 1.0)))
        solver.impose(walls)
        with pytest.raises(ValueError, match='dropped'):
            solver.finalize_for_run()
        assert solver.step()

    right  = lambda x: x[:, 0] > 2.0 - 1.0e-9
    for kind in (NavierStokesSolver, PressureCorrectionSolver):
        solver = kind({'mu': 0.5, 'dt': 0.05})
        solver.set_mesh(box_mesh((6, 3), (2.0, 1.0)))
        solver.impose(walls)
        solver.impose_pressure(right, 0.0, False)
        assert solver.step()
        with pytest.raises(ValueError, match='take no boundary facet'):
            solver.set_mesh(box_mesh((3, 3), (1.0, 1.0)))
        assert solver.step()

    class Derived(NavierStokesSolver):
        def __init__(self, config: dict = None):
            self._extra : float = 1.0
            super().__init__(config)
    box_mesh((3, 2)).saveMesh(str(tmp_path / 'square'))
    solver = Derived({'mesh_file_name': str(next(tmp_path.glob('square*'))), 'extra': 2.0})
    solver.impose(None)
    solver.finalize_for_run()
    assert solver.Domain() is not None and solver._extra == 2.0

    solver = PressureCorrectionSolver({'mu': 0.5, 'dt': 0.05})
    solver.set_mesh(box_mesh((6, 3), (2.0, 1.0)))
    solver.impose(walls)
    solver.impose(_left, _parabola)
    assert solver.step()
    assert solver.iterations()[0] > 0
    solver.impose(_left, 0.0)
    solver.set_initial_condition(lambda x: np.zeros((x.shape[0], 2)), solver.ctime())
    assert solver.step()
    assert solver.iterations()[0] == 0


def test_derived_classes_components_and_nodes_of_another_mesh(tmp_path, capsys):
    """A derived class with an __init__ of its own read mesh_file_name at the first set-up,
    which dropped a state given with set_U before it (a start at rest); a derived
    PressureCorrectionSolver whose set_mesh needs its attributes could not be built. A
    component 2 in 2D imposed the value on the next nodes, with no word. Conditions given
    as nodes of the old mesh failed every set-up after set_mesh. The pinned pressure point
    in the PCD preconditioner (opt-in) of an enclosed flow saves GMRES iterations."""
    box_mesh((4, 4)).saveMesh(str(tmp_path / 'square'))
    name = str(next(tmp_path.glob('square*')))

    class Derived(NavierStokesSolver):
        def __init__(self, config: dict = None):
            self._extra : float = 1.0
            super().__init__(config)

    class Logged(PressureCorrectionSolver):
        def __init__(self, config: dict = None):
            super().__init__(config)
            self._meshes : list = []

        def set_mesh(self, mesh):
            self._meshes.append(mesh)
            super().set_mesh(mesh)
    assert len(Logged({'mesh_file_name': name})._meshes) == 1
    solver = Derived({'mesh_file_name': name, 'mu': 0.1, 'dt': 0.05})
    assert solver.Domain() is not None
    solver.impose(None)
    reference = NavierStokesSolver({'mesh_file_name': name})
    reference.impose(None)
    reference.finalize_for_run()
    x = reference.space().coordinates()
    U = np.zeros((reference.Assembler().size(), 1))
    U[:reference.space().size(), 0] = np.stack([np.sin(np.pi * x[:, 0]) * np.sin(np.pi * x[:, 1]), 0.0 * x[:, 0]], axis=1).ravel()
    solver.set_U(U)
    solver.finalize_for_run()
    np.testing.assert_allclose(solver.U().numpy(), U, rtol=1.0e-14, atol=1.0e-14)

    walls = lambda x: np.minimum(x[:, 1], 1.0 - x[:, 1]) < 1.0e-9
    for kind in (NavierStokesSolver, PressureCorrectionSolver):
        # given before the mesh: dropped at the set-up; with the mesh: refused at once
        solver = kind({'mu': 0.5, 'dt': 0.05})
        solver.impose(walls)
        with pytest.raises(ValueError, match='give their indices'):
            solver.impose(_left, 1.0, -1)
        solver.impose(_left, 1.0, 2)
        solver.set_mesh(box_mesh((6, 3), (2.0, 1.0)))
        with pytest.raises(ValueError, match='component above 1 are dropped'):
            solver.finalize_for_run()
        assert solver.step()
        with pytest.raises(ValueError, match='for a field of 2'):
            solver.impose(_left, 1.0, 2)
        assert solver.step()
        solver.impose(np.arange(3))
        assert solver.step()
        capsys.readouterr()
        solver.set_mesh(box_mesh((3, 2), (2.0, 1.0)))
        assert 'nodes of the old mesh are dropped' in capsys.readouterr().out
        assert solver.step()

    energy, iterations = [], []
    for pinned in (False, True):
        solver = NavierStokesSolver({'mu': 0.01, 'dt': 0.05, 'pcd_pinned': pinned})
        solver.set_mesh(box_mesh((12, 12)))
        solver.impose(None)
        solver.impose(lambda x: x[:, 1] > 1.0 - 1.0e-9, (1.0, 0.0))
        count = 0
        for _ in range(3):
            assert solver.step()
            count += sum(solver.NonlinearSolver().linear_history())
        energy.append(solver.kinetic_energy())
        iterations.append(count)
    print('GMRES iterations, PCD without and with the pinned point', iterations)
    np.testing.assert_allclose(energy[1], energy[0], rtol=1.0e-8)
    assert iterations[1] < iterations[0]


def test_conditions_of_a_wrong_shape_or_on_wrong_nodes(capsys):
    """A value of a wrong shape failed every step (and nothing removed it); one value per
    node with as many nodes as components went to the components, with no word. A mask
    of nodes became the nodes 0 and 1, a node out of range failed every set-up, and
    repeated components gave the first one the second value."""
    walls = lambda x: np.minimum(x[:, 1], 1.0 - x[:, 1]) < 1.0e-9
    for kind in (NavierStokesSolver, PressureCorrectionSolver):
        solver = kind({'mu': 0.5, 'dt': 0.05})
        solver.set_mesh(box_mesh((6, 3), (2.0, 1.0)))
        solver.impose(walls)
        with pytest.raises(ValueError, match='give their indices'):
            solver.impose(np.ones(10, dtype=bool))
        with pytest.raises(ValueError, match='once each'):
            solver.impose(_left, (1.0, 2.0), [0, 0])
        for wrong in ((_left, (1.0, 0.0, 0.0), None), (np.array([10**6]), 0.0, None),
                      (_left, lambda x, t: x[:, 1], None)):
            solver.impose(*wrong)
            with pytest.raises(ValueError):
                solver.finalize_for_run()
            assert 'the condition is dropped' in capsys.readouterr().out
            assert solver.step()
        # one value per node for one component: the parabolic inflow
        solver.impose(_left, lambda x, t: 4.0 * x[:, 1] * (1.0 - x[:, 1]), [0])
        assert solver.step()
        U = solver.U().numpy()[:solver.space().size(), 0].reshape(-1, 2)
        x = solver.space().coordinates()
        on = np.abs(x[:, 0]) < 1.0e-9
        np.testing.assert_allclose(U[on, 0], 4.0 * x[on, 1] * (1.0 - x[on, 1]), atol=1.0e-12)
