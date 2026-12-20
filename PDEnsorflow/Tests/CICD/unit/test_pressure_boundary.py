#!/usr/bin/env python
"""
    Tier-1 unit test for a given pressure, static or total, on an open boundary.

    Copyright 2022-2023 Cesare Corrado (c.corrado@imperial.ac.uk)
"""
import os
os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '2')

import numpy as np
import pytest

from nonlinear_helpers import cube_mesh, scipy_jacobian
from gpuSolve.entities.boxmesh import box_mesh
from gpuSolve.entities.functionspace import FunctionSpace
from gpuSolve.matrices.nonlinearAssembler import NonlinearAssembler
from gpuSolve.physics import NavierStokesSolver, PressureCorrectionSolver
from gpuSolve.physics.fluids import DynamicPressure, MomentumForm, NavierStokesForm, PressureBoundary

SOLVERS = {'monolithic': (NavierStokesSolver, {'preconditioner': 'direct', 'toll': 1.0e-10, 'toll_rel': 0.0}),
           'correction': (PressureCorrectionSolver, {'linear_toll': 1.0e-8, 'poisson_toll': 1.0e-10})}


def _left(x):
    return(x[:, 0] < 1.0e-9)


def _walls(x):
    return(np.minimum(x[:, 1], 1.0 - x[:, 1]) < 1.0e-9)


@pytest.mark.parametrize('dim', [2, 3])
@pytest.mark.parametrize('total', [True, False])
def test_tangent(dim, total):
    mesh  = cube_mesh(dim, 2, distort=0.03)
    vel   = FunctionSpace(mesh, {'order': 2, 'ncomp': dim})
    flow  = NavierStokesForm({'mu': 0.1, 'rho': 1.4})
    full  = NonlinearAssembler([vel, FunctionSpace(mesh, {'order': 1})], flow)
    full.add_boundary_form(PressureBoundary(lambda t: 2.0 + t, total, 1.4), _left)
    rng   = np.random.default_rng(0)
    U, V  = rng.standard_normal((2, full.size(), 1))
    h     = 1.0e-6
    diff  = (full.residual(U + h * V).numpy() - full.residual(U - h * V).numpy()) / (2.0 * h)
    assert np.abs(scipy_jacobian(full, U) @ V - diff).max() < 1.0e-7 * np.abs(diff).max()


@pytest.mark.parametrize('dim', [2, 3])
def test_dynamic_pressure_is_the_velocity_part(dim):
    """With w = u it is PressureBoundary at P = 0; it is linear in u."""
    mesh   = cube_mesh(dim, 2, distort=0.03)
    vel    = FunctionSpace(mesh, {'order': 2, 'ncomp': dim})
    rng    = np.random.default_rng(0)
    u, v   = rng.standard_normal((2, vel.size(), 1))
    force  = []
    for form in (PressureBoundary(0.0, True, 1.4), DynamicPressure(1.4)):
        problem = NonlinearAssembler([vel], MomentumForm(NavierStokesForm({'mu': 0.1, 'rho': 1.4})))
        problem.add_boundary_form(form, _left)
        problem.set_old_states([u, 0.0 * u])
        force.append(problem.residual(u).numpy())
    np.testing.assert_allclose(force[1], force[0], atol=1.0e-11)
    np.testing.assert_allclose(problem.residual(u + v).numpy() - force[1], scipy_jacobian(problem, u) @ v, atol=1.0e-11)


def _pipe(kind, dt, **config):
    """A channel of length 2 without friction, from rest, total pressure 3 at the inlet."""
    solver_class, own = SOLVERS[kind]
    solver = solver_class({'mu': 0.1, 'rho': 1.5, 'symmetric_stress': False, 'dt': dt, **own, **config})
    solver.set_mesh(box_mesh((4, 2), (2.0, 1.0)))
    solver.impose(_walls, 0.0, 1)
    solver.impose(_left, 0.0, 1)
    solver.impose_pressure(_left, 3.0)
    for _ in range(int(round(1.0 / dt))):
        assert solver.step()
    return(solver)


@pytest.mark.parametrize('kind', list(SOLVERS))
def test_start_of_a_channel_without_friction(kind):
    """The velocity is uniform and rho L dU/dt + rho U^2 / 2 = P, so
    U = c tanh(c t / (2 L)) with c = sqrt(2 P / rho) = 2: an exact transient. The pressure
    at the inlet is P - rho U^2 / 2, linear along the channel."""
    exact = 2.0 * np.tanh(2.0 * 1.0 / 4.0)
    error, uneven = [], []
    for dt in (0.1, 0.05, 0.025):
        solver = _pipe(kind, dt)
        u      = solver.velocity()
        uneven.append(max(np.ptp(u[:, 0]), np.abs(u[:, 1]).max()))
        error.append(abs(u[:, 0].mean() - exact))
    print(kind, 'errors', error, 'variation over the channel', uneven)
    if kind == 'monolithic':
        assert max(uneven) < 1.0e-8
    else:
        # the error of splitting, second order too
        assert uneven[-1] < 5.0e-5 and np.log2(uneven[0] / uneven[1]) > 1.8 and np.log2(uneven[1] / uneven[2]) > 1.8
    assert error[-1] < 1.0e-3 and np.log2(error[1] / error[2]) > 1.7
    inlet = 3.0 - 0.75 * exact**2
    np.testing.assert_allclose(solver.pressure(), inlet * (1.0 - 0.5 * solver.Domain().Pts()[:, 0]), atol=0.01)


@pytest.mark.parametrize('kind', list(SOLVERS))
def test_channel_between_two_static_pressures(kind):
    """Poiseuille flow driven by the pressure alone: exact in the space. The outlet has a
    pressure too, so only their difference matters for the velocity."""
    solver_class, own = SOLVERS[kind]
    solver = solver_class({'mu': 0.5, 'symmetric_stress': False, 'dt': 0.1, **own})
    solver.set_mesh(box_mesh((8, 4), (2.0, 1.0)))
    solver.impose(lambda x: np.logical_or(_left(x), x[:, 0] > 2.0 - 1.0e-9), 0.0, 1)
    solver.impose(_walls)
    solver.impose_pressure(_left, 3.0, total=False)
    solver.impose_pressure(lambda x: x[:, 0] > 2.0 - 1.0e-9, lambda t: 1.0, total=False)
    if kind == 'monolithic':
        assert solver.solve_steady()
    else:
        for _ in range(80):
            assert solver.step()
    x      = solver.space().coordinates()
    np.testing.assert_allclose(solver.velocity(), np.stack([x[:, 1] * (1.0 - x[:, 1]), 0.0 * x[:, 1]], axis=1), atol=1.0e-5)
    np.testing.assert_allclose(solver.pressure(), 3.0 - solver.Domain().Pts()[:, 0], atol=1.0e-4)
