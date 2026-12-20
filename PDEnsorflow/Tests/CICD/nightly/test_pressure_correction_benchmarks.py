#!/usr/bin/env python
"""
    Tier-2 test for PressureCorrectionSolver: vortex shedding behind a cylinder and the
    flow around a sphere in an unbounded fluid, and a nozzle driven by the total pressure
    (examples in Tests/FEM/NavierStokes).

    Copyright 2022-2023 Cesare Corrado (c.corrado@imperial.ac.uk)
"""
import os
import sys
os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '2')

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'FEM', 'NavierStokes'))
from cylinder_shedding import shedding_history
from naca import shedding
from nozzle import LENGTH, mean_speed, nozzle_solver
from sphere import force_coefficients, sphere_solver

pytestmark = pytest.mark.nightly


def test_shedding_is_the_one_of_the_monolithic_solver():
    """Coarse mesh, 33 steps per period, so the fluid crosses several of the smallest cells
    in a step. With the velocity itself, extrapolated, as the convecting one the flow went to
    a wrong state without a failure: drag 3.9 with half of this step. Two sweeps keep the
    largest drag within 1% of the monolithic one."""
    end    = 4.0
    result = {}
    for method in ('monolithic', 'correction'):
        _, history = shedding_history(8, 0.01, end, method)
        last       = history[history[:, 0] >= 0.6 * end]
        result[method] = (last[:, 1].max(), 0.1 * shedding(history, 0.6 * end)['strouhal'])
    print(result)
    np.testing.assert_allclose(result['correction'], result['monolithic'], rtol=0.01)


def test_flow_around_a_sphere():
    """Reynolds 100: published drag 1.087 to 1.092, here on a coarse mesh. The flow is
    steady and symmetric, so there is no side force."""
    solver = sphere_solver(100.0, 6, 10, 15.0, {'dt': 0.2})
    for _ in range(60):
        assert solver.step()
    force  = force_coefficients(solver)
    print('force', force, 'iterations', solver.iterations())
    assert abs(force[0] - 1.09) < 0.06
    assert np.abs(force[1:]).max() < 0.01


def test_nozzle_follows_bernoulli():
    """No viscosity, total pressure 1/2 at the inlet: speed 1 at the outlet. An inlet that
    counts rho |u|^2 / 2 at the mesh points only follows the flow up to t = 10, and then
    the speed grows to 1.29 at t = 20, without a failure."""
    solver = nozzle_solver(8, 0.0, 0.05)
    for _ in range(400):
        assert solver.step()
    speed  = mean_speed(solver, LENGTH)
    print('outlet', speed, 'inlet', mean_speed(solver, 0.0))
    assert abs(speed - 1.0) < 0.005 and abs(mean_speed(solver, 0.0) - 0.5 * speed) < 0.001
