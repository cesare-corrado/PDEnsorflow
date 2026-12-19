#!/usr/bin/env python
"""
    Tier-2 nightly regression of the flow in an unbounded domain: NACA profiles
    (Tests/FEM/NavierStokes/naca.py).

      * Reynolds 1000, 0012 without incidence: drag 0.119, from XFOIL and from a
        hybrid lattice Boltzmann method (G. Di Ilio et al., arXiv 2006.10487).
      * Reynolds 1000, 4412: lift and drag at 0 and 5 degrees, from table 4 of a
        thesis of the Middle East Technical University (finite volumes; open.metu.
        edu.tr, handle 11511/96363).
      * Without viscosity: the lift approaches that of the potential flow when the
        mesh is refined.

    The factorisations run on the host, so these tests need no GPU.
    Marked nightly.

    Copyright 2022-2023 Cesare Corrado (c.corrado@imperial.ac.uk)
"""
import os
os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '2')

import sys
import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'FEM', 'NavierStokes'))

from naca import coefficients, profile, profile_solver
from panel_method import panel_method

pytestmark = [pytest.mark.nightly]


def _steady(digits, reynolds, alpha, n, radius=50.0):
    solver = profile_solver(digits, reynolds, alpha, n, radius)
    assert solver.solve_steady()
    return(coefficients(solver, alpha))


def _potential(digits, alpha, n=400):
    return(panel_method(profile(digits, 2.0 * np.pi * np.arange(n) / n), alpha))


@pytest.mark.parametrize('digits,alpha,drag,lift', [('0012', 0.0, 0.119, 0.0), ('4412', 0.0, 0.1232, 0.0427), ('4412', 5.0, 0.1340, 0.2922)])
def test_coefficients_against_published_ones(digits, alpha, drag, lift):
    found = _steady(digits, 1000.0, alpha, 64)
    print(digits, alpha, found)
    assert abs(found[0] / drag - 1.0) < 0.015
    assert abs(found[1] - lift) < 0.01


def test_panel_method_on_an_ellipse():
    """Without lift the largest speed is 1 + the ratio of the axes."""
    angle = 2.0 * np.pi * np.arange(400) / 400
    flow  = panel_method(np.stack([0.5 + 0.5 * np.cos(angle), 0.1 * np.sin(angle)], axis=1), 0.0)
    assert abs(flow['lift']) < 1.0e-10
    np.testing.assert_allclose(flow['pressure'].min(), 1.0 - 1.2**2, atol=2.0e-3)


def test_inviscid_lift_approaches_the_potential_flow():
    """The circulation is not imposed: it comes from the sharp trailing edge."""
    exact = _potential('0012', 5.0)['lift']
    error = [1.0 - _steady('0012', np.inf, 5.0, n)[1] / exact for n in (64, 128)]
    print('lift of the potential flow', exact, 'relative errors', error)
    assert 0.0 < error[1] < 0.035
    assert error[1] < 0.6 * error[0]
