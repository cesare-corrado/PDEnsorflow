#!/usr/bin/env python
"""
    Tier-2 nightly GPU regression for the nonlinear problems: the flow around a
    cylinder, the three problems of Land et al. (2015) and a heartbeat against published
    values.

    The unit tests check orders of convergence on small meshes; these ones run the
    whole chain (assembly, Newton, GMRES, block preconditioner) at a useful size.

      * Cylinder (Tests/FEM/NavierStokes/cylinder.py): drag, lift and pressure
        difference of the benchmark 2D-1 of Schafer and Turek.
      * Beam (Tests/FEM/Elasticity/beam.py): problem 1 of Land et al. (2015),
        bending. The numbers of a participant, S. Pezzuto, are in
        https://bitbucket.org/peppu/mechbench.
      * Ventricle (Tests/FEM/Elasticity/ventricle.py): problems 2 and 3, inflation
        alone and with contraction, against the same source.
      * Heartbeat (Tests/FEM/Elasticity/heartbeat.py): inertia, viscosity and support, the
        first quarter of the beat of Arostica et al. (2025) against the mean of the groups.

    Marked nightly + gpu.

    Copyright 2022-2023 Cesare Corrado (c.corrado@imperial.ac.uk)
"""
import os
os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '2')

import sys
import numpy as np
import pytest

FEM = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'FEM')
sys.path.insert(0, os.path.join(FEM, 'NavierStokes'))
sys.path.insert(0, os.path.join(FEM, 'Elasticity'))

from beam import beam
from cylinder import REFERENCE, cylinder
from heartbeat import heartbeat
from ventricle import REFERENCE as APEX, ventricle

# displacement (mm) of the point p0 at 150 and at 250 ms, mean of the groups
FILLED     = np.array([0.81, 0.12, 0.0])
CONTRACTED = np.array([-29.61, 2.44, 5.76])

pytestmark = [pytest.mark.nightly, pytest.mark.gpu]


def test_flow_around_a_cylinder():
    result = cylinder(32)
    error  = {name: abs(result[name] / exact - 1.0) for name, exact in REFERENCE.items()}
    print(error, result['solver'].NonlinearSolver().linear_history())
    assert error['drag'] < 1.0e-3 and error['lift'] < 1.0e-2 and error['dp'] < 1.0e-3
    # the preconditioner does not depend on the mesh
    assert max(result['solver'].NonlinearSolver().linear_history()) < 100


def test_bending_of_a_beam():
    (_, coarse), (solver, fine) = beam(2), beam(4)
    print(coarse, fine, solver.load_history())
    # in the plane of symmetry, and no shorter than the beam
    assert abs(fine[1] - 0.5) < 5.0e-3
    assert abs(fine[2] - coarse[2]) < 0.04
    # 4.1695 on the finest mesh of the reference
    assert abs(fine[2] - 4.1695) < 0.012
    assert solver.load_history()[-1][0] == 1.0 and len(solver.load_history()) == 1
    assert np.all(np.isfinite(solver.U().numpy()))


def test_ventricle():
    """The error on the apex of a mesh of 13,160 unknowns, and for the contraction
    also its decrease on a finer one."""
    _, inflated = ventricle(2, (4, 6, 4))
    _, coarse   = ventricle(3, (4, 6, 4))
    solver, contracted = ventricle(3, (6, 10, 4))
    print(inflated, coarse, contracted, solver.load_history())
    assert np.max(np.abs(inflated - APEX[2])) < 0.15
    assert np.max(np.abs(contracted - APEX[3])) < 0.25
    assert abs(contracted[0] - APEX[3][0]) < 0.6 * abs(coarse[0] - APEX[3][0])


def test_beginning_of_a_heartbeat():
    """The filling is within 0.1 mm of the mean of the groups. The contraction on this mesh
    of 29,089 unknowns is 4.9 mm from it, and 3.0 mm on one of 66,064: the test is that it
    does not get worse, and that the twist has the right sign."""
    times, path, solver = heartbeat('1', 10.0, 250.0, (6, 12, 3))
    print(path[15], path[25])
    assert times[25] == 250.0 and abs(solver.time() - 250.0) < 1.0e-9
    assert np.linalg.norm(path[15, 0] - FILLED) < 0.1
    assert np.linalg.norm(path[25, 0] - CONTRACTED) < 5.2
    assert path[25, 0, 2] > 3.8
