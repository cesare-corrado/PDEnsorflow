#!/usr/bin/env python
"""
    Tier-2 nightly GPU regression for the nonlinear problems: the flow around a
    cylinder against published values, and the bending of a beam of myocardium.

    The unit tests check orders of convergence on small meshes; these two run the
    whole chain (assembly, Newton, GMRES, block preconditioner) at a useful size.

      * Cylinder (Tests/FEM/NavierStokes/cylinder.py): drag, lift and pressure
        difference of the benchmark 2D-1 of Schafer and Turek.
      * Beam (Tests/FEM/Elasticity/beam.py): problem 1 of Land et al. (2015). That
        paper gives its results in figures only, so the number checked is this
        library's own converged value. The equations were checked apart, once:
        scikit-fem, on the same mesh and quadrature, finds the solution in
        equilibrium to round-off.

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
    assert 4.14 < fine[2] < 4.22
    assert solver.load_history()[-1][0] == 1.0 and len(solver.load_history()) == 1
    assert np.all(np.isfinite(solver.U().numpy()))
