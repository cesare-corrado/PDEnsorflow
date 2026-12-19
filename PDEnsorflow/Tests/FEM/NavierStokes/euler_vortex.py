#!/usr/bin/env python
"""
    Steady vortex of an inviscid fluid (Euler equations) in a box with slip walls.

    u = (sin(pi x) cos(pi y), -cos(pi x) sin(pi y)) is a steady solution without any
    viscosity, so every change is an error of the method. The flow is advanced to
    t = 2 (the fluid near the middle turns about once) with three choices of
    the numerical dissipation:
      * none,
      * the Smagorinsky model (cs = 0.1),
      * Smagorinsky and the grad-div stabilisation (graddiv = 0.1).

    Usage: python euler_vortex.py [cells per side (default 16)]

    Copyright 2022-2023 Cesare Corrado (c.corrado@imperial.ac.uk)
"""
import os
import sys
os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '3')
import numpy as np

from gpuSolve.entities.boxmesh import box_mesh
from gpuSolve.physics import NavierStokesSolver


def vortex(x: np.ndarray) -> np.ndarray:
    """ vortex(x) returns the exact velocity at the points x """
    return(np.stack([np.sin(np.pi * x[:, 0]) * np.cos(np.pi * x[:, 1]),
                     -np.cos(np.pi * x[:, 0]) * np.sin(np.pi * x[:, 1])], axis=1))


def run(cells: int, config: dict, end: float = 2.0) -> tuple:
    """ run(cells,config,end) returns the largest error and the kinetic energy at the start and at the end """
    solver = NavierStokesSolver({'mu': 0.0, 'dt': 0.02, 'preconditioner': 'lu', **config})
    solver.set_mesh(box_mesh((cells, cells)))
    for i in range(2):
        solver.impose(lambda x, i=i: np.minimum(x[:, i], 1.0 - x[:, i]) < 1.0e-9, 0.0, i)
    solver.set_initial_condition(vortex)
    start  = solver.kinetic_energy()
    while solver.ctime() < end - 1.0e-9:
        if not solver.step():
            raise RuntimeError('euler_vortex: no convergence at t = {}'.format(solver.ctime()))
    return(np.abs(solver.velocity() - vortex(solver.space().coordinates())).max(), start, solver.kinetic_energy())


if __name__ == '__main__':
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 16
    for choice in ({}, {'cs': 0.1}, {'cs': 0.1, 'graddiv': 0.1}):
        print('{}: largest error {:.4f}, kinetic energy {:.5f} -> {:.5f}'.format(choice, *run(n, choice)), flush=True)
