#!/usr/bin/env python
"""
    Bending of a beam of myocardium under a pressure that follows its surface:
    problem 1 of S. Land et al., "Verification of cardiac mechanics software",
    Proc. R. Soc. A 471:20150641 (2015).

    Beam 10 x 1 x 1 mm, fibres along x, clamped at x = 0, pressure 0.004 kPa on the
    face z = 0; Guccione material with c = 2 kPa, bf = 8, bt = 2, bfs = 4,
    incompressible. Prints the position of the point (10, 0.5, 1).

    Usage: python beam.py [cells per mm (default 2)]

    Copyright 2022-2023 Cesare Corrado (c.corrado@imperial.ac.uk)
"""
import os
import sys
os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '3')
from time import perf_counter
import numpy as np

from gpuSolve.entities.boxmesh import box_mesh
from gpuSolve.physics import ElasticitySolver
from gpuSolve.physics.mechanics import Guccione


def beam(cells: int, config: dict = None) -> tuple:
    """ beam(cells,config) returns the solver, after the solve, and the position of the tip """
    mesh   = box_mesh((10 * cells, cells, cells), (10.0, 1.0, 1.0))
    solver = ElasticitySolver({'kappa': None, **({} if config is None else config)})
    solver.set_mesh(mesh)
    solver.set_material(Guccione({'c': 2.0, 'bf': 8.0, 'bt': 2.0, 'bfs': 4.0, 'fibres': mesh.Fibres()}))
    solver.impose(lambda x: x[:, 0] < 1.0e-9)
    solver.add_pressure(lambda x: x[:, 2] < 1.0e-9, 0.004)
    if not solver.solve():
        raise RuntimeError('beam: no convergence')
    x   = solver.space().coordinates()
    tip = np.argmin(np.linalg.norm(x - np.array([10.0, 0.5, 1.0]), axis=1))
    return(solver, x[tip] + solver.displacement()[tip])


if __name__ == '__main__':
    start       = perf_counter()
    solver, tip = beam(int(sys.argv[1]) if len(sys.argv) > 1 else 2)
    print('{} unknowns: tip at {:.4f} {:.4f} {:.4f} mm in {:.1f} s; (load, Newton, GMRES iterations) {}'.format(
        solver.Assembler().size(), *tip, perf_counter() - start, solver.load_history()))
