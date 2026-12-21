#!/usr/bin/env python
"""
    Inflation, and inflation with contraction, of a ventricle: problems 2 and 3 of
    S. Land et al., "Verification of cardiac mechanics software", Proc. R. Soc. A
    471:20150641 (2015).

    Ventricle between two ellipsoids, incompressible Guccione material, base held.
      2: isotropic, c = 10 kPa, bf = bt = bfs = 1; pressure 10 kPa in the cavity.
      3: c = 2 kPa, bf = 8, bt = 2, bfs = 4, fibres from 90 to -90 degrees across the
         wall; pressure 15 kPa and active stress 60 kPa, increased together.
    Prints the position of the apex.

    Usage: python ventricle.py [problem] [cells: side of the square at the apex] [rings]
           [layers]      (default 2 4 6 2)

    Copyright 2022-2023 Cesare Corrado (c.corrado@imperial.ac.uk)
"""
import os
import sys
os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '3')
from time import perf_counter
import numpy as np

from gpuSolve.entities import EllipsoidVentricle
from gpuSolve.entities.functionspace import FunctionSpace
from gpuSolve.physics import ElasticitySolver
from gpuSolve.physics.mechanics import ActiveStress, Guccione, PrescribedTension

# z of the epicardial and of the endocardial apex in the finest solution (axisymmetric) of
# S. Pezzuto, one of the participants: https://bitbucket.org/peppu/mechbench
REFERENCE = {2: (-28.279, -26.612), 3: (-15.452, -12.347)}


def ventricle(problem: int, cells: tuple, config: dict = None) -> tuple:
    """ ventricle(problem,cells,config) returns the solver, after the solve, and z of the
        epicardial and of the endocardial apex """
    shape  = EllipsoidVentricle()
    mesh   = shape.mesh(cells)
    # problem 2: a first load step of 1 fails, and costs more than the others together;
    # problem 3 has its own steps, below
    solver = ElasticitySolver({'kappa': None, 'load_step': {2: 0.1, 3: 1.0}[problem], **({} if config is None else config)})
    solver.set_mesh(mesh)
    solver.impose(shape.base)
    if problem == 2:
        solver.set_material(Guccione({'c': 10.0, 'bf': 1.0, 'bt': 1.0, 'bfs': 1.0, 'fibres': mesh.Fibres()}))
        solver.add_pressure(shape.endocardium, 10.0)
        if not solver.solve():
            raise RuntimeError('ventricle: no convergence')
    else:
        # they turn by 180 degrees across the wall: one direction per element is not enough
        fibres = shape.directions(FunctionSpace(mesh, {'order': 2}).quadrature_points(solver.quad_degree()))[0]
        solver.set_material(Guccione({'c': 2.0, 'bf': 8.0, 'bt': 2.0, 'bfs': 4.0, 'fibres': fibres}))
        solver.add_pressure(shape.endocardium, 15.0)
        tension = PrescribedTension(0.0, fibres.shape[0])
        solver.set_active_stress(ActiveStress(tension, {'fibres': fibres, 'scaling': 'constant'}))
        load, step = 0.0, 0.1
        while load < 1.0:
            target = min(1.0, load + step)
            tension.set_tension(60.0 * target)
            if solver.advance(1.0, load=target):
                load  = target
                step *= 1.5
            else:
                step *= 0.5
                if step < 1.0e-3:
                    raise RuntimeError('ventricle: no convergence at load {}'.format(load))
    x      = solver.deformed_points()
    first  = np.asarray(mesh.Pts())
    apex   = [np.argmin(np.linalg.norm(first - np.array([0.0, 0.0, z]), axis=1)) for z in (-20.0, -17.0)]
    return(solver, x[apex, 2])


if __name__ == '__main__':
    given  = [int(value) for value in sys.argv[1:]] + [2, 4, 6, 2][len(sys.argv) - 1:]
    start  = perf_counter()
    solver, apex = ventricle(given[0], tuple(given[1:]))
    print('problem {} cells {}: {} unknowns, epicardial apex {:.4f} ({}), endocardial {:.4f} ({}), {:.1f} s, load steps {}'.format(
        given[0], given[1:], solver.Assembler().size(), apex[0], REFERENCE[given[0]][0], apex[1], REFERENCE[given[0]][1],
        perf_counter() - start, solver.load_history()))
