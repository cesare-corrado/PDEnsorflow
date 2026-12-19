#!/usr/bin/env python
"""
    Time of every part of a nonlinear solve against the number of unknowns, for an
    incompressible neo-Hooke block (P2-P1 tetrahedra) and for one time step of the
    flow in a 3D lid-driven cavity. Run it on an idle machine, and again with
    CUDA_VISIBLE_DEVICES="" to compare with the CPU.

    Usage: python nonlinear_scaling.py [cells per side ...] (default 8 16 24)

    Copyright 2022-2023 Cesare Corrado (c.corrado@imperial.ac.uk)
"""
import gc
import os
import sys
os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '3')
from time import perf_counter
import numpy as np
import tensorflow as tf

from gpuSolve.entities.boxmesh import box_mesh
from gpuSolve.physics import ElasticitySolver, NavierStokesSolver
from gpuSolve.physics.mechanics import NeoHooke


def best(function, repeat: int = 3) -> float:
    """ best(function,repeat) returns the shortest time of some calls, the first one (tracing) left out """
    float(tf.reduce_sum(function()))
    times = []
    for _ in range(repeat):
        start = perf_counter()
        float(tf.reduce_sum(function()))
        times.append(perf_counter() - start)
    return(min(times))


def block(n: int):
    """ block(n): a cube held on top and pushed from below """
    solver = ElasticitySolver({'kappa': None})
    solver.set_mesh(box_mesh((n, n, n)))
    solver.set_material(NeoHooke({'mu': 1.0}))
    solver.impose(lambda x: x[:, 2] > 1.0 - 1.0e-9)
    solver.add_pressure(lambda x: x[:, 2] < 1.0e-9, 0.3)
    return(solver, solver.solve)


def cavity(n: int):
    """ cavity(n): one time step of the flow under a moving lid, Reynolds 100 """
    solver = NavierStokesSolver({'mu': 0.01, 'dt': 0.05})
    solver.set_mesh(box_mesh((n, n, n)))
    solver.impose(None)
    solver.impose(lambda x: x[:, 2] > 1.0 - 1.0e-9, (1.0, 0.0, 0.0))
    return(solver, solver.step)


if __name__ == '__main__':
    device = 'GPU' if tf.config.list_physical_devices('GPU') else 'CPU'
    for n in [int(a) for a in sys.argv[1:]] or (8, 16, 24):
        for problem in (block, cavity):
            # the solver of the previous case must leave the device first, or it
            # counts in the peak of this one
            solver = run = A = N = None
            gc.collect()
            if device == 'GPU':
                tf.config.experimental.reset_memory_stats('GPU:0')
            solver, run = problem(n)
            start       = perf_counter()
            solver.finalize_for_run()
            solver.Assembler().jacobian_values(solver.U())
            setup       = perf_counter() - start
            start       = perf_counter()
            done        = run()
            total       = perf_counter() - start
            A, N        = solver.Assembler(), solver.NonlinearSolver()
            residual    = best(lambda: A.residual(solver.U()))
            jacobian    = best(lambda: A.jacobian_values(solver.U()))
            memory      = tf.config.experimental.get_memory_info('GPU:0')['peak'] / 2**30 if device == 'GPU' else np.nan
            print('{} {:6s} {:8d} unknowns {:10d} entries | set-up {:6.2f} s | residual {:7.1f} ms | Jacobian {:7.1f} ms | '
                  'solve {:7.2f} s ok={} Newton {} GMRES {} | peak memory {:.1f} GB'.format(
                      device, problem.__name__, A.size(), A.pattern()[0].shape[0], setup, 1.0e3 * residual, 1.0e3 * jacobian,
                      total, done, N.niters(), N.linear_history(), memory), flush=True)
