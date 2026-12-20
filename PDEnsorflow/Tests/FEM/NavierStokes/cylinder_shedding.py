#!/usr/bin/env python
"""
    Vortex shedding behind a cylinder at Reynolds 100: benchmark 2D-2 of M. Schafer,
    S. Turek (1996), on the channel of cylinder.py with mean inflow velocity 1 m/s.

    Usage: python cylinder_shedding.py [segments on a side of the block] [time step]
           [end time] [correction|monolithic] [sweeps of the correction]
           (default 16 0.005 6 correction 2)

    Copyright 2022-2023 Cesare Corrado (c.corrado@imperial.ac.uk)
"""
import os
import sys
os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '3')
from time import perf_counter
import numpy as np

from gpuSolve.physics import NavierStokesSolver, PressureCorrectionSolver

from cylinder import CENTRE, HEIGHT, channel_mesh
from naca import shedding


def parabola(x: np.ndarray, t: float = 0.0) -> np.ndarray:
    """ parabola(x,t): the velocity at the inlet, mean 1 """
    return(np.stack([6.0 * x[:, 1] * (HEIGHT - x[:, 1]) / HEIGHT**2, 0.0 * x[:, 1]], axis=1))


def on_cylinder(x: np.ndarray) -> np.ndarray:
    """ on_cylinder(x) selects the boundary facets of the cylinder """
    return(np.linalg.norm(x[:, :2] - CENTRE, axis=1) < 0.0501)


def shedding_history(n: int, dt: float, end: float, method: str = 'correction', config: dict = None) -> tuple:
    """ shedding_history(n,dt,end,method,config) returns the solver and one row per step with
        time, drag and lift. The flow starts from the profile of the inlet everywhere. """
    solver_class, own = {'correction': (PressureCorrectionSolver, {}),
                         'monolithic': (NavierStokesSolver, {'preconditioner': 'direct', 'toll': 1.0e-8, 'toll_rel': 1.0e-6})}[method]
    solver = solver_class({'mu': 1.0e-3, 'symmetric_stress': False, 'dt': dt, **own, **({} if config is None else config)})
    solver.set_mesh(channel_mesh(n))
    solver.impose(lambda x: x[:, 0] < 1.0e-9, parabola)
    solver.impose(lambda x: np.minimum(x[:, 1], HEIGHT - x[:, 1]) < 1.0e-9)
    solver.impose(on_cylinder)
    solver.set_initial_condition(parabola)
    rows   = []
    for _ in range(int(round(end / dt))):
        if not solver.step():
            raise RuntimeError('cylinder_shedding: no convergence at t = {}'.format(solver.ctime()))
        # 2 F / (rho U^2 D), U = 1 and D = 0.1
        rows.append((solver.ctime(),) + tuple(-20.0 * solver.reaction(on_cylinder)))
    return(solver, np.array(rows))


if __name__ == '__main__':
    given  = sys.argv[1:] + ['16', '0.005', '6', 'correction', '2'][len(sys.argv) - 1:]
    end    = float(given[2])
    start  = perf_counter()
    solver, history = shedding_history(int(given[0]), float(given[1]), end, given[3], {'sweeps': int(given[4])})
    last   = history[history[:, 0] >= 0.7 * end]
    print('{}: {} unknowns, Strouhal {:.4f}, largest drag {:.4f}, lift from {:.4f} to {:.4f} | {:.0f} s'.format(
        ' '.join(given), solver.Assembler().size(), 0.1 * shedding(history, 0.7 * end)['strouhal'], last[:, 1].max(),
        last[:, 2].min(), last[:, 2].max(), perf_counter() - start))
