#!/usr/bin/env python
"""
    Flow through a nozzle driven by the total pressure at its inlet.

    The height of the channel goes smoothly from 1 to 1/2 over the first two thirds of
    its length 3. The fluid starts from rest; the total pressure is 1/2 at the inlet, the
    stress is zero at the outlet and the density is 1. Without viscosity the theorem of
    Bernoulli gives the steady flow: speed 1 at the outlet and 1/2 at the inlet, whatever
    the shape of the walls between the two.

    Usage: python nozzle.py [cells across] [viscosity, 0 for slip walls] [end time]
           [time step] [correction|monolithic]      (default 8 0 20 0.05 correction)

    Copyright 2022-2023 Cesare Corrado (c.corrado@imperial.ac.uk)
"""
import os
import sys
os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '3')
import numpy as np

from gpuSolve.entities.boxmesh import box_mesh
from gpuSolve.physics import NavierStokesSolver, PressureCorrectionSolver

LENGTH = 3.0


def height(x: np.ndarray) -> np.ndarray:
    """ height(x) returns the height of the channel """
    s = np.clip(1.5 * x / LENGTH, 0.0, 1.0)
    return(1.0 - 0.25 * (1.0 - np.cos(np.pi * s)))


def nozzle_solver(n: int, mu: float, dt: float, method: str = 'correction', config: dict = None) -> NavierStokesSolver:
    """ nozzle_solver(n,mu,dt,method,config) returns the problem, at rest """
    solver_class, own = {'correction': (PressureCorrectionSolver, {}), 'monolithic': (NavierStokesSolver, {'preconditioner': 'direct'})}[method]
    solver = solver_class({'mu': mu, 'dt': dt, 'symmetric_stress': False, 'graddiv': 0.1 if mu == 0.0 else 0.0,
                           **own, **({} if config is None else config)})
    solver.set_mesh(box_mesh((3 * n, n), (LENGTH, 1.0), lambda x: np.stack([x[:, 0], (x[:, 1] - 0.5) * height(x[:, 0])], axis=1)))

    def inlet(x):
        return(x[:, 0] < 1.0e-9)

    def walls(x):
        return(np.logical_and(x[:, 0] > 1.0e-9, x[:, 0] < LENGTH - 1.0e-9))
    solver.impose(inlet, 0.0, 1)
    solver.impose_pressure(inlet, 0.5)
    if mu == 0.0:
        solver.add_slip_wall(walls, 10.0)
    else:
        solver.impose(walls)
    return(solver)


def mean_speed(solver: NavierStokesSolver, x: float) -> float:
    """ mean_speed(solver,x) returns the mean of the axial velocity over the section at x,
        with the rule of Simpson on the sides of the elements """
    nodes = np.flatnonzero(np.abs(solver.space().coordinates()[:, 0] - x) < 1.0e-9)
    nodes = nodes[np.argsort(solver.space().coordinates()[nodes, 1])]
    u     = solver.velocity()[nodes, 0]
    return(np.sum(u[:-2:2] + 4.0 * u[1:-1:2] + u[2::2]) / (3.0 * (nodes.shape[0] - 1)))


if __name__ == '__main__':
    given  = sys.argv[1:] + ['8', '0', '20', '0.05', 'correction'][len(sys.argv) - 1:]
    n, mu, end, dt = int(given[0]), float(given[1]), float(given[2]), float(given[3])
    solver = nozzle_solver(n, mu, dt, given[4])
    for number in range(1, int(round(end / dt)) + 1):
        if not solver.step():
            raise RuntimeError('nozzle: no convergence at t = {}'.format(solver.ctime()))
        if number % max(1, int(round(end / dt)) // 5) == 0:
            print('t {:.2f} mean speed: inlet {:.5f} outlet {:.5f}'.format(solver.ctime(), mean_speed(solver, 0.0), mean_speed(solver, LENGTH)), flush=True)
    print('{}: outlet {:.5f}, inlet {:.5f} (without viscosity 1 and 0.5), mean pressure at the inlet {:.5f} (0.375)'.format(
        ' '.join(given), mean_speed(solver, LENGTH), mean_speed(solver, 0.0),
        np.mean(solver.pressure()[np.abs(solver.Domain().Pts()[:, 0]) < 1.0e-9])))
