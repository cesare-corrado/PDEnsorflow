#!/usr/bin/env python
"""
    Steady flow around a cylinder at Reynolds 20: benchmark 2D-1 of M. Schafer,
    S. Turek, "Benchmark computations of laminar flow around a cylinder", Notes on
    Numerical Fluid Mechanics 52 (1996).

    Channel 2.2 x 0.41 m, cylinder of diameter 0.1 m centred in (0.2, 0.2),
    viscosity 0.001, parabolic inflow with mean velocity 0.2 m/s. Reference (spectral
    elements, featflow web site): drag 5.57953523384, lift 0.010618948146,
    pressure difference between the front and the rear 0.11752016697.

    Usage: python cylinder.py [segments on a side of the block (default 16)]

    Copyright 2022-2023 Cesare Corrado (c.corrado@imperial.ac.uk)
"""
import os
import sys
os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '3')
from time import perf_counter
import numpy as np

from gpuSolve.entities.triangulation import Triangulation
from gpuSolve.physics import NavierStokesSolver

REFERENCE = {'drag': 5.57953523384, 'lift': 0.010618948146, 'dp': 0.11752016697}
CENTRE    = np.array([0.2, 0.2])
HEIGHT    = 0.41


def channel_mesh(n: int) -> Triangulation:
    """ channel_mesh(n): rings between the cylinder and the square [0,0.41]^2, n
        segments on each side of it, then a regular grid up to the outlet """
    s      = np.linspace(0.0, HEIGHT, n + 1)
    zero   = np.zeros(n)
    square = np.concatenate([np.stack([s[:-1], zero], 1), np.stack([zero + HEIGHT, s[:-1]], 1),
                             np.stack([s[:0:-1], zero + HEIGHT], 1), np.stack([zero, s[:0:-1]], 1)])
    ray    = square - CENTRE
    circle = CENTRE + 0.05 * ray / np.linalg.norm(ray, axis=1, keepdims=True)
    # rings: thin near the cylinder
    nr     = n
    t      = np.linspace(0.0, 1.0, nr + 1)
    t      = np.expm1(2.0 * t) / np.expm1(2.0)
    pts    = [circle + a * (square - circle) for a in t]
    npt    = 4 * n
    ring   = np.arange((nr + 1) * npt).reshape(nr + 1, npt)
    quads  = [np.stack([ring[:-1], ring[1:], np.roll(ring[1:], -1, 1), np.roll(ring[:-1], -1, 1)], axis=-1).reshape(-1, 4)]
    # regular grid: its first column is the right side of the square
    nx     = 3 * n
    x      = np.linspace(HEIGHT, 2.2, nx + 1)[1:]
    grid   = np.zeros((nx + 1, n + 1), dtype=int)
    grid[0]  = ring[-1, n:2 * n + 1]
    grid[1:] = (nr + 1) * npt + np.arange(nx * (n + 1)).reshape(nx, n + 1)
    pts.append(np.stack(np.meshgrid(x, s, indexing='ij'), axis=-1).reshape(-1, 2))
    quads.append(np.stack([grid[:-1, :-1], grid[1:, :-1], grid[1:, 1:], grid[:-1, 1:]], axis=-1).reshape(-1, 4))
    pts    = np.concatenate(pts)
    quads  = np.concatenate(quads)
    tria   = np.concatenate([quads[:, [0, 1, 2]], quads[:, [0, 2, 3]]])
    mesh   = Triangulation()
    mesh._Pts    = np.hstack([pts, np.zeros((pts.shape[0], 1))])
    mesh._Elems  = {'Trias': np.hstack([tria, np.ones((tria.shape[0], 1), dtype=int)])}
    mesh._Fibres = np.tile(np.array([[1.0, 0.0, 0.0]]), (tria.shape[0], 1))
    return(mesh)


def cylinder(n: int, config: dict = None) -> dict:
    """ cylinder(n,config) returns the solver, the drag and lift coefficients and the pressure difference """
    solver = NavierStokesSolver({'mu': 1.0e-3, 'symmetric_stress': False, 'preconditioner': 'lu',
                                 **({} if config is None else config)})
    solver.set_mesh(channel_mesh(n))
    on_cylinder = lambda x: np.linalg.norm(x[:, :2] - CENTRE, axis=1) < 0.0501
    solver.impose(lambda x: x[:, 0] < 1.0e-9,
                  lambda x, t: np.stack([1.2 * x[:, 1] * (HEIGHT - x[:, 1]) / HEIGHT**2, 0.0 * x[:, 1]], axis=1))
    solver.impose(lambda x: np.minimum(x[:, 1], HEIGHT - x[:, 1]) < 1.0e-9)
    solver.impose(on_cylinder)
    if not solver.solve_steady():
        raise RuntimeError('cylinder: no convergence')
    # 2 F / (rho U^2 D), U = 0.2 and D = 0.1
    force  = -500.0 * solver.reaction(on_cylinder)
    pts    = solver.Domain().Pts()[:, :2]
    front, rear = [solver.pressure()[np.argmin(np.linalg.norm(pts - np.array(p), axis=1))] for p in ((0.15, 0.2), (0.25, 0.2))]
    return({'solver': solver, 'drag': force[0], 'lift': force[1], 'dp': front - rear})


if __name__ == '__main__':
    start  = perf_counter()
    result = cylinder(int(sys.argv[1]) if len(sys.argv) > 1 else 16)
    solver = result['solver']
    print('{} unknowns, {:.1f} s, GMRES iterations {}'.format(solver.Assembler().size(), perf_counter() - start,
                                                             solver.NonlinearSolver().linear_history()))
    for name, exact in REFERENCE.items():
        print('  {:5s} {:.6f} reference {:.6f} difference {:+.2f}%'.format(name, result[name], exact, 100.0 * (result[name] / exact - 1.0)))
