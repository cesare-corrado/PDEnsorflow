#!/usr/bin/env python
"""
    Flow around a sphere in an unbounded fluid, advanced in time to the steady state.

    The sphere has diameter 1 and the stream has speed 1 along x, so mu = 1/Reynolds.
    The domain is the shell between the sphere and a larger one. The velocity of the
    stream is imposed on the outer sphere where the fluid enters or runs along it, and
    the boundary is open where the fluid leaves, as in naca.py.

    Usage: python sphere.py [Reynolds] [cells on a side of the cube] [layers]
           [radius of the domain (diameters)] [end time] [time step] [correction|monolithic]
           (default 100 8 12 15 30 0.1 correction)

    Copyright 2022-2023 Cesare Corrado (c.corrado@imperial.ac.uk)
"""
import os
import sys
os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '3')
from time import perf_counter
import numpy as np

from gpuSolve.entities.triangulation import Triangulation
from gpuSolve.physics import NavierStokesSolver, PressureCorrectionSolver

# the boundary is open where the cosine between the stream and the outer normal is
# larger than this
OPEN = 0.2


def sphere_surface(n: int) -> tuple:
    """ sphere_surface(n) returns the points and the triangles of a unit sphere: the
        surface of a cube with n x n cells on each side, projected on it """
    # equal angles instead of equal lengths: cells of similar size
    s      = np.tan(0.25 * np.pi * np.linspace(-1.0, 1.0, n + 1))
    a, b   = [g.ravel() for g in np.meshgrid(s, s, indexing='ij')]
    grid   = np.arange((n + 1)**2).reshape(n + 1, n + 1)
    quads  = np.stack([grid[:-1, :-1], grid[1:, :-1], grid[1:, 1:], grid[:-1, 1:]], axis=-1).reshape(-1, 4)
    points = []
    cells  = []
    for axis in range(3):
        for side in (-1.0, 1.0):
            cells.append(quads + len(points) * (n + 1)**2)
            points.append(np.insert(np.stack([a, b], axis=1), axis, side, axis=1))
    points = np.concatenate(points)
    quads  = np.concatenate(cells)
    # the points on the edges of the cube belong to two or three sides
    _, first, new = np.unique(np.round(points, 9), axis=0, return_index=True, return_inverse=True)
    points = points[first]
    quads  = new.reshape(-1)[quads]
    return(points / np.linalg.norm(points, axis=1, keepdims=True), np.concatenate([quads[:, [0, 1, 2]], quads[:, [0, 2, 3]]]))


def sphere_mesh(n: int, layers: int, radius: float) -> Triangulation:
    """ sphere_mesh(n,layers,radius): layers of prisms from radius 1/2 to radius, each
        prism cut in three tetrahedra """
    points, tria = sphere_surface(n)
    npt    = points.shape[0]
    t      = np.linspace(0.0, 1.0, layers + 1)
    # ratio between the last and the first layer about exp(1): on the logarithm
    r      = 0.5 * np.exp(np.log(2.0 * radius) * np.expm1(t) / np.expm1(1.0))
    pts    = (r[:, None, None] * points).reshape(-1, 3)
    # the diagonal of a side goes from its lower to its higher point: the same for
    # the two prisms that share it
    i, j, k = np.sort(tria, axis=1).T
    tetra  = np.concatenate([np.stack([i, j, k, k + npt], 1), np.stack([i, j, j + npt, k + npt], 1), np.stack([i, i + npt, j + npt, k + npt], 1)])
    tetra  = (tetra[None] + npt * np.arange(layers)[:, None, None]).reshape(-1, 4)
    flip   = np.linalg.det(pts[tetra[:, 1:]] - pts[tetra[:, :1]]) < 0.0
    tetra[np.ix_(flip, [2, 3])] = tetra[np.ix_(flip, [3, 2])]
    mesh   = Triangulation()
    mesh._Pts    = pts
    mesh._Elems  = {'Tetras': np.hstack([tetra, np.ones((tetra.shape[0], 1), dtype=int)])}
    mesh._Fibres = np.tile(np.array([[1.0, 0.0, 0.0]]), (tetra.shape[0], 1))
    return(mesh)


def on_sphere(x: np.ndarray) -> np.ndarray:
    """ on_sphere(x) selects the boundary facets of the body """
    return(np.linalg.norm(x, axis=1) < 0.6)


def sphere_solver(reynolds: float, n: int, layers: int, radius: float, config: dict = None, method: str = 'correction') -> NavierStokesSolver:
    """ sphere_solver(reynolds,n,layers,radius,config,method) returns the problem, at rest
        on the sphere and with the stream everywhere else """
    solver = {'correction': PressureCorrectionSolver, 'monolithic': NavierStokesSolver}[method](
        {'mu': 1.0 / reynolds, 'symmetric_stress': False, **({} if config is None else config)})
    solver.set_mesh(sphere_mesh(n, layers, radius))
    solver.impose(lambda x: np.logical_and(~on_sphere(x), x[:, 0] < OPEN * np.linalg.norm(x, axis=1)), (1.0, 0.0, 0.0))
    solver.impose(on_sphere)
    solver.set_initial_condition(lambda x: np.tile([1.0, 0.0, 0.0], (x.shape[0], 1)))
    return(solver)


def force_coefficients(solver: NavierStokesSolver) -> np.ndarray:
    """ force_coefficients(solver) returns the force over rho U^2 / 2 times the section """
    return(-8.0 / np.pi * solver.reaction(on_sphere))


if __name__ == '__main__':
    given    = sys.argv[1:] + ['100', '8', '12', '15', '30', '0.1', 'correction'][len(sys.argv) - 1:]
    reynolds, radius, end, dt = [float(given[i]) for i in (0, 3, 4, 5)]
    flow     = sphere_solver(reynolds, int(given[1]), int(given[2]), radius, {'dt': dt}, given[6])
    flow.finalize_for_run()
    print('{} unknowns, {} tetrahedra'.format(flow.Assembler().size(), flow.spaces()[0].vertices().shape[0]), flush=True)
    start    = perf_counter()
    steps    = int(round(end / dt))
    for number in range(1, steps + 1):
        if not flow.step():
            raise RuntimeError('sphere: no convergence at t = {}'.format(flow.ctime()))
        if number % max(1, steps // 15) == 0:
            print('t {:.2f} drag {:.5f} side {:.1e} {:.1e} | {:.2f} s per step'.format(
                flow.ctime(), *force_coefficients(flow), (perf_counter() - start) / number), flush=True)
