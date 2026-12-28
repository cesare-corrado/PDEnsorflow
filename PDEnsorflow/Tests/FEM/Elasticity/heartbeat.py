#!/usr/bin/env python
"""
    One beat of a ventricle in its pericardium: the monoventricular problem of R. Arostica
    et al., "A software benchmark for cardiac elastodynamics", CMAME 435, 117485 (2025).

    Ventricle between two ellipsoids, density 1000 kg/m^3, Holzapfel-Ogden material with
    kappa = 1 MPa, viscosity 100 Pa s. Springs and dashpots hold the outer surface along
    its normal and the base in every direction. The pressure in the cavity and the active
    stress follow two differential equations. Cases: 0A active stress alone, 0B pressure
    alone, 1 both.

    Units: mm, ms, kPa; the density is then in kPa ms^2/mm^2 = g/cm^3. The long axis is x in the paper and in what is printed.

    Usage: python heartbeat.py [case] [time step (ms)] [end (ms)] [cells: side of the square
           at the apex] [rings] [layers] [file for the curves]    (default 1 2 1000 4 8 2)

    Copyright 2022-2023 Cesare Corrado (c.corrado@imperial.ac.uk)
"""
import os
import sys
os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '3')
from time import perf_counter
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from scipy.integrate import solve_ivp

from gpuSolve.entities import EllipsoidVentricle, Triangulation
from gpuSolve.entities.functionspace import FunctionSpace
from gpuSolve.matrices import NonlinearAssembler, ScalarForm
from gpuSolve.matrices.referenceElement import shape_functions
from gpuSolve.physics import ElasticitySolver
from gpuSolve.physics.mechanics import ActiveStress, HolzapfelOgden, PrescribedTension

# the two points followed, (y, z, x) of the paper
POINTS = np.array([[30.0, 0.0, 25.0], [30.0, 0.0, 0.0]])


def _window(t: float, start: float, end: float, width: float = 0.005) -> float:
    """ 1 between start and end, with smooth sides """
    return(0.25 * (1.0 + np.tanh((t - start) / width)) * (1.0 - np.tanh((t - end) / width)))


def loads(end: float) -> tuple:
    """ loads(end) returns the active stress and the pressure (kPa), two functions of the
        time (ms) up to end """
    def active(t, y):
        a = -30.0 + 35.0 * _window(t, 0.16, 0.484)
        return(-abs(a) * y + 150.0 * max(a, 0.0))

    def pressure(t, y):
        g = 0.5 * (1.0 - np.tanh((t - 0.484) / 0.005))
        b = -30.0 + 35.0 * _window(t, 0.17, 0.484) + 5.0 * g + 1.0
        return(-abs(b) * y + 16.0 * max(b, 0.0) + 7.0 * g)
    curves = [solve_ivp(rate, (0.0, 1.0e-3 * end), [0.0], dense_output=True, max_step=1.0e-3, rtol=1.0e-8, atol=1.0e-10).sol
              for rate in (active, pressure)]
    return(tuple(lambda t, curve=curve: float(curve(1.0e-3 * t)[0]) for curve in curves))


def locate(space: FunctionSpace, x: np.ndarray) -> tuple:
    """ locate(space,x) returns the nodes and the weights that interpolate a field at the
        points x, in the element that holds each of them or in the nearest one """
    tetra  = space.coordinates()[space.vertices()]
    bary   = np.linalg.solve(np.swapaxes(tetra[:, 1:] - tetra[:, :1], 1, 2)[:, None], (x - tetra[:, :1])[..., None])[..., 0]
    inside = np.minimum(bary.min(axis=2), 1.0 - bary.sum(axis=2))
    elem   = np.argmax(inside, axis=0)
    points = bary[elem, np.arange(x.shape[0])]
    return(space.element_nodes()[elem], shape_functions(space.elemtype(), space.order(), points)[0], inside.max(axis=0))


def wall_depth(space: FunctionSpace, shape: EllipsoidVentricle, quad_degree: int) -> np.ndarray:
    """ wall_depth(space,shape,quad_degree) returns the solution of the Laplace problem, 0 at
        the endocardium and 1 at the epicardium, at the quadrature points. The angle of the
        fibres of the paper is linear in it: with the depth of EllipsoidVentricle, linear in
        the radii, it would differ by 5 degrees in the middle of the wall, 16 at the apex. """
    problem = NonlinearAssembler([space], ScalarForm(diffusion=1.0), {'quad_degree': quad_degree})
    U       = np.zeros((space.size(), 1))
    A       = sp.csr_matrix((problem.jacobian_values(U).numpy(), problem.pattern()), shape=(space.size(),) * 2)
    U[space.boundary_nodes(shape.epicardium)] = 1.0
    free    = np.ones(space.size(), dtype=bool)
    free[space.boundary_nodes(shape.endocardium)] = False
    free[space.boundary_nodes(shape.epicardium)]  = False
    U[free, 0] = spla.spsolve(A[free][:, free].tocsc(), -(A[free] @ U[:, 0]))
    return(problem.evaluate(lambda fields, data: fields[0][0][..., 0], U))


def heartbeat(case: str, dt: float, end: float, cells, config: dict = None, verbose: bool = False) -> tuple:
    """ heartbeat(case,dt,end,cells,config,verbose) returns the times (ms), the displacement
        (mm) of the two points in the axes of the paper, shape (ntimes,2,3), and the solver.
        cells is a mesh or the arguments of EllipsoidVentricle.mesh """
    # The angles of the paper, -60 and 60 degrees, are measured towards the apex: the program
    # that made the fibres of all the groups has mu = atan2(a,b) > 0, and not the negative
    # range of equations 10 and 11. EllipsoidVentricle measures them towards the base.
    shape  = EllipsoidVentricle({'endo': (25.0, 90.0), 'epi': (35.0, 97.0), 'base': (90.0 * 5.0 / 17.0, 97.0 * 5.0 / 20.0),
                                 'angles': (60.0, -60.0)})
    solver = ElasticitySolver({'kappa': 1000.0, 'volume_law': 'logarithmic', 'rho': 1.0, 'viscosity': 100.0,
                               **({} if config is None else config)})
    mesh   = cells if isinstance(cells, Triangulation) else shape.mesh(cells)
    solver.set_mesh(mesh)
    space  = FunctionSpace(mesh, {'order': 2})
    degree = solver.quad_degree()
    fibres, _, sheets = shape.directions(space.quadrature_points(degree), wall_depth(space, shape, degree))
    # the smooth switch of the fibres with k = 100, as in the tables of the benchmark
    solver.set_material(HolzapfelOgden({'fibres': fibres, 'sheets': sheets, 'switch': 100.0}))
    tension  = PrescribedTension(0.0, fibres.shape[0])
    solver.set_active_stress(ActiveStress(tension, {'fibres': fibres, 'scaling': 'constant'}))
    pressure = solver.add_pressure(shape.endocardium, 0.0)
    solver.add_support(shape.epicardium, {'normal_stiffness': 100.0, 'normal_damping': 5.0})
    solver.add_support(shape.base, {'stiffness': 0.1, 'damping': 5.0})
    solver.finalize_for_run()
    nodes, weights, _ = locate(solver.space(), POINTS)
    times  = dt * np.arange(int(round(end / dt)) + 1)
    stress, inner = loads(times[-1])

    def advance(start: float, step: float):
        """ one step in time, in two halves if it does not converge: after the loss of
            stability of the case 0B some steps must be short """
        tension.set_tension(0.0 if case == '0B' else stress(start + step))
        pressure.set_pressure(0.0 if case == '0A' else inner(start + step))
        if solver.advance(step, load=1.0):
            return
        if step < 0.1 * dt:
            raise RuntimeError('heartbeat: no convergence at t = {}'.format(start + step))
        advance(start, 0.5 * step)
        advance(start + 0.5 * step, 0.5 * step)
    out    = np.zeros((times.shape[0], 2, 3))
    for i in range(1, times.shape[0]):
        advance(times[i - 1], dt)
        out[i] = np.einsum('pa,pai->pi', weights, solver.displacement()[nodes])[:, [2, 0, 1]]
        if verbose and i % max(1, times.shape[0] // 20) == 0:
            print('t {:6.1f} ms: p0 {} p1 {} (Newton, GMRES) {}'.format(
                times[i], np.round(out[i, 0], 3), np.round(out[i, 1], 3), solver.load_history()[-1][1:]), flush=True)
    return(times, out, solver)


if __name__ == '__main__':
    given  = sys.argv[1:7] + ['1', '2', '1000', '4', '8', '2'][len(sys.argv[1:7]):]
    start  = perf_counter()
    times, path, solver = heartbeat(given[0], float(given[1]), float(given[2]), tuple(int(n) for n in given[3:6]), verbose=True)
    print('{} unknowns, {} steps, {:.0f} s'.format(solver.Assembler().size(), times.shape[0] - 1, perf_counter() - start))
    if len(sys.argv) > 7:
        np.savez(sys.argv[7], times=times, displacement=path)
