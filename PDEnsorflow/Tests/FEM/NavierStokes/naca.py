#!/usr/bin/env python
"""
    Flow around a NACA 4-digit profile in an unbounded fluid.

    The profile has chord 1 and the stream has speed 1, so mu = 1/Reynolds. The
    domain ends on a large oval around the profile: the velocity of the stream is
    imposed where the fluid enters, and the boundary is open (zero stress) where it
    leaves. The angle of attack turns the stream, not the profile.

    The velocity is also imposed where the stream runs along the boundary, up to
    OPEN. With the open part starting exactly at the side of the domain, the fluid
    enters through one node of it and the steady problem has no solution nearby:
    Newton wanders, at random among meshes and angles.

    Usage: python naca.py [digits] [Reynolds] [angle (degrees)] [segments around the
           profile] [radius of the domain (chords)] [end time] [time step]
           [monolithic|correction]
           (default 0012 500 0 128 50 0 0.04 monolithic)
    Reynolds inf is the Euler flow: the fluid slips along the profile, and the lift is
    compared with the panel method (panel_method.py).
    With an end time the flow is advanced from the uniform stream, e.g. to follow the
    vortices that the profile sheds above 8 degrees at Reynolds 1000; "correction" uses the
    PressureCorrectionSolver.

    Copyright 2022-2023 Cesare Corrado (c.corrado@imperial.ac.uk)
"""
import os
import sys
os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '3')
from time import perf_counter
import numpy as np

from gpuSolve.entities.triangulation import Triangulation
from gpuSolve.physics import NavierStokesSolver, PressureCorrectionSolver

from panel_method import panel_method

# the boundary is open where the cosine between the stream and the direction from
# the centre of the domain is larger than this
OPEN = 0.2


def profile(digits: str, angle: np.ndarray) -> np.ndarray:
    """ profile(digits,angle) returns the points of a NACA 4-digit profile with a
        closed trailing edge. angle goes round it: 0 is the trailing edge, then the
        upper side, pi the leading edge, then the lower side """
    camber, place, thick = int(digits[0]) / 100.0, int(digits[1]) / 10.0, int(digits[2:]) / 100.0
    x      = 0.5 * (1.0 + np.cos(angle))
    half   = 5.0 * thick * (0.2969 * np.sqrt(x) - 0.1260 * x - 0.3516 * x**2 + 0.2843 * x**3 - 0.1036 * x**4)
    line   = np.zeros_like(x)
    slope  = np.zeros_like(x)
    if camber > 0.0:
        front = x < place
        scale = np.where(front, camber / place**2, camber / (1.0 - place)**2)
        line  = scale * (np.where(front, 0.0, 1.0 - 2.0 * place) + 2.0 * place * x - x**2)
        slope = 2.0 * scale * (place - x)
    side   = np.where(np.sin(angle) >= 0.0, 1.0, -1.0) * half / np.sqrt(1.0 + slope**2)
    return(np.stack([x - side * slope, line + side], axis=1))


def profile_mesh(digits: str, n: int, radius: float) -> Triangulation:
    """ profile_mesh(digits,n,radius): rings of n segments. They are the ellipses
        with the foci at the two edges (a conformal map of the flat plate), moved
        near the profile to follow its thickness and its camber. The cells become
        small at both edges by themselves. """
    angle  = 2.0 * np.pi * np.arange(n) / n
    body   = profile(digits, angle)
    offset = body - np.stack([0.5 + 0.5 * np.cos(angle), 0.0 * angle], axis=1)
    nr     = n // 2
    t      = np.arange(nr + 1) / nr
    xi     = np.log(4.0 * radius) * np.expm1(1.5 * t) / np.expm1(1.5)
    rings  = np.stack([0.5 + 0.5 * np.cosh(xi)[:, None] * np.cos(angle), 0.5 * np.sinh(xi)[:, None] * np.sin(angle)], axis=2)
    rings  = rings + np.exp(-xi)[:, None, None] * offset
    pts    = rings.reshape(-1, 2)
    grid   = np.arange((nr + 1) * n).reshape(nr + 1, n)
    quads  = np.stack([grid[:-1], grid[1:], np.roll(grid[1:], -1, 1), np.roll(grid[:-1], -1, 1)], axis=-1).reshape(-1, 4)
    tria   = np.concatenate([quads[:, [0, 1, 2]], quads[:, [0, 2, 3]]])
    edges  = pts[tria[:, 1:]] - pts[tria[:, :1]]
    if np.linalg.det(edges).min() <= 0.0:
        raise ValueError('profile_mesh: a triangle is inverted')
    mesh   = Triangulation()
    mesh._Pts    = np.hstack([pts, np.zeros((pts.shape[0], 1))])
    mesh._Elems  = {'Trias': np.hstack([tria, np.ones((tria.shape[0], 1), dtype=int)])}
    mesh._Fibres = np.tile(np.array([[1.0, 0.0, 0.0]]), (tria.shape[0], 1))
    return(mesh)


def on_profile(x: np.ndarray) -> np.ndarray:
    """ on_profile(x) selects the boundary facets of the profile """
    return(np.linalg.norm(x[:, :2] - np.array([0.5, 0.0]), axis=1) < 1.0)


def profile_solver(digits: str, reynolds: float, alpha: float, n: int, radius: float, config: dict = None,
                   method: str = 'monolithic') -> NavierStokesSolver:
    """ profile_solver(digits,reynolds,alpha,n,radius,config,method) returns the problem, not solved """
    stream = np.array([np.cos(np.radians(alpha)), np.sin(np.radians(alpha))])
    viscous = np.isfinite(reynolds)
    solver_class, precond = {'monolithic': (NavierStokesSolver, 'direct'), 'correction': (PressureCorrectionSolver, 'jacobi')}[method]
    solver = solver_class({'mu': 1.0 / reynolds, 'symmetric_stress': False, 'preconditioner': precond,
                           # without any dissipation there is no steady Euler flow
                           'graddiv': 0.0 if viscous else 0.1, 'cs': 0.0 if viscous else 0.1,
                           **({} if config is None else config)})
    solver.set_mesh(profile_mesh(digits, n, radius))

    def entering(x):
        ray = x[:, :2] - np.array([0.5, 0.0])
        return(np.logical_and(~on_profile(x), ray @ stream < OPEN * np.linalg.norm(ray, axis=1)))
    solver.impose(entering, tuple(stream))
    if viscous:
        solver.impose(on_profile)
    else:
        solver.add_slip_wall(on_profile, 1.0)
    # the stream everywhere: from a fluid at rest Newton does not converge
    solver.set_initial_condition(lambda x: np.tile(stream, (x.shape[0], 1)))
    return(solver)


def pressure_force(solver: NavierStokesSolver, n: int) -> np.ndarray:
    """ pressure_force(solver,n) returns the force of the pressure on the profile. Its
        n points are the first of the mesh, anticlockwise """
    points = solver.Domain().Pts()[:n, :2]
    sides  = np.roll(points, -1, axis=0) - points
    value  = solver.pressure()[:n]
    return((0.5 * (value + np.roll(value, -1))) @ np.stack([-sides[:, 1], sides[:, 0]], axis=1))


def coefficients(solver: NavierStokesSolver, alpha: float) -> tuple:
    """ coefficients(solver,alpha) returns the drag and the lift over rho U^2 c / 2 """
    if solver.Form().mu() > 0.0:
        force = -2.0 * solver.reaction(on_profile)
    else:
        # the mesh has n (n/2 + 1) points
        n     = int(round(np.sqrt(1.0 + 2.0 * solver.Domain().Pts().shape[0]) - 1.0))
        force = 2.0 * pressure_force(solver, n)
    c, s   = np.cos(np.radians(alpha)), np.sin(np.radians(alpha))
    return(c * force[0] + s * force[1], c * force[1] - s * force[0])


def advance(solver: NavierStokesSolver, alpha: float, end: float, report: int = 0) -> np.ndarray:
    """ advance(solver,alpha,end,report) follows the flow up to the time end; returns
        one row per step with time, drag and lift, and prints every report steps """
    rows = []
    while solver.ctime() < end - 1.0e-9:
        if not solver.step():
            raise RuntimeError('naca: no convergence at t = {}'.format(solver.ctime()))
        rows.append((solver.ctime(),) + coefficients(solver, alpha))
        if report > 0 and len(rows) % report == 0:
            print('t {:.2f} drag {:.5f} lift {:.5f}'.format(*rows[-1]), flush=True)
    return(np.array(rows))


def shedding(history: np.ndarray, start: float) -> dict:
    """ shedding(history,start): Strouhal number (chord and speed 1) from the times at
        which the lift crosses its mean upwards after start, and the mean values
        over a whole number of periods """
    t, drag, lift = history[history[:, 0] >= start].T
    mean  = 0.5 * (lift.max() + lift.min())
    up    = np.flatnonzero(np.logical_and(lift[:-1] < mean, lift[1:] >= mean))
    if up.shape[0] < 2:
        raise ValueError('shedding: fewer than two periods after {}'.format(start))
    cross = t[up] + (mean - lift[up]) / (lift[up + 1] - lift[up]) * (t[up + 1] - t[up])
    whole = slice(up[0] + 1, up[-1] + 1)
    return({'strouhal': (up.shape[0] - 1) / (cross[-1] - cross[0]), 'periods': up.shape[0] - 1,
            'drag': drag[whole].mean(), 'lift': lift[whole].mean(), 'lift_range': np.ptp(lift[whole])})


if __name__ == '__main__':
    given    = sys.argv[1:] + ['0012', '500', '0', '128', '50', '0', '0.04', 'monolithic'][len(sys.argv) - 1:]
    digits, (re, alpha), n, radius = given[0], map(float, given[1:3]), int(given[3]), float(given[4])
    start    = perf_counter()
    end, dt  = float(given[5]), float(given[6])
    flow     = profile_solver(digits, re, alpha, n, radius, {'dt': dt, 'toll': 1.0e-8, 'toll_rel': 1.0e-6}, given[7])
    if end > 0.0:
        result = shedding(advance(flow, alpha, end, 100), 0.6 * end)
        print('NACA {} Re {:g} angle {:g} n {} radius {:g} dt {:g} {}: {} | {:.0f} s'.format(
            digits, re, alpha, n, radius, dt, given[7], ', '.join('{} {:.4f}'.format(*item) for item in result.items()), perf_counter() - start))
        sys.exit(0)
    if not flow.solve_steady():
        raise RuntimeError('naca: no steady flow')
    print('NACA {} Re {:g} angle {:g} n {} radius {:g}: drag {:.5f} lift {:.5f} | {} unknowns, {:.1f} s, GMRES {}'.format(
        digits, re, alpha, n, radius, *coefficients(flow, alpha), flow.Assembler().size(), perf_counter() - start,
        flow.NonlinearSolver().linear_history()), flush=True)
    if not np.isfinite(re):
        exact = panel_method(profile(digits, 2.0 * np.pi * np.arange(800) / 800), alpha)
        print('panel method: lift {:.5f}, lowest pressure coefficient {:.4f} (this flow {:.4f})'.format(
            exact['lift'], exact['pressure'].min(), 2.0 * flow.pressure()[:n].min()))
