#!/usr/bin/env python
"""
    Beats of four chambers of tissue in the closed circulation of CircAdapt: the four
    cavities of a FourChamberBox are the four chambers of the model, which keeps only the
    arteries, the veins, the peripheral beds and the valves.

    The planes of the valves are tissue, as in many meshes of four chambers: each cavity is
    closed, the flow through a valve is that of the model, and the plate between an atrium
    and its ventricle carries the difference of their pressures. The septum makes the
    ventricles interact.

    The active tension of each region is a smooth twitch, sin^2 between its beginning and
    its end, at the times at which the model activates its chambers (ventricles at 160 ms,
    atria at the beginning of the cycle). The plates do not contract.

    Usage: python fourchamber.py [beats [dt [cell]]]
        beats (default 1), dt in ms (5), cell: the side of the cells in mm (20)

    Copyright 2022-2023 Cesare Corrado (c.corrado@imperial.ac.uk)
"""
import os
os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '2')

import sys
from time import perf_counter
import numpy as np
from gpuSolve.entities.fourchamberbox import FourChamberBox
from gpuSolve.entities.functionspace import FunctionSpace
from gpuSolve.physics import ElasticitySolver
from gpuSolve.physics.circulation import CircAdapt
from gpuSolve.physics.mechanics import ActiveStress, HolzapfelOgden, PrescribedTension

CYCLE = 850.0
MMHG  = 0.133322368
# per region (LV, RV, LA, RA, plates): the beginning and the end of the twitch (ms) and
# its largest tension (kPa)
TWITCH = {1: (160.0, 560.0, 90.0), 2: (160.0, 560.0, 80.0), 3: (0.0, 200.0, 15.0), 4: (0.0, 200.0, 10.0),
          5: (0.0, 1.0, 0.0)}


def twitch(t: float, start: float, end: float, peak: float) -> float:
    """ twitch(t,start,end,peak) returns peak sin^2 between start and end, 0 elsewhere """
    if t <= start or t >= end:
        return(0.0)
    return(peak * np.sin(np.pi * (t - start) / (end - start))**2)


def four_chambers(beats: float = 1.0, dt: float = 5.0, cell: float = 20.0, verbose: bool = False,
                  config: dict = None, twitches: dict = None) -> tuple:
    """ four_chambers(beats,dt,cell,verbose,config,twitches) returns the circulation and the
        solver after the beats; config is added to that of the solver, twitches replaces
        entries of TWITCH """
    twitches = {**TWITCH, **({} if twitches is None else twitches)}
    shape    = FourChamberBox({'cell': cell, 'ventricle': tuple(int(round(n * 10.0 / cell)) for n in (4, 4, 6)),
                               'atrium': tuple(int(round(n * 10.0 / cell)) for n in (4, 4, 3))})
    solver   = ElasticitySolver({'kappa': 1000.0, 'volume_law': 'logarithmic', 'rho': 1.0, 'viscosity': 100.0,
                                 **({} if config is None else config)})
    mesh     = shape.mesh()
    solver.set_mesh(mesh)
    space    = FunctionSpace(mesh, {'order': 2})
    points   = space.quadrature_points(solver.quad_degree())
    fibres, sheets = shape.directions(points)
    solver.set_material(HolzapfelOgden({'fibres': fibres, 'sheets': sheets}))
    region   = mesh.Elems()['Tetras'][:, 4]
    tension  = PrescribedTension(0.0, region.shape[0])
    solver.set_active_stress(ActiveStress(tension, {'fibres': fibres, 'scaling': 'constant'}))
    solver.add_support(shape.epicardium, {'normal_stiffness': 100.0, 'normal_damping': 5.0})
    solver.add_support(shape.top, {'stiffness': 0.1, 'damping': 5.0})
    for chamber in shape.CHAMBERS:
        solver.add_cavity(shape.lining(chamber), 0.0, {'caps': False})
    model    = CircAdapt({'cavities': list(shape.CHAMBERS)})
    solver.set_circulation(model)
    solver.finalize_for_run()
    steps    = int(round(beats * CYCLE / dt))
    for n in range(steps):
        t = ((n + 1) * dt) % CYCLE
        tension.set_tension(np.array([twitch(t, *twitches[r]) for r in region]))
        if not solver.advance(dt, load=1.0):
            raise RuntimeError('four_chambers: no convergence at t = {} ms'.format((n + 1) * dt))
        if verbose:
            p, V, q = [model.history()[name][-1] for name in ('pressure', 'volume', 'flow')]
            print('t {:6.1f} ms: V (mL) LV {:6.1f} RV {:6.1f} LA {:5.1f} RA {:5.1f}; p (mmHg) LV {:6.1f} RV {:5.1f} '
                  'LA {:5.1f} RA {:5.1f} AO {:6.1f}; AV {:6.1f} MV {:6.1f} PV {:6.1f} TV {:6.1f} mL/s; Newton {}'.format(
                      (n + 1) * dt, *(V[:4] / 1e3), *(p[:5] / MMHG), q[0], q[2], q[1], q[3],
                      solver.NonlinearSolver().niters()), flush=True)
    return(model, solver)


if __name__ == '__main__':
    given = sys.argv[1:4] + ['1', '5', '20'][len(sys.argv[1:4]):]
    start = perf_counter()
    model, solver = four_chambers(float(given[0]), float(given[1]), float(given[2]), verbose=True)
    history = model.history()
    print('{} unknowns; LV from {:.1f} to {:.1f} mL, up to {:.1f} mmHg; blood {:.6f} mL; {:.0f} s'.format(
        solver.Assembler().size(), history['volume'][:, 0].min() / 1e3, history['volume'][:, 0].max() / 1e3,
        history['pressure'][:, 0].max() / MMHG, model.blood_volume() / 1e3, perf_counter() - start))
