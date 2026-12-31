#!/usr/bin/env python
"""
    Beats of a left ventricle in the closed circulation of CircAdapt: the other three
    chambers, the arteries, the veins and the peripheral beds are of zero dimension.

    The ventricle, its material (Holzapfel-Ogden, nearly incompressible), its supports and
    its active stress are those of heartbeat.py, the benchmark of Arostica et al. (2025);
    the pressure of the cavity is no longer given but found with the circulation. The
    active stress of the benchmark begins at 160 ms, when the ventricles of the
    circulation are activated, and repeats every cycle of 850 ms.

    A neo-Hookean ventricle is no good here. At a given pressure its inflation has a
    largest pressure, about 1.24 mu h / R, beyond which no equilibrium exists. In
    December 2026 GMRES stalled at 22, 57 and 118 mmHg for mu = 5, 15 and 30 kPa; on
    31 December 2026, with mu = 5 kPa and dt = 5 ms, Newton stops at 425 ms instead
    (about 75 mmHg, during ejection). One GMRES on the solid and the cavities together
    (not kept) stopped at the same time and took twice as long, so the cause is not the
    bordering. The Jacobian is not singular there (its smallest eigenvalues, and those
    with the cavity, are as in the steps that converge); the residual that is left sits
    at the endocardial apex, whose tetrahedra are inverted (det F down to -1.9) and whose
    pressure is +-114 kPa. A finer mesh (6, 12, 3) stops sooner (385 ms, 63 mmHg): the
    soft wall folds at the apex, where the fibres meet. The exponential law of the
    myocardium stiffens first.

    Usage: python closedloop.py [beats [dt [scheme [output.npz]]]]
        beats (default 1), dt in ms (5), scheme bossak (default) or generalized_alpha

    Copyright 2022-2023 Cesare Corrado (c.corrado@imperial.ac.uk)
"""
import os
os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '2')

import sys
from time import perf_counter
import numpy as np
from gpuSolve.entities import EllipsoidVentricle
from gpuSolve.entities.functionspace import FunctionSpace
from gpuSolve.physics import ElasticitySolver
from gpuSolve.physics.circulation import CircAdapt
from gpuSolve.physics.mechanics import ActiveStress, HolzapfelOgden, PrescribedTension
from heartbeat import loads, wall_depth

CYCLE = 850.0
MMHG  = 0.133322368


def closed_loop(beats: float = 1.0, dt: float = 5.0, scheme: str = 'bossak', cells: tuple = (4, 8, 2),
                verbose: bool = False, config: dict = None) -> tuple:
    """ closed_loop(beats,dt,scheme,cells,verbose,config) returns the circulation and the
        solver after the beats; config is added to that of the solver """
    shape   = EllipsoidVentricle({'endo': (25.0, 90.0), 'epi': (35.0, 97.0), 'base': (90.0 * 5.0 / 17.0, 97.0 * 5.0 / 20.0),
                                  'angles': (60.0, -60.0)})
    solver  = ElasticitySolver({'kappa': 1000.0, 'volume_law': 'logarithmic', 'rho': 1.0, 'viscosity': 100.0,
                                'time_scheme': scheme, 'rho_inf': 0.5, **({} if config is None else config)})
    mesh    = shape.mesh(cells)
    solver.set_mesh(mesh)
    space   = FunctionSpace(mesh, {'order': 2})
    degree  = solver.quad_degree()
    fibres, _, sheets = shape.directions(space.quadrature_points(degree), wall_depth(space, shape, degree))
    solver.set_material(HolzapfelOgden({'fibres': fibres, 'sheets': sheets}))
    tension = PrescribedTension(0.0, fibres.shape[0])
    solver.set_active_stress(ActiveStress(tension, {'fibres': fibres, 'scaling': 'constant'}))
    solver.add_support(shape.epicardium, {'normal_stiffness': 100.0, 'normal_damping': 5.0})
    solver.add_support(shape.base, {'stiffness': 0.1, 'damping': 5.0})
    solver.add_cavity(shape.endocardium)
    model   = CircAdapt({'cavities': ['LV']})
    solver.set_circulation(model)
    solver.finalize_for_run()
    stress  = loads(CYCLE)[0]
    steps   = int(round(beats * CYCLE / dt))
    for n in range(steps):
        tension.set_tension(stress(((n + 1) * dt) % CYCLE))
        if not solver.advance(dt, load=1.0):
            raise RuntimeError('closed_loop: no convergence at t = {} ms'.format((n + 1) * dt))
        if verbose:
            p, V, q = [model.history()[name][-1] for name in ('pressure', 'volume', 'flow')]
            print('t {:6.1f} ms: LV {:7.2f} mL {:6.2f} mmHg, AO {:6.2f} mmHg, LA {:6.2f} mmHg, MV {:6.1f} AV {:6.1f} mL/s, '
                  'Newton {}'.format((n + 1) * dt, V[0] / 1e3, p[0] / MMHG, p[4] / MMHG, p[2] / MMHG, q[2], q[0],
                                     solver.NonlinearSolver().niters()), flush=True)
    return(model, solver)


if __name__ == '__main__':
    given = sys.argv[1:4] + ['1', '5', 'bossak'][len(sys.argv[1:4]):]
    start = perf_counter()
    model, solver = closed_loop(float(given[0]), float(given[1]), given[2], verbose=True)
    history = model.history()
    print('{} unknowns; LV from {:.1f} to {:.1f} mL, up to {:.1f} mmHg; blood {:.6f} mL; {:.0f} s'.format(
        solver.Assembler().size(), history['volume'][:, 0].min() / 1e3, history['volume'][:, 0].max() / 1e3,
        history['pressure'][:, 0].max() / MMHG, model.blood_volume() / 1e3, perf_counter() - start))
    if len(sys.argv) > 4:
        np.savez(sys.argv[4], **{name: value for name, value in history.items() if isinstance(value, np.ndarray)})
