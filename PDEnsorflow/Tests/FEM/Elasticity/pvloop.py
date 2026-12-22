#!/usr/bin/env python
"""
    A beat of a small ventricle joined to an atrium and to a three-element Windkessel: the
    pressure-volume loop, with the valves that open and close.

    EllipsoidVentricle (4 x 6 x 2 cells, 7338 unknowns), neo-Hookean and incompressible, on
    springs at the base and along the normal of the epicardium; a tension of the fibres
    that rises and falls as sin^2 in 200 ms. The phases come in the order of a heartbeat:
    filling, isovolumic contraction, ejection, isovolumic relaxation, filling.

    Usage: python pvloop.py [scheme [dt [end [output.npz]]]]
        scheme bossak (default) or generalized_alpha; dt and end in ms (5, 300)

    Copyright 2022-2023 Cesare Corrado (c.corrado@imperial.ac.uk)
"""
import os
os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '2')

import sys
from time import perf_counter
import numpy as np
from gpuSolve.entities.ellipsoidventricle import EllipsoidVentricle
from gpuSolve.physics import ElasticitySolver
from gpuSolve.physics.circulation import Windkessel
from gpuSolve.physics.mechanics import ActiveStress, NeoHooke, PrescribedTension

# kPa, ms, mm^3: resistances in kPa ms/mm^3, compliance in mm^3/kPa
CIRCULATION = {'inflow_resistance': 0.05, 'atrial_pressure': 0.3, 'impedance': 0.2, 'resistance': 4.0,
               'compliance': 30.0, 'venous_pressure': 0.5, 'arterial_pressure': 2.0}


def twitch(t: float) -> float:
    """ twitch(t) returns the tension of the fibres (kPa) at the time t (ms) """
    return(40.0 * np.sin(np.pi * t / 200.0)**2 if t < 200.0 else 0.0)


def pv_loop(scheme: str = 'bossak', dt: float = 5.0, end: float = 300.0, verbose: bool = False) -> tuple:
    """ pv_loop(scheme,dt,end,verbose) returns the times, the cavity volumes, the history of
        the Windkessel and the solver """
    shape   = EllipsoidVentricle()
    mesh    = shape.mesh((4, 6, 2))
    solver  = ElasticitySolver({'kappa': None, 'rho': 1.0e-3, 'time_scheme': scheme, 'rho_inf': 0.5})
    solver.set_mesh(mesh)
    solver.set_material(NeoHooke({'mu': 10.0}))
    solver.add_support(shape.base, {'stiffness': 1.0})
    solver.add_support(shape.epicardium, {'normal_stiffness': 1.0})
    centres = np.asarray(mesh.Pts())[mesh.Elems()['Tetras'][:, :4]].mean(axis=1)
    tension = PrescribedTension(0.0, centres.shape[0])
    solver.set_active_stress(ActiveStress(tension, {'fibres': shape.directions(centres)[0]}))
    cavity  = solver.add_cavity(shape.endocardium)
    model   = Windkessel({'cavities': [CIRCULATION]})
    solver.set_circulation(model)
    solver.finalize_for_run()
    times   = dt * np.arange(int(round(end / dt)) + 1)
    volumes = [cavity.volume(np.zeros((solver.space().nnodes(), 3)))]
    for start, stop in zip(times[:-1], times[1:]):
        tension.set_tension(twitch(stop))
        if not solver.advance(stop - start, load=1.0):
            raise RuntimeError('pv_loop: no convergence at t = {} ms'.format(stop))
        volumes.append(solver.cavity_volumes()[0])
        if verbose:
            inflow, outflow = model.valves()
            print('t {:6.1f} ms: V {:8.2f} mm^3, p {:6.3f} kPa, p_art {:6.3f} kPa, valves in {:d} out {:d}, Newton {}'.format(
                stop, volumes[-1], solver.cavity_pressures()[0], model.arterial_pressure()[0], int(inflow[0]),
                int(outflow[0]), solver.NonlinearSolver().niters()), flush=True)
    return(times, np.array(volumes), model.history(), solver)


def phases(history: dict) -> list:
    """ phases(history) returns the sequence of the states of the valves: 1 filling,
        0 isovolumic, 2 ejection """
    phase = 2 * history['outflow_open'][:, 0] + history['inflow_open'][:, 0]
    return([int(p) for k, p in enumerate(phase) if k == 0 or p != phase[k - 1]])


if __name__ == '__main__':
    given  = sys.argv[1:4] + ['bossak', '5', '300'][len(sys.argv[1:4]):]
    start  = perf_counter()
    times, volumes, history, solver = pv_loop(given[0], float(given[1]), float(given[2]), verbose=True)
    print('phases {}, V from {:.1f} to {:.1f} mm^3, p up to {:.2f} kPa, {:.0f} s'.format(
        phases(history), volumes.min(), volumes.max(), history['pressure'].max(), perf_counter() - start))
    if len(sys.argv) > 4:
        np.savez(sys.argv[4], times=times, volumes=volumes, **history)
