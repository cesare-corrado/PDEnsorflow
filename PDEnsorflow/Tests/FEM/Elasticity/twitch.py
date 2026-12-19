#!/usr/bin/env python
"""
    Twitch of a slab of myocardium: the action potential travels along the fibres,
    the calcium of every cell (ten Tusscher-Panfilov) drives the tension of Land et
    al. (2017), and the slab, held at one end, shortens.

    The cells start from the state after 20 beats at 1 Hz. From the published initial
    state the first calcium transient is five times smaller, and the slab hardly moves.

    The coupling goes one way: the deformation changes neither the conduction nor
    the calcium of the cells.

    Usage: python twitch.py [duration (ms)] [mechanical step (ms)] (default 300 2)

    Copyright 2022-2023 Cesare Corrado (c.corrado@imperial.ac.uk)
"""
import os
import sys
import tempfile
os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '2')
from time import perf_counter
import numpy as np

from gpuSolve.entities.boxmesh import box_mesh
from gpuSolve.entities.triangulation import Triangulation
from gpuSolve.ionic.ten_tusscher_panfilov import TenTusscherPanfilov
from gpuSolve.physics import ElasticitySolver, MonodomainSolver
from gpuSolve.physics.mechanics import ActiveStress, Guccione, LandTension
from gpuSolve.physics.prepacer import Prepacer
import tensorflow as tf

SIZE     = (10.0, 4.0, 2.0)     # mm
CELLS    = (20, 8, 4)
DT       = 0.02                 # ms, electrical step
SIGMA_L  = 0.1                  # mm^2/ms, along the fibres
SIGMA_T  = 0.02
BCL      = 1000.0               # ms, period of the beats that prepare the cells
BEATS    = 20


def electrics(mesh: Triangulation, duration: float) -> MonodomainSolver:
    """ electrics(mesh,duration) returns the electrical problem, stimulated at x = 0 """
    with tempfile.TemporaryDirectory() as folder:
        name = os.path.join(folder, 'slab.pkl')
        mesh.saveMesh(name)
        model = MonodomainSolver(TenTusscherPanfilov(dt=DT), {'mesh_file_name': name, 'dt': DT, 'Tend': duration})

    def conductivity(elemtype, iElem, domain, matprop):
        f = domain.Fibres()[iElem, :]
        return(SIGMA_T * np.eye(3) + (SIGMA_L - SIGMA_T) * np.outer(f, f))

    model.add_material_function('mass', lambda *args: None)
    model.add_material_function('stiffness', conductivity)
    model.assemble_matrices()
    npt = mesh.Pts().shape[0]
    model.set_initial_condition(np.full(npt, -85.23, dtype=np.float32))
    model.add_stimulus(mesh.Pts()[:, 0] < 1.01, {'tstart': 1.0, 'nstim': 1, 'period': 1000, 'duration': 1.0,
                                                'intensity': 60.0, 'name': 'S1'})
    # every cell at the same phase: the wave crosses the slab in a small part of BCL
    prepacer = Prepacer({'bcl': BCL, 'beats': BEATS, 'stimdur': 1.0, 'stimstr': 60.0, 'dt': DT, 'tend': duration})
    prepacer.set_model_factory(lambda: TenTusscherPanfilov(dt=DT))
    prepacer.set_lats(np.zeros(npt))
    # one cell and a million steps: the CPU is about 8 times faster than the GPU
    with tf.device('/CPU:0'):
        prepacer.prepace(model)
    print('cells paced for {} beats in {:.0f} s'.format(BEATS, prepacer.elapsed()), flush=True)
    model.finalize_for_run()
    return(model)


def mechanics(mesh: Triangulation) -> ElasticitySolver:
    """ mechanics(mesh) returns the slab, held at x = 0 """
    solver = ElasticitySolver({'kappa': None, 'toll': 1.0e-6, 'toll_rel': 1.0e-6})
    solver.set_mesh(mesh)
    solver.set_material(Guccione({'c': 2.0, 'bf': 8.0, 'bt': 2.0, 'bfs': 4.0, 'fibres': mesh.Fibres()}))
    solver.impose(lambda x: x[:, 0] < 1.0e-9)
    solver.set_active_stress(ActiveStress(LandTension(), {'fibres': mesh.Fibres()}))
    return(solver)


def twitch(duration: float = 300.0, step: float = 2.0) -> np.ndarray:
    """ twitch(duration,step) returns one row per mechanical step: time, largest
        potential, mean calcium (uM), mean stretch of the fibres, shortening (%) """
    mesh   = box_mesh(CELLS, SIZE)
    cells  = electrics(mesh, duration)
    solid  = mechanics(mesh)
    out    = []
    nsub   = int(round(step / DT))
    start  = perf_counter()
    spent  = 0.0
    for k in range(int(round(duration / step))):
        for i in range(nsub):
            cells.step((k * nsub + i + 1) * DT)
        calcium = 1000.0 * cells.ionic_state('_Cai').numpy().reshape(-1)
        t0      = perf_counter()
        if not solid.advance(step, calcium):
            raise RuntimeError('twitch: no equilibrium at {} ms'.format((k + 1) * step))
        spent  += perf_counter() - t0
        x       = solid.deformed_points()[:, 0]
        ending  = mesh.Pts()[:, 0] > SIZE[0] - 1.0e-9
        out.append(((k + 1) * step, float(np.max(cells.U())), calcium.mean(), solid.stretch().mean(),
                    100.0 * (1.0 - x[ending].mean() / SIZE[0])))
        if (k + 1) % max(1, int(round(20.0 / step))) == 0:
            print('t {:5.0f} ms | Vm max {:7.2f} mV | Ca {:.3f} uM | stretch {:.4f} | shortening {:6.2f} %'.format(*out[-1]), flush=True)
    print('{} unknowns, {} steps: electrics {:.0f} s, mechanics {:.0f} s'.format(
        solid.Assembler().size(), len(out), perf_counter() - start - spent, spent))
    return(np.array(out))


if __name__ == '__main__':
    result = twitch(*[float(a) for a in sys.argv[1:3]])
    peak   = result[np.argmax(result[:, 4])]
    print('largest shortening {:.2f} % at {:.0f} ms'.format(peak[4], peak[0]))
