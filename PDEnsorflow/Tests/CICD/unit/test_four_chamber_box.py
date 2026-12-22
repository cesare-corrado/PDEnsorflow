#!/usr/bin/env python
"""
    Tier-1 unit test for a solid with several cavities: FourChamberBox, and its four
    closed cavities joined together to a circulation.

    Copyright 2022-2023 Cesare Corrado (c.corrado@imperial.ac.uk)
"""
import os
os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '2')

import numpy as np

from gpuSolve.entities.fourchamberbox import FourChamberBox
from gpuSolve.physics import ElasticitySolver
from gpuSolve.physics.circulation import Windkessel
from gpuSolve.physics.mechanics import ActiveStress, NeoHooke, PrescribedTension

SMALL  = {'ventricle': (2, 2, 2), 'atrium': (2, 2, 2)}
# valves that never open: the atrium far below the cavity, the artery far above it
SEALED = {'inflow_resistance': 0.05, 'atrial_pressure': -1.0e3, 'impedance': 0.2, 'resistance': 4.0,
          'compliance': 1.0e6, 'arterial_pressure': 1.0e3}


def test_the_cavities_are_closed():
    """Four closed cavities, with the volumes of their boxes; the regions and the fibres."""
    shape  = FourChamberBox()
    mesh   = shape.mesh()
    assert np.array_equal(np.bincount(mesh.Elems()['Tetras'][:, 4]), [0, 936, 684, 576, 432, 396])
    solver = ElasticitySolver({'kappa': None, 'preconditioner': 'lu'})
    solver.set_mesh(mesh)
    solver.set_material(NeoHooke({'mu': 10.0}))
    solver.add_support(shape.epicardium, {'normal_stiffness': 1.0})
    cavities = [solver.add_cavity(shape.lining(chamber), 0.0, {'caps': False}) for chamber in shape.CHAMBERS]
    solver.finalize_for_run()
    assert [cavity.openings() for cavity in cavities] == [0, 0, 0, 0]
    np.testing.assert_allclose(solver.cavity_volumes(), [96000.0, 96000.0, 48000.0, 48000.0], rtol=1.0e-12)
    fibres, sheets = shape.directions(np.asarray(mesh.Pts()))
    np.testing.assert_allclose(np.linalg.norm(fibres, axis=1), 1.0, rtol=1.0e-12)
    assert np.abs(np.sum(fibres * sheets, axis=1)).max() < 1.0e-12 and np.abs(fibres[:, 2]).max() == 0.0


def _box(circulation, pressures):
    """ the small box on springs, its four cavities with the pressures, joined to the
        circulation if it is not None; returns the solver, the tension and the regions """
    shape   = FourChamberBox(SMALL)
    mesh    = shape.mesh()
    solver  = ElasticitySolver({'kappa': None, 'preconditioner': 'lu'})
    solver.set_mesh(mesh)
    solver.set_material(NeoHooke({'mu': 10.0}))
    solver.add_support(shape.epicardium, {'normal_stiffness': 1.0})
    solver.add_support(shape.top, {'stiffness': 1.0})
    centres = np.asarray(mesh.Pts())[mesh.Elems()['Tetras'][:, :4]].mean(axis=1)
    tension = PrescribedTension(0.0, centres.shape[0])
    solver.set_active_stress(ActiveStress(tension, {'fibres': shape.directions(centres)[0]}))
    for chamber, pressure in zip(shape.CHAMBERS, pressures):
        solver.add_cavity(shape.lining(chamber), pressure, {'caps': False})
    if circulation is not None:
        solver.set_circulation(circulation)
    solver.finalize_for_run()
    return(solver, tension, mesh.Elems()['Tetras'][:, 4])


def test_four_sealed_cavities():
    """All valves closed and the left ventricle alone contracts: no volume changes, the
    septum and the plates give a pressure to the other three cavities, and the solid at
    rest under those four pressures and the tension keeps the volumes at rest."""
    model = Windkessel({'cavities': [dict(SEALED) for _ in range(4)]})
    solver, tension, region = _box(model, [0.0] * 4)
    rest  = solver.cavity_volumes()
    for n in range(4):
        tension.set_tension(np.where(region == 1, 2.0 * (n + 1), 0.0))
        assert solver.advance(5.0, load=1.0)
        assert np.abs(solver.cavity_volumes() / rest - 1.0).max() < 1.0e-9
    pressure = solver.cavity_pressures()
    print(pressure)
    assert pressure[0] > 3.0 and min(abs(pressure[1:])) > 0.05
    # without circulation: with rho = 0 advance finds the equilibrium of the new tension
    static, tension, _ = _box(None, pressure)
    tension.set_tension(np.where(region == 1, 8.0, 0.0))
    assert static.advance(5.0, load=1.0)
    assert np.abs(static.cavity_volumes() / rest - 1.0).max() < 1.0e-8
    assert np.abs(static.displacement() - solver.displacement()).max() < 1.0e-6 * np.abs(solver.displacement()).max()
