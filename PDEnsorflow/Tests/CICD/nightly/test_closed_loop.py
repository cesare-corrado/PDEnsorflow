#!/usr/bin/env python
"""
    Tier-2 nightly test: a beat of the ventricle of the 2025 benchmark as the left ventricle
    of the closed circulation of CircAdapt (Tests/FEM/Elasticity/closedloop.py).

    Copyright 2022-2023 Cesare Corrado (c.corrado@imperial.ac.uk)
"""
import os
import sys
import numpy as np
import pytest

FEM = os.path.join(os.path.dirname(__file__), '..', '..', 'FEM')
sys.path.insert(0, os.path.join(FEM, 'Elasticity'))

from closedloop import MMHG, closed_loop

pytestmark = [pytest.mark.nightly, pytest.mark.gpu]


def test_a_beat_in_the_closed_circulation():
    """The phases of a beat in their order (filling, isovolumic contraction, ejection,
    isovolumic relaxation, filling); the volume of the cavity is that of the chamber of the
    model; no blood is lost. Measured: from 188.1 to 98.5 mL, up to 137.2 mmHg."""
    model, solver = closed_loop(1.0, 5.0, 'bossak')
    history = model.history()
    flow    = history['flow']
    phase   = np.where(flow[:, 2] > 1.0e-6, 1, 0) + np.where(flow[:, 0] > 1.0e-6, 2, 0)
    order   = [int(p) for k, p in enumerate(phase) if k == 0 or p != phase[k - 1]]
    volume  = history['volume'][:, 0] / 1.0e3
    peak    = history['pressure'][:, 0].max() / MMHG
    print(order, volume.min(), volume.max(), peak, model.blood_volume())
    assert order == [1, 0, 2, 0, 1]
    assert abs(solver.cavity_volumes()[0] - model.volumes()[0]) < 1.0e-8 * model.volumes()[0]
    assert np.ptp(history['volume'].sum(axis=1)) < 1.0e-9 * model.blood_volume()
    assert abs(volume.min() / 98.5 - 1.0) < 0.02 and abs(volume.max() / 188.1 - 1.0) < 0.02
    assert abs(peak / 137.2 - 1.0) < 0.02
