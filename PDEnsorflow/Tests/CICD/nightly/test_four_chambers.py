#!/usr/bin/env python
"""
    Tier-2 nightly test: a beat of the four chambers of tissue of FourChamberBox as the four
    chambers of the closed circulation of CircAdapt (Tests/FEM/Elasticity/fourchamber.py).

    Copyright 2022-2023 Cesare Corrado (c.corrado@imperial.ac.uk)
"""
import os
import sys
import numpy as np
import pytest

FEM = os.path.join(os.path.dirname(__file__), '..', '..', 'FEM')
sys.path.insert(0, os.path.join(FEM, 'Elasticity'))

from fourchamber import MMHG, four_chambers

pytestmark = [pytest.mark.nightly, pytest.mark.gpu]


def test_a_beat_of_four_chambers():
    """The left ventricle goes through the phases of a beat in their order, with its volume
    constant while both its valves are closed; the right ventricle ejects; the four volumes
    of the solid are those of the chambers of the model; no blood is lost. Measured, with the
    venous orifices open both ways: LV from 110.6 to 90.3 mL, up to 93.1 mmHg; RV up to
    15.5 mmHg."""
    model, solver = four_chambers(1.0, 5.0, 20.0)
    history = model.history()
    flow, volume, pressure = history['flow'], history['volume'], history['pressure']
    phase   = np.where(flow[:, 2] > 1.0e-6, 1, 0) + np.where(flow[:, 0] > 1.0e-6, 2, 0)
    order   = [int(p) for k, p in enumerate(phase) if k == 0 or p != phase[k - 1]]
    closed  = [k for k in range(1, phase.shape[0]) if phase[k] == 0 and phase[k - 1] == 0]
    lv, rv  = volume[:, 0] / 1.0e3, volume[:, 1] / 1.0e3
    peak    = pressure[:, :2].max(axis=0) / MMHG
    print(order, lv.min(), lv.max(), rv.min(), rv.max(), peak, model.blood_volume())
    assert order == [1, 0, 2, 0, 1]
    assert np.abs(volume[closed, 0] - volume[np.array(closed) - 1, 0]).max() < 1.0e-9 * volume[:, 0].max()
    assert flow[:, 1].max() > 10.0 and rv.max() - rv.min() > 5.0
    np.testing.assert_allclose(solver.cavity_volumes(), model.volumes()[:4], rtol=1.0e-8)
    assert np.ptp(volume.sum(axis=1)) < 1.0e-9 * model.blood_volume()
    assert abs(lv.min() / 90.3 - 1.0) < 0.02 and abs(lv.max() / 110.6 - 1.0) < 0.02
    assert abs(peak[0] / 93.1 - 1.0) < 0.02 and abs(peak[1] / 15.5 - 1.0) < 0.05
