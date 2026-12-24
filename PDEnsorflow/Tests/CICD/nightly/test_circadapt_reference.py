#!/usr/bin/env python
"""
    Tier-2 nightly test: the closed circulation of CircAdapt alone (four chambers of zero
    dimension) after 30 beats, against the circulation tool of the reference simulator,
    run with the same parameters: no septum (TriSeg off), no pericardium, negative
    pressures allowed, the blood conserved, Runge-Kutta-Fehlberg. The two agree on the four
    chambers and the aorta. The atria agree only because blood flows back through the
    venous orifices when an atrium contracts, as in the tool: with orifices that close,
    the peak pressure of the left atrium was 13.2 against 16.6 mmHg.

    Copyright 2022-2023 Cesare Corrado (c.corrado@imperial.ac.uk)
"""
import numpy as np
import pytest
from gpuSolve.physics.circulation import CircAdapt

pytestmark = [pytest.mark.nightly]

MMHG = 0.133322368
# the 30th beat of the reference tool: pressures in mmHg, volumes in mL
REFERENCE = {'lv_pressure': (1.74, 111.06), 'lv_volume': (24.20, 88.20), 'ao_pressure': (65.78, 95.44),
             'ao_mean': 77.91, 'rv_pressure': (-0.63, 30.47), 'la_pressure': (0.56, 16.60),
             'ra_pressure': (-1.66, 6.50), 'la_volume': (32.15, 76.67), 'ra_volume': (26.12, 61.00),
             'po_backflow': -212.5}


def test_thirty_beats_against_the_reference_tool():
    model   = CircAdapt({'cavities': [], 'substep': 2.0e-4})
    start   = model.blood_volume()
    model.advance(30 * 850.0, 1.0)
    history = model.history()
    last    = history['time'] > history['time'][-1] - 850.0
    p, V    = history['pressure'][last] / MMHG, history['volume'][last] / 1.0e3
    stroke  = np.ptp(V[:, 0])
    print('LV p', p[:, 0].min(), p[:, 0].max(), 'V', V[:, 0].min(), V[:, 0].max(), 'AO', p[:, 4].min(), p[:, 4].max(),
          p[:, 4].mean(), 'RV', p[:, 1].max(), 'LA', p[:, 2].max(), 'RA', p[:, 3].max(),
          'atrial strokes', np.ptp(V[:, 2]), np.ptp(V[:, 3]), 'PO', history['flow'][last, 5].min())
    assert abs(model.blood_volume() - start) < 1.0e-12 * start
    # measured: -0.5%, -1.7%, -0.8% and -1.0%, +2.0%, -7.5%
    assert abs(p[:, 0].max() / REFERENCE['lv_pressure'][1] - 1.0) < 0.02
    assert abs(stroke / np.diff(REFERENCE['lv_volume'])[0] - 1.0) < 0.03
    assert abs(p[:, 4].min() / REFERENCE['ao_pressure'][0] - 1.0) < 0.02
    assert abs(p[:, 4].max() / REFERENCE['ao_pressure'][1] - 1.0) < 0.02
    assert abs(p[:, 4].mean() / REFERENCE['ao_mean'] - 1.0) < 0.03
    assert abs(p[:, 1].max() / REFERENCE['rv_pressure'][1] - 1.0) < 0.03
    assert abs(p[:, 2].max() / REFERENCE['la_pressure'][1] - 1.0) < 0.03
    assert abs(p[:, 3].max() / REFERENCE['ra_pressure'][1] - 1.0) < 0.05
    assert abs(np.ptp(V[:, 2]) / np.diff(REFERENCE['la_volume'])[0] - 1.0) < 0.04
    assert abs(np.ptp(V[:, 3]) / np.diff(REFERENCE['ra_volume'])[0] - 1.0) < 0.04
    assert abs(history['flow'][last, 5].min() / REFERENCE['po_backflow'] - 1.0) < 0.15
