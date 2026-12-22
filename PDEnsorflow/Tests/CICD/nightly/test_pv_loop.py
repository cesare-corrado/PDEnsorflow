#!/usr/bin/env python
"""
    Tier-2 nightly test: a beat of a small ventricle joined to an atrium and to a
    three-element Windkessel (Tests/FEM/Elasticity/pvloop.py), with both time schemes.

    Copyright 2022-2023 Cesare Corrado (c.corrado@imperial.ac.uk)
"""
import os
import sys
import numpy as np
import pytest

FEM = os.path.join(os.path.dirname(__file__), '..', '..', 'FEM')
sys.path.insert(0, os.path.join(FEM, 'Elasticity'))

from pvloop import phases, pv_loop

pytestmark = [pytest.mark.nightly, pytest.mark.gpu]


@pytest.mark.parametrize('scheme', ['bossak', 'generalized_alpha'])
def test_pressure_volume_loop(scheme):
    """The phases of a heartbeat in their order; the volume does not change while both
    valves are closed, after the first step (where the trapezoidal rule takes half the flow
    of the step before); the cavity ejects 8.4% of its volume (more than 5% is checked);
    the volume lost or gained is the integral of the flows of the Windkessel (measured
    1e-9 of the volume)."""
    times, volumes, history, solver = pv_loop(scheme)
    order   = phases(history)
    print(scheme, order, volumes.min(), volumes.max(), history['pressure'].max())
    assert order[:5] == [1, 0, 2, 0, 1]
    phase   = 2 * history['outflow_open'][:, 0] + history['inflow_open'][:, 0]
    closed  = np.flatnonzero((phase[1:] == 0) & (phase[:-1] == 0)) + 2
    assert closed.shape[0] > 5 and np.abs(volumes[closed] - volumes[closed - 1]).max() < 1.0e-8 * volumes[0]
    ejected = np.flatnonzero(phase == 2)
    assert volumes[ejected[-1] + 1] < 0.95 * volumes[ejected[0]]
    net     = np.concatenate([[0.0], history['outflow'][:, 0] - history['inflow'][:, 0]])
    dt      = np.diff(times)
    np.testing.assert_allclose(volumes[1:] - volumes[0], -np.cumsum(0.5 * (net[1:] + net[:-1]) * dt),
                               atol=1.0e-6 * volumes[0])
