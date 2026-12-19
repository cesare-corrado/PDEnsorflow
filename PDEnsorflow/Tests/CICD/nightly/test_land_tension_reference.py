#!/usr/bin/env python
"""
    Twitch of LandTension against the reference single-cell tool (bench), which
    has the same model as the plugin Stress_Land17.

    At lengths other than the reference one the two differ on purpose: the plugin
    multiplies the tension by max(l, 0.87), and this library by the overlap h(l) of
    the paper (the reference's own Tomek20Land17_DynSarc uses h(l) too). The factor
    is taken out of the comparison. Skips where bench is not installed.

    Marked nightly (it needs the reference, not a GPU).

    Copyright 2022-2023 Cesare Corrado (c.corrado@imperial.ac.uk)
"""
import os
os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '2')

import shutil
import subprocess
import numpy as np
import pytest
import tensorflow as tf

from gpuSolve.physics.mechanics import LandTension

pytestmark = [pytest.mark.nightly]


@pytest.mark.parametrize('strain', [0.0, -0.1])
def test_twitch_against_the_reference(strain, tmp_path):
    if shutil.which('bench') is None:
        pytest.skip('bench is not installed')
    subprocess.run(['bench', '--imp', 'Tomek', '--plug-in', 'Stress_Land17', '--numstim', '1', '--duration', '600', '--dt', '0.01',
                    '--dt-out', '1', '--validate', '--strain', str(strain), '--strain-time', '0'],
                   cwd=tmp_path, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    calcium, tension, stretch = [np.fromfile(tmp_path / 'BENCH_REG{}.bin'.format(name))
                                 for name in ('_Tomek.Cai', '.Tension', '.Lambda')]
    # the tool stores the strain in single precision
    assert np.ptp(stretch) < 1.0e-12 and abs(stretch[0] - 1.0 - strain) < 1.0e-6
    one   = np.ones((1, 1))
    model = LandTension()
    # the plugin starts with every state at 0
    zero  = tf.zeros((1, 1), dtype=tf.float64)
    model.set_state(((zero,) * 6, tf.constant(calcium[0] * one), stretch[0] * one, (1.0, 1.0)))
    found = [0.0]
    for value in calcium[1:]:
        model.advance(1.0, value * one)
        s = model.states()
        found.append((120.0 / 0.25 * ((s['Zs'] + 1.0) * s['S'] + s['Zw'] * s['W'])).item())
    error = np.abs(np.array(found) * max(stretch[0], 0.87) - tension)
    print('strain {}: peak {:.3f} kPa, largest difference {:.5f}, after 20 ms {:.5f}'.format(
        strain, tension.max(), error.max(), error[20:].max()))
    assert error.max() < 0.01 and error[20:].max() < 0.002
