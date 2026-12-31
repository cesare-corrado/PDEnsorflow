#!/usr/bin/env python
"""
    Tier-2 nightly test: the mechanics of a parameter file, run as the PDEnsorflow
    executable runs it (`PDEnsorflow +F block.par`, Tests/FEM/Elasticity/parfile.py): a
    block held at x = 0 and stimulated there; the monodomain gives the activation times,
    then the TanhStress tension contracts a Guccione material along the fibres. The free
    end must move toward the held face, steadily, and the run must end without error.
    About 60 s.

    Copyright 2022-2023 Cesare Corrado (c.corrado@imperial.ac.uk)
"""
import os
import sys
import numpy as np
import pytest
# at import, as the other tests: gpuSolve sets the library path of the process up first
from gpuSolve.carp_compatibility.main import main

pytestmark = [pytest.mark.nightly, pytest.mark.gpu]

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', '..', 'FEM', 'Elasticity'))


def test_a_contracting_block_from_a_parameter_file(tmp_path):
    import parfile
    right = parfile.write_block(str(tmp_path))
    here = os.getcwd()
    os.chdir(tmp_path)
    try:
        assert main(['+F', 'block.par', '-tend', '60']) == 0
    finally:
        os.chdir(here)
    fname  = os.path.join(str(tmp_path), 'out_block', 'u.igb')
    header = dict(item.split(':', 1) for item in open(fname, 'rb').read(1024).decode('ascii', 'ignore').split() if ':' in item)
    frames = np.fromfile(fname, dtype='<f4', offset=1024).reshape(-1, int(header['x']), 3)
    end    = frames[:, right, 0].mean(axis=1)
    print('mean u_x of the free end (um):', end)
    assert np.all(np.isfinite(frames))
    # measured on 31 December 2026: the free end moves back steadily, -1155 um of the
    # 4000 at 60 ms (CPU and GPU)
    assert end[0] == 0.0
    assert np.all(np.diff(end) <= 1.0e-3)
    assert -2000.0 < end[-1] < -800.0
