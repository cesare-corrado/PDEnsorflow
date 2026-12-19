#!/usr/bin/env python
"""
    Device memory of the assembly of a Jacobian: it must follow the entries of
    the matrix, not those of the elements, which do not fit a card.

    Copyright 2022-2023 Cesare Corrado (c.corrado@imperial.ac.uk)
"""
import numpy as np
import pytest

pytestmark = [pytest.mark.nightly, pytest.mark.gpu]


def test_peak_memory_of_a_jacobian():
    import gpuSolve  # noqa: F401  (before TensorFlow, which then finds the GPU)
    import tensorflow as tf
    from gpuSolve.entities.boxmesh import box_mesh
    from gpuSolve.entities.functionspace import FunctionSpace
    from gpuSolve.matrices.nonlinearAssembler import NonlinearAssembler
    from gpuSolve.matrices.scalarForm import ScalarForm

    if not tf.config.list_physical_devices('GPU'):
        pytest.skip('no GPU')
    space     = FunctionSpace(box_mesh((32, 32, 32)), {'order': 2})
    batch_mb  = 64.0
    assembler = NonlinearAssembler([space], ScalarForm(mass=1.0, diffusion=1.0), {'batch_mb': batch_mb})
    assembler.set_fixed_dofs(space.dofs(space.boundary_nodes()))
    U         = np.zeros((assembler.size(), 1))
    values    = assembler.jacobian_values(U)
    entries   = 8.0 * values.shape[0] / 2**20
    elements  = 8.0 * space.element_nodes().shape[0] * 10**2 / 2**20
    del values
    info      = tf.config.experimental
    info.reset_memory_stats('GPU:0')
    held      = info.get_memory_info('GPU:0')['current'] / 2**20
    values    = assembler.jacobian_values(U)
    peak      = info.get_memory_info('GPU:0')['peak'] / 2**20 - held
    for _ in range(3):
        del values
        values = assembler.jacobian_values(U)
    del values
    after     = info.get_memory_info('GPU:0')['current'] / 2**20
    print('MiB: matrix entries {:.0f}, element entries {:.0f}, held {:.0f}, after three more {:.0f}, peak {:.0f}'.format(
        entries, elements, held, after, peak))
    # the permutation of the entries (half of their size) and what does not
    # depend on the mesh; nothing is added by an assembly
    assert held < 0.6 * entries + batch_mb
    assert after < held + 1.0
    assert peak < 2.5 * entries + 2.0 * batch_mb
