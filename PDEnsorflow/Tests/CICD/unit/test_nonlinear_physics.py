#!/usr/bin/env python
"""
    Tier-1 unit test for ElasticitySolver and for the block
    preconditioner of their saddle-point matrices.

    Copyright 2022-2023 Cesare Corrado (c.corrado@imperial.ac.uk)
"""
import os
os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '2')

import numpy as np
import scipy.sparse as sp
import tensorflow as tf
import pytest

from nonlinear_helpers import cube_mesh, scipy_jacobian
from gpuSolve.entities.boxmesh import box_mesh
from gpuSolve.entities.functionspace import FunctionSpace
from gpuSolve.linearsolvers import AbstractPrecond, BlockPrecond, GMRES, LUPrecond, MassSchur
from gpuSolve.matrices.nonlinearAssembler import NonlinearAssembler
from gpuSolve.matrices.scalarForm import ScalarForm
from gpuSolve.physics import ElasticitySolver
from gpuSolve.physics.mechanics import Guccione, NeoHooke


class _Exact(AbstractPrecond):
    """The inverse of a given dense matrix."""
    def __init__(self, S):
        self._inverse = tf.constant(np.linalg.inv(S))

    def build_preconditioner(self, I, J, V, msize):
        pass

    def solve_precond_system(self, residual):
        return(tf.linalg.matmul(self._inverse, residual))


def test_block_preconditioner_with_exact_blocks_needs_two_iterations():
    rng     = np.random.default_rng(0)
    A       = np.diag(np.arange(1.0, 13.0)) + 0.2 * rng.standard_normal((12, 12))
    B, C    = rng.standard_normal((12, 5)), rng.standard_normal((5, 12))
    D       = -0.1 * np.eye(5)
    K       = sp.coo_matrix(np.block([[A, B], [C, D]]))
    # entries in any order
    order   = rng.permutation(K.nnz)
    precond = BlockPrecond(12, LUPrecond(), _Exact(D - C @ np.linalg.solve(A, B)))
    precond.build_preconditioner(K.row[order], K.col[order], K.data[order], 17)
    solver  = GMRES({'toll': 0.0, 'toll_rel': 1.0e-9, 'precond': precond})
    solver.set_matrix(tf.sparse.reorder(tf.sparse.SparseTensor(np.stack([K.row, K.col], 1).astype(np.int64), K.data, K.shape)))
    b       = rng.standard_normal((17, 1))
    solver.set_RHS(tf.constant(b))
    solver.set_X0(tf.zeros((17, 1), tf.float64))
    solver.solve()
    assert solver.niters() == 2
    np.testing.assert_allclose(solver.X().numpy(), np.linalg.solve(K.toarray(), b), rtol=1.0e-7)


@pytest.mark.parametrize('dim', [2, 3])
def test_mass_schur(dim):
    space  = FunctionSpace(cube_mesh(dim, 4, distort=0.03), {'order': 1})
    M      = scipy_jacobian(NonlinearAssembler([space], ScalarForm(mass=1.0)), np.zeros((space.size(), 1))).toarray()
    assert abs(M.sum() - 1.0) < 1.0e-12
    d      = np.sqrt(np.diag(M))
    eig    = np.linalg.eigvalsh(M / d[:, None] / d)
    assert eig.min() >= 0.5 - 1.0e-12 and eig.max() <= 0.5 * (dim + 2) + 1.0e-12
    r      = np.random.default_rng(0).standard_normal((space.size(), 1))
    for degree, accuracy in ((4, 0.15), (12, 1.0e-3)):
        schur = MassSchur(space, 2.0, {'degree': degree})
        exact = -0.5 * np.linalg.solve(M, r)
        assert np.linalg.norm(schur.solve_precond_system(tf.constant(r)) - exact) < accuracy * np.linalg.norm(exact)
    schur.set_fixed(np.array([3]))
    assert schur.solve_precond_system(tf.constant(r)).numpy()[3, 0] == r[3, 0]


def _left(x):
    return(x[:, 0] < 1.0e-9)


def _beam(**config):
    mesh   = box_mesh((6, 1, 1), (8.0, 1.0, 1.0))
    solver = ElasticitySolver({'kappa': None, 'toll': 1.0e-9, 'toll_rel': 0.0, **config})
    solver.set_mesh(mesh)
    solver.set_material(Guccione({'c': 2.0, 'bf': 8.0, 'bt': 2.0, 'bfs': 4.0, 'fibres': mesh.Fibres()}))
    solver.impose(_left)
    solver.add_pressure(lambda x: x[:, 2] < 1.0e-9, 0.004)
    return(solver)


def test_beam_with_every_solver():
    """The result does not depend on the preconditioner, on the nonlinear solver
    or on the number of load steps."""
    tips = []
    for config in ({}, {'preconditioner': 'lu', 'load_step': 0.4}, {'nonlinear_solver': 'broyden', 'load_step': 0.25, 'maxiter': 60}):
        solver = _beam(**config)
        assert solver.solve(), config
        assert solver.load() == 1.0
        x      = solver.deformed_points()
        tips.append(x[np.argmax(x[:, 2])])
        u      = solver.displacement()
        assert np.abs(u[solver.space().boundary_nodes(_left)]).max() < 1.0e-15
        # incompressible: the volume of the mesh is kept on average
        assert abs(solver.Assembler().integrate(lambda f: tf.linalg.det(f[0][1] + tf.eye(3, dtype=tf.float64)), solver.U()) - 8.0) < 1.0e-7
        print(config, 'tip', tips[-1], 'load steps', solver.load_history())
    assert tips[0][2] > 2.0
    np.testing.assert_allclose(tips[1], tips[0], atol=1.0e-6)
    np.testing.assert_allclose(tips[2], tips[0], atol=1.0e-6)


@pytest.mark.parametrize('mixed', [True, False])
def test_imposed_displacement(mixed):
    """A block stretched by 60% at once: the displacement imposed on one face is
    carried inside by the first guess. Free sides: the deformation is homogeneous."""
    solver = ElasticitySolver({'kappa': 50.0, 'mixed': mixed, 'toll': 1.0e-9, 'toll_rel': 0.0})
    solver.set_mesh(cube_mesh(3, 2, distort=0.03))
    solver.set_material(NeoHooke({'mu': 3.0}))
    for i in range(3):
        solver.impose(lambda x, i=i: x[:, i] < 1.0e-9, 0.0, i)
    solver.impose(lambda x: x[:, 0] > 1.0 - 1.0e-9, lambda x, t: np.full((x.shape[0], 1), 0.6), 0)
    assert solver.solve() and len(solver.load_history()) == 1
    x, u   = solver.space().coordinates(), solver.displacement()
    np.testing.assert_allclose(u[:, 0], 0.6 * x[:, 0], atol=1.0e-9)
    side   = u[np.argmin(np.abs(x - 1.0).sum(axis=1)), 1]
    assert side < -0.1
    np.testing.assert_allclose(u[:, 1:], side * x[:, 1:], atol=1.0e-9)
    a, b   = 1.6, 1.0 + side
    J      = a * b * b
    sides  = 3.0 * J**(-5.0 / 3.0) * (b * b - (a * a + 2.0 * b * b) / 3.0) + 50.0 * (J - 1.0)
    assert abs(sides) < 1.0e-7


def test_a_load_that_cannot_be_reached_is_reported(capsys):
    """A neo-Hooke block pulled outwards beyond its limit load: the solver keeps
    the last equilibrium."""
    solver = ElasticitySolver({'kappa': None, 'min_load_step': 0.2, 'maxiter': 12})
    solver.set_mesh(box_mesh((2, 2)))
    solver.set_material(NeoHooke({'mu': 1.0}))
    solver.impose(_left)
    solver.add_pressure(lambda x: x[:, 0] > 1.0 - 1.0e-9, -200.0)
    assert not solver.solve()
    assert 'stopped at load' in capsys.readouterr().out
    assert solver.load() < 1.0 and np.all(np.isfinite(solver.U()))
    assert float(tf.norm(solver.Assembler().residual(solver.U()))) < 1.0e-5


def test_configuration_errors():
    with pytest.raises(ValueError, match='no mesh'):
        ElasticitySolver().finalize_for_run()
    solver = ElasticitySolver()
    solver.set_mesh(box_mesh((2, 2)))
    with pytest.raises(ValueError, match='no material'):
        solver.solve()
    solver.set_material(NeoHooke())
    solver.impose(lambda x: x[:, 0] > 7.0)
    with pytest.raises(ValueError, match='selects no node'):
        solver.solve()
