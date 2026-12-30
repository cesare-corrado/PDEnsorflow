#!/usr/bin/env python
"""
    Tier-1 unit test for ElasticitySolver, NavierStokesSolver and for the block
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
from gpuSolve.physics import ElasticitySolver, NavierStokesSolver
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


def _cavity(n, mu, dim=2, **config):
    solver = NavierStokesSolver({'mu': mu, 'toll': 1.0e-9, 'toll_rel': 0.0, **config})
    solver.set_mesh(box_mesh((n,) * dim))
    solver.impose(None)
    solver.impose(lambda x: x[:, dim - 1] > 1.0 - 1.0e-9, (1.0,) + (0.0,) * (dim - 1))
    return(solver)


def test_cavity_iterations_do_not_grow_with_the_mesh():
    """Steady flow: an enclosed domain, the pressure is set at one inner node."""
    count, flow = {}, {}
    for precond in ('lu', 'amg'):
        for n in (8, 16):
            solver = _cavity(n, 0.05, preconditioner=precond)
            assert solver.solve_steady()
            count[(precond, n)] = max(solver.NonlinearSolver().linear_history())
            flow[(precond, n)]  = solver.velocity()
        assert solver.pressure()[solver._pinned[0]] == 0.0 and solver._open_nodes.shape[0] == 0
        np.testing.assert_allclose(solver.Assembler().integrate(lambda f: tf.linalg.trace(f[0][1]), solver.U()), 0.0, atol=1.0e-12)
    print('linear iterations', count)
    np.testing.assert_allclose(flow[('amg', 16)], flow[('lu', 16)], atol=1.0e-5)
    for precond in ('lu', 'amg'):
        assert count[(precond, 16)] <= 1.35 * count[(precond, 8)] + 2 and count[(precond, 16)] <= 45


@pytest.mark.parametrize('precond', ['lu', 'amg', 'direct'])
def test_channel_with_an_open_end(precond):
    """Poiseuille flow from rest to the steady state in one solve; no pressure is fixed."""
    solver = NavierStokesSolver({'mu': 0.1, 'rho': 2.0, 'symmetric_stress': False, 'preconditioner': precond, 'toll': 1.0e-10, 'toll_rel': 0.0})
    solver.set_mesh(box_mesh((8, 4), (2.0, 1.0)))
    solver.impose(_left, lambda x, t: np.stack([x[:, 1] * (1.0 - x[:, 1]), 0.0 * x[:, 1]], axis=1))
    solver.impose(lambda x: np.minimum(x[:, 1], 1.0 - x[:, 1]) < 1.0e-9)
    assert solver.solve_steady()
    x      = solver.space().coordinates()
    np.testing.assert_allclose(solver.velocity(), np.stack([x[:, 1] * (1.0 - x[:, 1]), 0.0 * x[:, 1]], axis=1), atol=1.0e-8)
    np.testing.assert_allclose(solver.pressure(), 0.2 * (2.0 - solver.Domain().Pts()[:, 0]), atol=1.0e-7)
    np.testing.assert_allclose(solver.Domain().Pts()[solver._open_nodes, 0], 2.0)
    assert solver._pinned.shape[0] == 0
    # force of the wall on the fluid: minus 2 walls * 2 long * mu du/dy = 0.1
    force  = solver.reaction(lambda x: np.logical_and(np.minimum(x[:, 1], 1.0 - x[:, 1]) < 1.0e-9, x[:, 0] > 0.0))
    assert force[0] < 0.0
    # balance of the whole domain: walls + inlet = momentum flux through the ends (equal) = 0
    np.testing.assert_allclose(solver.reaction(None), 2.0 * (0.0 * force), atol=1.0e-6)
    print(precond, solver.NonlinearSolver().linear_history(), force)
    assert max(solver.NonlinearSolver().linear_history()) <= 45


def test_direct_solver_on_a_closed_cavity():
    """The whole matrix factorised, with the pressure fixed at one point: the same
    flow as with the block preconditioner, and one iteration per linear solve."""
    flow = []
    for precond in ('lu', 'direct'):
        solver = _cavity(8, 0.01, preconditioner=precond)
        assert solver.solve_steady()
        flow.append(solver.velocity())
    assert max(solver.NonlinearSolver().linear_history()) == 1
    np.testing.assert_allclose(flow[1], flow[0], atol=1.0e-7)


def test_inflow_past_a_step():
    """The fluid enters, separates behind a step and leaves: the pressure operator
    of the preconditioner is singular here without its inflow term."""
    solver = NavierStokesSolver({'mu': 0.01, 'preconditioner': 'lu', 'symmetric_stress': False})
    mesh   = box_mesh((24, 8), (3.0, 1.0))
    centre = mesh.Pts()[mesh.Elems()['Trias'][:, :3]].mean(axis=1)
    keep   = np.logical_or(centre[:, 0] > 0.5, centre[:, 1] > 0.5)
    used, new = np.unique(mesh.Elems()['Trias'][keep][:, :3], return_inverse=True)
    mesh._Pts    = mesh.Pts()[used]
    mesh._Elems  = {'Trias': np.hstack([new.reshape(-1, 3), np.ones((keep.sum(), 1), dtype=int)])}
    mesh._Fibres = mesh.Fibres()[keep]
    solver.set_mesh(mesh)
    solver.impose(lambda x: x[:, 0] < 3.0 - 1.0e-9)
    solver.impose(_left, lambda x, t: np.stack([16.0 * (x[:, 1] - 0.5) * (1.0 - x[:, 1]), 0.0 * x[:, 1]], axis=1))
    assert solver.solve_steady()
    print('step', solver.NonlinearSolver().linear_history(), 'smallest velocity', solver.velocity()[:, 0].min())
    assert max(solver.NonlinearSolver().linear_history()) <= 100
    # the recirculation behind the step
    assert solver.velocity()[:, 0].min() < -0.02
    # what enters leaves: int div u = 0
    assert abs(solver.Assembler().integrate(lambda f: tf.linalg.trace(f[0][1]), solver.U())) < 1.0e-8


def test_steady_flow_by_continuation():
    """With few iterations allowed Newton fails at the target viscosity from rest;
    solve_steady goes through larger ones."""
    solver = _cavity(8, 0.004, preconditioner='lu', maxiter=4)
    assert solver.solve_steady()
    assert solver.Form().mu() == 0.004
    assert float(tf.norm(solver.Assembler().residual(solver.U()))) < 1.0e-8


def _vortex(x):
    """Taylor-Green vortex on the unit square; steady for the Euler equations."""
    return(np.stack([np.sin(np.pi * x[:, 0]) * np.cos(np.pi * x[:, 1]), -np.cos(np.pi * x[:, 0]) * np.sin(np.pi * x[:, 1])], axis=1))


@pytest.mark.parametrize('wall', ['component', 'weak'])
def test_euler_vortex_is_steady_and_keeps_its_energy(wall):
    """mu = 0. The exact energy is 1/4. BDF2 dissipates a little and creates
    nothing; the walls are slip walls of the two kinds."""
    solver = NavierStokesSolver({'mu': 0.0, 'graddiv': 0.1, 'dt': 0.02, 'toll': 1.0e-10, 'toll_rel': 0.0, 'preconditioner': 'lu'})
    solver.set_mesh(box_mesh((8, 8)))
    if wall == 'component':
        for i in range(2):
            solver.impose(lambda x, i=i: np.minimum(x[:, i], 1.0 - x[:, i]) < 1.0e-9, 0.0, i)
    else:
        solver.add_slip_wall(None, 10.0)
    solver.set_initial_condition(_vortex)
    energy = [solver.kinetic_energy()]
    for _ in range(10):
        assert solver.step()
        energy.append(solver.kinetic_energy())
    assert abs(solver.ctime() - 0.2) < 1.0e-12 and solver._open_nodes.shape[0] == 0
    print(wall, 'energy', energy[0], energy[-1], 'error', np.abs(solver.velocity() - _vortex(solver.space().coordinates())).max())
    assert abs(energy[0] - 0.25) < 1.0e-3
    assert abs(energy[-1] - energy[0]) < 2.0e-3 and max(energy) < energy[0] * (1.0 + 1.0e-4)
    assert np.abs(solver.velocity() - _vortex(solver.space().coordinates())).max() < 0.03


def test_viscous_decay_of_the_vortex():
    """Slip walls: the Taylor-Green vortex decays as exp(-2 pi^2 nu t)."""
    solver = NavierStokesSolver({'mu': 0.05, 'dt': 0.02, 'toll': 1.0e-9, 'toll_rel': 0.0})
    solver.set_mesh(box_mesh((8, 8)))
    for i in range(2):
        solver.impose(lambda x, i=i: np.minimum(x[:, i], 1.0 - x[:, i]) < 1.0e-9, 0.0, i)
    solver.set_initial_condition(_vortex)
    start  = solver.kinetic_energy()
    for _ in range(10):
        assert solver.step()
    ratio  = solver.kinetic_energy() / start
    print('energy ratio', ratio, 'exact', np.exp(-4.0 * np.pi**2 * 0.05 * 0.2), solver.NonlinearSolver().linear_history())
    assert abs(ratio - np.exp(-4.0 * np.pi**2 * 0.05 * 0.2)) < 0.01


def test_default_preconditioner_where_convection_dominates():
    """A channel at mu = 0.01 on 16 x 8 cells, from the stream: a mesh Peclet number of about
    3 in the velocity block. With the Chebyshev smoother in its multigrid GMRES stalled and
    the step failed; with the Jacobi one it takes about 35 iterations per solve."""
    solver = NavierStokesSolver({'mu': 0.01, 'dt': 0.05, 'linear_toll': 1.0e-6})
    solver.set_mesh(box_mesh((16, 8), (2.0, 1.0)))

    def stream(x, t=0.0):
        return(np.stack([4.0 * x[:, 1] * (1.0 - x[:, 1]), 0.0 * x[:, 1]], axis=1))
    solver.impose(lambda x: x[:, 0] < 1.0e-9, stream)
    solver.impose(lambda x: np.minimum(x[:, 1], 1.0 - x[:, 1]) < 1.0e-9)
    solver.finalize_for_run()
    solver.set_initial_condition(stream)
    for _ in range(2):
        assert solver.step()
        history = solver.NonlinearSolver().linear_history()
        print('linear iterations', history)
        assert max(history) < 80


def test_conditions_per_component_in_time_wrong_arguments_and_not_finite():
    """A function of time giving one value per component was refused (the inflow was
    dropped). A function of x only (TypeError) or an empty node array stayed and made
    every set-up fail. A NaN left its unknown at the start of Newton, with no error."""
    from gpuSolve.physics import PressureCorrectionSolver
    left  = lambda x: x[:, 0] < 1.0e-9
    walls = lambda x: np.minimum(x[:, 1], 1.0 - x[:, 1]) < 1.0e-9
    for kind in (NavierStokesSolver, PressureCorrectionSolver):
        solver = kind({'mu': 0.5, 'dt': 0.05})
        solver.set_mesh(box_mesh((6, 3), (2.0, 1.0)))
        solver.impose(walls)
        with pytest.raises(ValueError, match='selects no node'):
            solver.impose(np.zeros(0, dtype=np.int64))
        solver.impose(left, lambda x: np.stack([x[:, 1], 0.0 * x[:, 1]], axis=1))
        with pytest.raises(TypeError):
            solver.step()
        solver.impose(left, lambda x, t: np.stack([np.where(x[:, 1] > 0.99, np.nan, 1.0), 0.0 * x[:, 1]], axis=1))
        with pytest.raises(ValueError, match='not finite'):
            solver.step()
        solver.impose(left, lambda x, t: (1.0 + t, 0.0))
        assert solver.step()
        on = solver.space().coordinates()[:, 0] < 1.0e-9
        inflow = solver.velocity()[on & ~walls(solver.space().coordinates())]
        assert inflow.shape[0] > 0
        np.testing.assert_allclose(inflow, np.tile([1.05, 0.0], (inflow.shape[0], 1)), rtol=0.0, atol=1.0e-12)


def test_one_value_per_component_on_as_many_nodes_and_a_moved_mesh():
    """With as many nodes as components, one value per component went to the nodes. After
    set_Pts and set_mesh of the same object, the pressure space kept the old nodes."""
    from gpuSolve.physics import PressureCorrectionSolver
    for kind in (NavierStokesSolver, PressureCorrectionSolver):
        mesh   = box_mesh((3, 3))
        solver = kind({'mu': 0.5, 'dt': 0.05})
        solver.set_mesh(mesh)
        for value in ((1.0, 2.0), lambda x, t: np.array([1.0, 2.0])):
            np.testing.assert_array_equal(solver._condition_values(value, np.array([[0.0, 1.0], [1.0, 1.0]]), 0.0, 2),
                                          [[1.0, 2.0], [1.0, 2.0]])
        solver.impose(lambda x: x[:, 1] < 1.0e-9)
        assert solver.step()
        mesh.set_Pts(mesh.Pts() * 2.0)
        solver.set_mesh(mesh)
        solver.impose(lambda x: x[:, 1] > 2.0 - 1.0e-9, (1.0, 0.0))
        assert solver.step()
        np.testing.assert_allclose(solver.space().coordinates().max(), 2.0)
        np.testing.assert_allclose(solver.spaces()[1].coordinates().max(), 2.0)

    table = np.array([[1.0, 2.0], [3.0, 4.0]])
    np.testing.assert_array_equal(solver._condition_values(lambda x, t: table, np.array([[0.0, 1.0], [1.0, 1.0]]), 0.0, 2), table)
    with pytest.raises(ValueError, match='a condition of shape'):
        solver._condition_values(lambda x, t: x[:, 0], np.array([[0.0, 1.0], [1.0, 1.0]]), 0.0, 2)


def test_a_table_of_its_own_nodes():
    """With as many nodes as components, a function that indexes a table of n rows raised
    in the probe on n+1 nodes, and the condition was dropped."""
    solver = NavierStokesSolver({'mu': 0.5, 'dt': 0.05})
    solver.set_mesh(box_mesh((3, 3)))
    table  = np.array([[1.0, 2.0], [3.0, 4.0]])
    np.testing.assert_array_equal(solver._condition_values(lambda x, t: table[np.arange(x.shape[0])],
                                                           np.array([[0.0, 1.0], [1.0, 1.0]]), 0.0, 2), table)


def test_one_value_per_node_of_a_table_of_its_own_nodes_is_refused():
    """With as many nodes as components, a function of a table of its own nodes giving
    one value per node was read as one value per component."""
    solver = NavierStokesSolver({'mu': 0.5, 'dt': 0.05})
    solver.set_mesh(box_mesh((3, 3)))
    table  = np.array([1.0, 2.0])
    with pytest.raises(ValueError, match='a condition of shape'):
        solver._condition_values(lambda x, t: table[np.arange(x.shape[0])], np.array([[0.0, 1.0], [1.0, 1.0]]), 0.0, 2)


def test_the_layout_of_a_fixed_table():
    """With as many nodes as components, a fixed table (ncomp,n) was read as (n,ncomp):
    layout says which one it is."""
    solver = NavierStokesSolver({'mu': 0.5, 'dt': 0.05})
    solver.set_mesh(box_mesh((3, 3)))
    table  = np.array([[1.0, 2.0], [3.0, 4.0]])
    x      = np.array([[0.0, 1.0], [1.0, 1.0]])
    np.testing.assert_array_equal(solver._condition_values(lambda x, t: table, x, 0.0, 2, 'nodes'), table)
    np.testing.assert_array_equal(solver._condition_values(lambda x, t: table, x, 0.0, 2, 'components'), table.T)
    # three nodes: (2,3) per component, (3,2) per node; the other shape is refused
    x3     = np.array([[0.0, 1.0], [0.5, 1.0], [1.0, 1.0]])
    rows   = np.arange(6.0).reshape(2, 3)
    np.testing.assert_array_equal(solver._condition_values(lambda x, t: rows, x3, 0.0, 2, 'components'), rows.T)
    np.testing.assert_array_equal(solver._condition_values(lambda x, t: rows.T, x3, 0.0, 2, 'nodes'), rows.T)
    for layout, wrong in (('nodes', rows), ('components', rows.T), ('nodes', np.array([1.0, 2.0]))):
        with pytest.raises(ValueError, match='a condition of shape'):
            solver._condition_values(lambda x, t, w=wrong: w, x3, 0.0, 2, layout)
    with pytest.raises(ValueError, match='layout'):
        solver.impose(None, 0.0, None, 'rows')
    # through a step: the inflow of the top lid, given per component
    solver.impose(None)
    solver.finalize_for_run()
    lid    = solver.space().coordinates()[:, 1] > 1.0 - 1.0e-9
    solver.impose(np.flatnonzero(lid), lambda x, t: np.stack([np.ones(x.shape[0]), np.zeros(x.shape[0])]), None, 'components')
    assert solver.step()
    np.testing.assert_allclose(solver.velocity()[lid], np.tile([1.0, 0.0], (int(lid.sum()), 1)), rtol=0.0, atol=1.0e-12)
