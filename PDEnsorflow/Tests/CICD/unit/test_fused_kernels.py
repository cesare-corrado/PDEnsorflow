#!/usr/bin/env python
"""
    Tier-1 unit test for smallContraction and the fused kernels of NonlinearAssembler:
    the broadcast products against tf.einsum and tf.linalg.matmul, and the residual
    and the Jacobian of the mechanics with and without XLA.

    Copyright 2022-2023 Cesare Corrado (c.corrado@imperial.ac.uk)
"""
import os
os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '2')

import numpy as np
import tensorflow as tf
import pytest

from nonlinear_helpers import cube_mesh
from gpuSolve.entities.functionspace import FunctionSpace
from gpuSolve.matrices.nonlinearAssembler import NonlinearAssembler
from gpuSolve.matrices.smallContraction import broadcast_products, broadcasting, contract, small_matmul
from gpuSolve.physics import ElasticitySolver
from gpuSolve.physics.mechanics import (ActiveStress, Guccione, HyperelasticForm, NeoHooke, PrescribedTension,
                                       PressureLoad, RegionMaterial, TissueSupport)

# every product of the element kernels of the mechanics, with the shapes of a batch of
# 5 elements, 2 quadrature points, 4 nodes and 3 directions
SPECS = {'eqAB,eqAB->eq': [(5, 2, 3, 3), (5, 2, 3, 3)],
         'eqAB,eqCD->eqABCD': [(5, 2, 3, 3), (5, 2, 3, 3)],
         'eqABCD,eqCD->eqAB': [(5, 2, 3, 3, 3, 3), (5, 2, 3, 3)],
         'eqAC,eqBD->eqABCD': [(5, 2, 3, 3), (5, 2, 3, 3)],
         '...A,...AB,...B->...': [(5, 2, 3), (5, 2, 3, 3), (5, 2, 3)],
         'eqA,eqB->eqAB': [(5, 2, 3), (5, 2, 3)],
         'AC,BD->ABCD': [(3, 3), (3, 3)],
         'eqAC,BD->eqABCD': [(5, 2, 3, 3), (3, 3)],
         'ik,JL,eJ->eikL': [(3, 3), (3, 3), (5, 3)],
         'eqikL,eqkL->eqi': [(5, 2, 3, 3, 3), (5, 2, 3, 3)],
         'JLM,eJ->eLM': [(3, 3, 3), (5, 3)],
         'ikm,eLM,eqmM->eqikL': [(3, 3, 3), (5, 3, 3), (5, 2, 3, 3)],
         'eq,eqi,qa->eai': [(5, 2), (5, 2, 3), (2, 4)],
         'eqiJ,eqaJ->eai': [(5, 2, 3, 3), (5, 2, 4, 3)],
         'eqik,qb->eqibk': [(5, 2, 3, 3), (2, 4)],
         'eqikL,eqbL->eqibk': [(5, 2, 3, 3, 3), (5, 2, 4, 3)],
         'eqiJk,qb->eqiJbk': [(5, 2, 3, 3, 3), (2, 4)],
         'eqiJkL,eqbL->eqiJbk': [(5, 2, 3, 3, 3, 3), (5, 2, 4, 3)],
         'eqibk,qa->eaibk': [(5, 2, 3, 4, 3), (2, 4)],
         'eqiJbk,eqaJ->eaibk': [(5, 2, 3, 3, 4, 3), (5, 2, 4, 3)],
         'eqiM,eqMJNL,eqkN->eqiJkL': [(5, 2, 3, 3), (5, 2, 3, 3, 3, 3), (5, 2, 3, 3)],
         'qad,edJ->eqaJ': [(2, 4, 3), (5, 3, 3)],
         'qa,eai->eqi': [(2, 4), (5, 4, 3)],
         'eqaJ,eai->eqiJ': [(5, 2, 4, 3), (5, 4, 3)],
         'qa,eaJ->eqJ': [(2, 4), (5, 4, 3)]}


@pytest.mark.parametrize('spec', sorted(SPECS))
def test_broadcast_products_equal_einsum(spec):
    """The broadcast form gives tf.einsum to rounding; the default form is tf.einsum."""
    rng = np.random.default_rng(1)
    ops = [tf.constant(rng.standard_normal(shape)) for shape in SPECS[spec]]
    ref = tf.einsum(spec, *ops).numpy()
    assert np.array_equal(contract(spec, *ops).numpy(), ref)
    with broadcast_products(True):
        new = contract(spec, *ops).numpy()
    assert new.shape == ref.shape
    assert np.abs(new - ref).max() <= 1.0e-14 * max(1.0, np.abs(ref).max())


@pytest.mark.parametrize('transpose_a,transpose_b', [(False, False), (True, False), (False, True), (True, True)])
def test_small_matmul(transpose_a, transpose_b):
    a, b = tf.constant(np.random.default_rng(2).standard_normal((2, 5, 2, 3, 3)))
    ref  = tf.linalg.matmul(a, b, transpose_a=transpose_a, transpose_b=transpose_b).numpy()
    assert np.array_equal(small_matmul(a, b, transpose_a, transpose_b).numpy(), ref)
    with broadcast_products(True):
        new = small_matmul(a, b, transpose_a, transpose_b).numpy()
    assert np.abs(new - ref).max() < 1.0e-14


def test_the_context_restores_the_form():
    assert not broadcasting()
    with broadcast_products(True):
        assert broadcasting()
        with broadcast_products(False):
            assert not broadcasting()
        assert broadcasting()
    with pytest.raises(RuntimeError):
        with broadcast_products(True):
            raise RuntimeError('inside')
    assert not broadcasting()
    # what tf.einsum does itself: a trace, and a single operand
    x = tf.constant(np.random.default_rng(3).standard_normal((4, 3, 3)))
    with broadcast_products(True):
        assert np.array_equal(contract('eii->e', x).numpy(), tf.einsum('eii->e', x).numpy())
        assert np.array_equal(contract('eij->eji', x).numpy(), tf.einsum('eij->eji', x).numpy())


def _assembler(fused: bool, mixed: bool):
    """The heart's terms on a distorted cube: two materials by region, a tension along
    fibres, inertia and viscosity, a pressure and a support on two sides."""
    mesh   = cube_mesh(3, 2, distort=0.04)
    nelem  = mesh.Elems()['Tetras'].shape[0]
    rng    = np.random.default_rng(7)
    order  = 2 if mixed else 1
    spaces = [FunctionSpace(mesh, {'order': order, 'ncomp': 3})] + ([FunctionSpace(mesh, {'order': 1})] if mixed else [])
    guccione = Guccione({'c': rng.uniform(1.0, 3.0, nelem), 'bf': 8.0, 'bt': 2.0, 'bfs': 4.0,
                         'fibres': rng.standard_normal((nelem, 3))})
    material = RegionMaterial({'materials': [guccione, NeoHooke({'mu': 3.0})], 'index': np.arange(nelem) % 2})
    form     = HyperelasticForm(material, {'kappa': 50.0, 'mixed': mixed, 'volume_law': 'logarithmic',
                                           'rho': 1.3, 'viscosity': 0.7})
    form.set_rates(5.0, 40.0)
    form.set_active_stress(ActiveStress(PrescribedTension(4.0, nelem), {'fibres': rng.standard_normal((nelem, 3))}))
    tissue   = TissueSupport({'stiffness': 1.1, 'damping': 0.2, 'normal_stiffness': 3.0, 'normal_damping': 0.4})
    tissue.set_rate(5.0)
    problem  = NonlinearAssembler(spaces, form, {'fused_kernels': fused})
    problem.add_boundary_form(PressureLoad(1.5), lambda x: x[:, 0] > 1.0 - 1.0e-9)
    problem.add_boundary_form(tissue, lambda x: x[:, 1] < 1.0e-9)
    U, v0, a0 = np.random.default_rng(0).standard_normal((3, problem.size(), 1))
    problem.set_old_states([v0, a0])
    return(problem, 0.02 * U)


@pytest.mark.parametrize('mixed', [False, True])
def test_fused_kernels_give_the_same_residual_and_jacobian(mixed):
    plain, U = _assembler(False, mixed)
    fused, _ = _assembler(True, mixed)
    assert fused.fused_kernels() and not plain.fused_kernels()
    R0, R1   = plain.residual(U).numpy(), fused.residual(U).numpy()
    J0, J1   = plain.jacobian_values(U).numpy(), fused.jacobian_values(U).numpy()
    assert np.abs(R1 - R0).max() <= 1.0e-12 * np.abs(R0).max()
    assert np.abs(J1 - J0).max() <= 1.0e-12 * np.abs(J0).max()
    # the other form can be chosen between two assemblies (to rounding: on a GPU the
    # sum at the nodes adds in no fixed order, so two calls may differ in the last bit)
    fused.set_fused_kernels(False)
    assert not fused.fused_kernels()
    assert np.abs(fused.residual(U).numpy() - R0).max() <= 1.0e-14 * np.abs(R0).max()


def test_the_solver_passes_the_choice_on():
    """A cube under a prescribed tension shortens the same with fused kernels."""
    out = []
    for fused in (False, True):
        mesh   = cube_mesh(3, 1)
        solver = ElasticitySolver({'kappa': None, 'preconditioner': 'lu', 'toll': 1.0e-9, 'toll_rel': 0.0,
                                   'fused_kernels': fused})
        solver.set_mesh(mesh)
        solver.set_material(NeoHooke({'mu': 10.0}))
        for i in range(3):
            solver.impose(lambda x, i=i: x[:, i] < 1.0e-9, 0.0, i)
        solver.set_active_stress(ActiveStress(PrescribedTension(2.0, mesh.Elems()['Tetras'].shape[0]),
                                              {'fibres': mesh.Fibres()}))
        assert solver.solve(1.0)
        assert solver._Assembler.fused_kernels() == fused
        out.append(solver.displacement())
    assert np.abs(out[1] - out[0]).max() < 1.0e-10 * np.abs(out[0]).max()


@pytest.mark.parametrize('fused', [False, True])
def test_element_arrays_on_the_device(fused):
    """With the element arrays kept on the device (several batches per group): the same
    residual and Jacobian, also after the tension changes; update_element_data sends
    again only the element data whose values changed."""
    plain, U = _assembler(fused, False)
    kept, _  = _assembler(fused, False)
    for problem in (plain, kept):
        for group in problem._groups:
            group['batch'] = 7
    kept.set_device_arrays(True)
    assert kept.device_arrays() and not plain.device_arrays()
    for step in range(2):
        R0, R1 = plain.residual(U).numpy(), kept.residual(U).numpy()
        J0, J1 = plain.jacobian_values(U).numpy(), kept.jacobian_values(U).numpy()
        assert np.abs(R1 - R0).max() <= 1.0e-14 * np.abs(R0).max()
        assert np.abs(J1 - J0).max() <= 1.0e-14 * np.abs(J0).max()
        assert len(kept._device_batches[0]) > 1
        # the places of the local matrices are sent once as well
        assert len(kept._device_slots) >= len(kept._device_batches[0]) and plain._device_slots == {}
        before = {name: (id(value), kept._groups[0]['arrays']['data'][name].copy())
                  for name, value in kept._device_batches[0][0][0]['data'].items()}
        for problem in (plain, kept):
            problem.Form().Active().Tension().set_tension(4.0 + 3.0 * (step + 1))
            problem.update_element_data()
        after   = kept._device_batches[0][0][0]['data']
        sent    = {name for name in before if id(after[name]) != before[name][0]}
        changed = {name for name in before if not np.array_equal(kept._groups[0]['arrays']['data'][name], before[name][1])}
        print(step, 'sent again', sorted(sent))
        assert len(changed) > 0 and sent == changed
    kept.set_device_arrays(False)
    assert kept._device_batches == {}
    assert np.abs(kept.residual(U).numpy() - plain.residual(U).numpy()).max() <= 1.0e-14 * np.abs(R0).max()


@pytest.mark.parametrize('fused', [False, True])
def test_traced_evaluate(fused):
    """evaluate(traced=True) gives the eager values to rounding, in several batches; the
    same function is traced once per batch shape, not at every call."""
    problem, U = _assembler(fused, False)
    problem.set_device_arrays(True)
    problem._groups[0]['batch'] = 7
    stretch = lambda fields, data: problem.Form().stretch(fields[0][1], data)
    eager   = problem.evaluate(stretch, U)
    traced  = problem.evaluate(stretch, U, traced=True)
    assert traced.shape == eager.shape
    np.testing.assert_allclose(traced, eager, rtol=1.0e-13)
    count = problem._traced_functions[(stretch, fused)].experimental_get_tracing_count()
    np.testing.assert_allclose(problem.evaluate(stretch, 1.1 * U, traced=True), problem.evaluate(stretch, 1.1 * U), rtol=1.0e-13)
    assert problem._traced_functions[(stretch, fused)].experimental_get_tracing_count() == count <= 2


@pytest.mark.parametrize('fused', [False, True])
def test_each_group_is_traced_once_per_batch_shape(fused):
    """Each group has its own traced function: at most two traces (the full batches and
    the last one), none at the next assemblies, and TensorFlow does not warn of
    retracing (it counts the traces of all the functions with the same Python code
    together, so the groups must not share theirs)."""
    import logging
    warnings = []
    handler  = logging.Handler()
    handler.emit = lambda record: warnings.append(record.getMessage())
    tf.get_logger().addHandler(handler)
    problem, U = _assembler(fused, False)
    problem.set_device_arrays(True)
    for group in problem._groups:
        group['batch'] = 7
    try:
        problem.residual(U)
        problem.jacobian_values(U)
    finally:
        tf.get_logger().removeHandler(handler)
    assert not [w for w in warnings if 'retracing' in w]
    counts = {key: f.experimental_get_tracing_count() for key, f in problem._batch_functions.items()}
    assert len(counts) == 2 * len(problem._groups) and len(problem._groups) >= 3
    assert all(1 <= count <= 2 for count in counts.values())
    for _ in range(2):
        problem.residual(1.1 * U)
        problem.jacobian_values(1.1 * U)
    assert {key: f.experimental_get_tracing_count() for key, f in problem._batch_functions.items()} == counts
