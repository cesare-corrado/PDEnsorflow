#!/usr/bin/env python
"""
    Tier-1 unit test for gpuSolve.physics.mechanics.

    Copyright 2022-2023 Cesare Corrado (c.corrado@imperial.ac.uk)
"""
import os
os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '2')

import numpy as np
import scipy.sparse.linalg as spla
import tensorflow as tf
import pytest

from nonlinear_helpers import cube_mesh, newton_order, scipy_jacobian
from gpuSolve.entities.functionspace import FunctionSpace
from gpuSolve.matrices.nonlinearAssembler import NonlinearAssembler
from gpuSolve.matrices.referenceElement import quadrature, shape_functions
from gpuSolve.physics.mechanics import Guccione, HolzapfelOgden, HyperelasticForm, MooneyRivlin, NeoHooke, PressureLoad


def _material(name: str, nelem: int):
    if name == 'guccione':
        fibres = np.random.default_rng(7).standard_normal((nelem, 3))
        return(Guccione({'c': 2.0, 'bf': 8.0, 'bt': 2.0, 'bfs': 4.0, 'fibres': fibres}))
    if name.startswith('holzapfel'):
        fibres, sheets = np.random.default_rng(7).standard_normal((2, nelem, 3))
        return(HolzapfelOgden({'fibres': fibres, 'sheets': sheets, 'switch': 20.0 if name == 'holzapfel' else None}))
    return({'neohooke': NeoHooke({'mu': 3.0}), 'mooney': MooneyRivlin({'c1': 1.2, 'c2': 0.7})}[name])


MATERIALS = ['neohooke', 'mooney', 'guccione', 'holzapfel', 'holzapfel_step']


@pytest.mark.parametrize('name', MATERIALS)
def test_stress_and_tangent_are_the_derivatives_of_the_energy(name):
    """Against automatic differentiation of W(J^(-2/3) C)."""
    nelem = 7
    mat   = _material(name, nelem)
    data  = {k: tf.constant(v) for k, v in mat.element_data().items()}
    F     = tf.constant(np.eye(3) + 0.25 * np.random.default_rng(1).uniform(-1, 1, (nelem, 2, 3, 3)))
    C     = tf.linalg.matmul(F, F, transpose_a=True)
    J     = tf.linalg.det(F)

    def pk2(C):
        with tf.GradientTape() as tape:
            tape.watch(C)
            Cs = 0.5 * (C + tf.linalg.matrix_transpose(C))
            W  = mat.energy(tf.linalg.det(Cs)[..., None, None]**(-1.0 / 3.0) * Cs, data)
            Wv = mat.energy_of_volume(Cs, data)
            W  = W if Wv is None else W + Wv
        return(2.0 * tape.gradient(W, C))
    with tf.GradientTape(persistent=True) as tape:
        tape.watch(C)
        S = pk2(C)
    flat    = 2.0 * tape.batch_jacobian(S, C, experimental_use_pfor=False).numpy()
    tangent = np.einsum('eABqqCD->eqABCD', flat.transpose(0, 2, 3, 1, 4, 5, 6).reshape(nelem, 3, 3, 2, 2, 3, 3))
    _, S2, D = mat.stress(C, J, data, True)
    np.testing.assert_allclose(S2, S, atol=1.0e-11 * np.abs(S).max())
    np.testing.assert_allclose(D, tangent, atol=1.0e-11 * np.abs(tangent).max())
    np.testing.assert_allclose(mat.stress(C, J, data, False)[1], S2, rtol=1.0e-14)


def test_guccione_in_the_fibre_frame():
    """Q against its definition with the components in fibre, sheet, normal axes."""
    rng = np.random.default_rng(2)
    R   = np.linalg.qr(rng.standard_normal((4, 3, 3)))[0]
    mat = Guccione({'c': 2.0, 'bf': 8.0, 'bt': 2.0, 'bfs': 4.0, 'fibres': 3.0 * R[:, :, 0]})
    E   = rng.uniform(-0.2, 0.2, (4, 1, 3, 3))
    E   = 0.5 * (E + np.swapaxes(E, 2, 3))
    L   = np.einsum('eAa,eqAB,eBb->eqab', R, E, R)
    Q   = (8.0 * L[..., 0, 0]**2 + 2.0 * (L[..., 1, 1]**2 + L[..., 2, 2]**2 + 2.0 * L[..., 1, 2]**2)
           + 8.0 * (L[..., 0, 1]**2 + L[..., 0, 2]**2))
    W   = mat.energy(tf.constant(2.0 * E + np.eye(3)), {'fibre': tf.constant(mat.element_data()['fibre'])})
    np.testing.assert_allclose(W, np.exp(Q) - 1.0, rtol=1.0e-12)


def _problem(dim, n, name='neohooke', mixed=False, kappa=50.0, order=2, form=HyperelasticForm, distort=0.03, **kw):
    mesh   = cube_mesh(dim, n, distort=distort)
    spaces = [FunctionSpace(mesh, {'order': order, 'ncomp': dim})]
    if mixed:
        spaces.append(FunctionSpace(mesh, {'order': order - 1}))
    nelem  = spaces[0].vertices().shape[0]
    return(NonlinearAssembler(spaces, form(_material(name, nelem), {'kappa': kappa, 'mixed': mixed}), kw))


@pytest.mark.parametrize('dim', [2, 3])
@pytest.mark.parametrize('name,mixed,kappa', [('neohooke', False, 50.0), ('guccione', False, 50.0),
                                              ('mooney', True, 50.0), ('guccione', True, None)])
def test_jacobian_with_pressure_load(dim, name, mixed, kappa):
    problem = _problem(dim, 2, name, mixed, kappa)
    load    = PressureLoad(5.0)
    problem.add_boundary_form(load, lambda x: x[:, 0] > 1.0 - 1.0e-9)
    rng     = np.random.default_rng(0)
    U, V    = rng.uniform(-1, 1, (2, problem.size(), 1))
    U[:problem.offsets()[1]] *= 0.01
    JV      = scipy_jacobian(problem, U) @ V
    h       = 1.0e-6
    diff    = (problem.residual(U + h * V).numpy() - problem.residual(U - h * V).numpy()) / (2.0 * h)
    assert np.abs(JV - diff).max() < 1.0e-6 * np.abs(diff).max()
    if not mixed or kappa is not None:
        load.set_load(0.0)
        A = scipy_jacobian(problem, U)
        assert np.abs(A - A.T).max() < 1.0e-11 * np.abs(A).max()


@pytest.mark.parametrize('mixed', [False, True], ids=['one_field', 'mixed'])
def test_logarithmic_volume_law(mixed):
    """Jacobian with the orthotropic material, which has an energy of C itself."""
    mesh    = cube_mesh(3, 2, distort=0.03)
    spaces  = [FunctionSpace(mesh, {'order': 2, 'ncomp': 3})] + ([FunctionSpace(mesh, {'order': 1})] if mixed else [])
    problem = NonlinearAssembler(spaces, HyperelasticForm(_material('holzapfel', mesh.Fibres().shape[0]),
                                                          {'kappa': 50.0, 'mixed': mixed, 'volume_law': 'logarithmic'}))
    U, V    = np.random.default_rng(0).uniform(-1, 1, (2, problem.size(), 1))
    U[:problem.offsets()[1]] *= 0.01
    h       = 1.0e-6
    diff    = (problem.residual(U + h * V).numpy() - problem.residual(U - h * V).numpy()) / (2.0 * h)
    assert np.abs(scipy_jacobian(problem, U) @ V - diff).max() < 1.0e-6 * np.abs(diff).max()


def _newton(problem, U, toll=1.0e-11):
    norms = []
    for _ in range(15):
        R = problem.residual(U).numpy()
        norms.append(np.linalg.norm(R))
        if norms[-1] < toll * max(1.0, norms[0]):
            return(U, norms)
        U = U - spla.spsolve(scipy_jacobian(problem, U).tocsc(), R)[:, None]
    raise AssertionError(norms)


@pytest.mark.parametrize('mixed', [False, True], ids=['one_field', 'mixed'])
def test_a_rigid_rotation_has_no_stress(mixed):
    problem = _problem(3, 2, 'mooney', mixed)
    x       = problem.spaces()[0].coordinates()
    R       = np.linalg.qr(np.random.default_rng(3).standard_normal((3, 3)))[0]
    R      *= np.sign(np.linalg.det(R))
    U       = np.zeros((problem.size(), 1))
    U[:problem.offsets()[1], 0] = (x @ R.T - x + 0.3).ravel()
    assert np.abs(problem.residual(U)).max() < 1.0e-12


@pytest.mark.parametrize('law', ['quadratic', 'logarithmic'])
@pytest.mark.parametrize('mixed', [False, True], ids=['one_field', 'mixed'])
def test_stretch_of_a_block_under_pressure(mixed, law):
    """Incompressible-like neo-Hooke block pushed on x=1, free to expand: the
    stretches solve two scalar equations (closed form), and a homogeneous
    deformation is in the finite element space."""
    mu, kappa, pressure = 3.0, 50.0, 1.5
    problem = _problem(3, 2, 'neohooke', mixed, kappa)
    problem.Form()._volume_law = law
    space   = problem.spaces()[0]
    problem.add_boundary_form(PressureLoad(pressure), lambda x: x[:, 0] > 1.0 - 1.0e-9)
    problem.set_fixed_dofs(np.concatenate([space.dofs(space.boundary_nodes(lambda x, i=i: x[:, i] < 1.0e-9), i)
                                           for i in range(3)]))
    U, _    = _newton(problem, np.zeros((problem.size(), 1)))
    stretch = 1.0 + U[:problem.offsets()[1]].reshape(-1, 3)
    corner  = np.argmin(np.abs(space.coordinates() - 1.0).sum(axis=1))
    a, b, c = stretch[corner]
    assert abs(b - c) < 1.0e-10 and a < 0.9
    J       = a * b * b
    dev     = mu * J**(-5.0 / 3.0)
    mean    = (a * a + 2.0 * b * b) / 3.0
    volume  = kappa * (J - 1.0 if law == 'quadratic' else 0.5 * (J - 1.0 / J))
    # Cauchy stress: -pressure along x, 0 on the sides
    assert abs(dev * (a * a - mean) + volume + pressure) < 1.0e-9
    assert abs(dev * (b * b - mean) + volume) < 1.0e-9
    if mixed:
        np.testing.assert_allclose(U[problem.offsets()[1]:], volume, atol=1.0e-9)


class _Manufactured(HyperelasticForm):
    """Body force that makes u = A sin(k . x + phase) the solution: b = -Div P,
    from automatic differentiation of the energy."""
    AMP = np.array([0.05, -0.04, 0.03])
    K   = np.array([[2.0, 1.0, 0.5], [1.0, 2.5, 1.0], [0.5, 1.0, 2.0]])

    @classmethod
    def exact(cls, x, dim):
        return(cls.AMP[:dim] * tf.sin(tf.einsum('...J,iJ->...i', x, tf.constant(cls.K[:dim, :dim])) + 0.3))

    def stress_at(self, x, dim):
        with tf.GradientTape() as tape:
            tape.watch(x)
            u = self.exact(x, dim)
        F = tf.pad(tape.batch_jacobian(u, x), [[0, 0], [0, 3 - dim], [0, 3 - dim]]) + tf.eye(3, dtype=x.dtype)
        with tf.GradientTape() as tape:
            tape.watch(F)
            J = tf.linalg.det(F)
            C = tf.linalg.matmul(F, F, transpose_a=True)
            W = (self._Material.energy((J**(-2.0 / 3.0))[:, None, None] * C, {})
                 + 0.5 * self._kappa * (J - 1.0)**2)
        return(tape.gradient(W, F)[:, :dim, :dim], J)

    def body_force(self, x, params):
        dim  = x.shape[-1]
        flat = tf.reshape(x, (-1, dim))
        with tf.GradientTape() as tape:
            tape.watch(flat)
            P = self.stress_at(flat, dim)[0]
        return(tf.reshape(-tf.einsum('niJJ->ni', tape.batch_jacobian(P, flat)), tf.shape(x)))


@pytest.mark.parametrize('dim,sizes,mixed,order', [(2, (6, 12), False, 1), (2, (4, 8), False, 2),
                                                   (2, (4, 8), True, 2), (3, (2, 4), True, 2)])
def test_convergence_to_a_manufactured_solution(dim, sizes, mixed, order):
    """Displacement error h^(order+1), pressure error h^2, quadratic Newton."""
    err, errp = [], []
    for n in sizes:
        problem = _problem(dim, n, 'neohooke', mixed, 20.0, order, _Manufactured, quad_degree=5)
        space   = problem.spaces()[0]
        exact   = _Manufactured.exact(space.coordinates()[:, :dim], dim).numpy()
        fixed   = space.dofs(space.boundary_nodes())
        problem.set_fixed_dofs(fixed)
        U       = np.zeros((problem.size(), 1))
        # a smooth bump added to the solution: with a displacement that jumps near
        # the boundary the full Newton steps used here turn elements inside out
        x       = space.coordinates()[:, :dim]
        bump    = 0.03 * np.prod(np.sin(np.pi * x), axis=1, keepdims=True)
        U[:problem.offsets()[1], 0] = (exact + bump).ravel()
        U[fixed, 0] = exact.ravel()[fixed]
        U, norms = _newton(problem, U)
        assert newton_order(norms) > 1.7, norms
        x, _    = quadrature(space.elemtype(), 5)
        N, _    = shape_functions(space.elemtype(), order, x)
        Nv, _   = shape_functions(space.elemtype(), 1, x)
        xq      = np.einsum('qa,eaJ->eqJ', Nv, space.coordinates()[space.vertices()][:, :, :dim])
        uq      = np.einsum('qa,eai->eqi', N, U[:problem.offsets()[1]].reshape(-1, dim)[space.element_nodes()])
        dx      = np.asarray(problem._groups[0]['arrays']['wdx'])
        err.append(np.sqrt(np.sum(dx[..., None] * (uq - _Manufactured.exact(xq, dim).numpy())**2)))
        if mixed:
            _, J = problem.Form().stress_at(tf.constant(xq.reshape(-1, dim)), dim)
            p    = np.einsum('qa,ea->eq', Nv, U[problem.offsets()[1]:, 0][space.vertices()])
            errp.append(np.sqrt(np.sum(dx * (p - 20.0 * (J.numpy().reshape(p.shape) - 1.0))**2)))
    rate = np.log2(err[0] / err[1])
    print('dim {} order {} mixed {}: u {} rate {:.2f}'.format(dim, order, mixed, err, rate),
          'p {} rate {:.2f}'.format(errp, np.log2(errp[0] / errp[1])) if mixed else '')
    assert rate > order + 1 - 0.35
    if mixed:
        assert np.log2(errp[0] / errp[1]) > 1.7


def test_an_inverted_element_is_not_finite():
    """The line search relies on it."""
    problem = _problem(2, 2)
    x       = problem.spaces()[0].coordinates()[:, :2]
    for squeeze in (-1.0, -2.0):
        assert not np.isfinite(float(tf.norm(problem.residual((squeeze * x * [1.0, 0.0]).reshape(-1, 1)))))


def test_configuration_errors():
    with pytest.raises(ValueError, match='mixed'):
        HyperelasticForm(NeoHooke(), {'kappa': None})
    with pytest.raises(ValueError, match='fibre'):
        Guccione()
