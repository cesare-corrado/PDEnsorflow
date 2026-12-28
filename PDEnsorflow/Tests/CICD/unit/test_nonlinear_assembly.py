#!/usr/bin/env python
"""
    Tier-1 unit test for the nonlinear finite element core: reference elements,
    FunctionSpace, local vectors and matrices, NonlinearAssembler.

    Copyright 2022-2023 Cesare Corrado (c.corrado@imperial.ac.uk)
"""
import os
os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '2')

import itertools
from math import factorial
import numpy as np
import scipy.sparse.linalg as spla
import tensorflow as tf
import pytest

from nonlinear_helpers import TYPES, NonlinearDiffusion, cube_mesh, newton_order, scipy_jacobian
from gpuSolve.entities.functionspace import FunctionSpace
from gpuSolve.matrices.abstractForm import AbstractForm
from gpuSolve.matrices.nonlinearAssembler import NonlinearAssembler
from gpuSolve.matrices.referenceElement import ELEMENT_DIM, nodes_per_element, quadrature, shape_functions


@pytest.mark.parametrize('degree', range(1, 9))
@pytest.mark.parametrize('elemtype', TYPES)
def test_quadrature_is_exact(elemtype, degree):
    """Every monomial up to the degree, against the closed form on a simplex."""
    dim  = ELEMENT_DIM[elemtype]
    x, w = quadrature(elemtype, degree)
    assert np.all(w > 0.0) and np.all(x > 0.0) and np.all(x.sum(axis=1) < 1.0)
    for powers in itertools.product(range(degree + 1), repeat=dim):
        if sum(powers) <= degree:
            exact = factorial(dim) * np.prod([factorial(p) for p in powers]) / factorial(dim + sum(powers))
            assert abs(np.sum(w * np.prod(x**np.array(powers), axis=1)) - exact) < 1.0e-14, powers


@pytest.mark.parametrize('order', [1, 2])
@pytest.mark.parametrize('elemtype', TYPES)
def test_shape_functions(elemtype, order):
    """Value 1 at their own node and 0 at the others, partition of unity, and
    derivatives against finite differences."""
    dim   = ELEMENT_DIM[elemtype]
    space = FunctionSpace(cube_mesh(dim, 1), {'order': order})
    e     = space.element_nodes()[0]
    x     = space.coordinates()[e][:, :dim]
    ref   = np.linalg.solve((x[1:dim + 1] - x[0]).T, (x - x[0]).T).T
    N, _  = shape_functions(elemtype, order, ref)
    np.testing.assert_allclose(N, np.eye(nodes_per_element(elemtype, order)), atol=1.0e-14)
    pts, _ = quadrature(elemtype, 5)
    N, dN  = shape_functions(elemtype, order, pts)
    np.testing.assert_allclose(N.sum(axis=1), 1.0, atol=1.0e-14)
    for d in range(dim):
        h    = 1.0e-6 * np.eye(dim)[d]
        diff = (shape_functions(elemtype, order, pts + h)[0] - shape_functions(elemtype, order, pts - h)[0]) / 2.0e-6
        np.testing.assert_allclose(dN[:, :, d], diff, atol=1.0e-8)


@pytest.mark.parametrize('dim', [1, 2, 3])
def test_function_space_numbering(dim):
    n     = 3
    space = FunctionSpace(cube_mesh(dim, n), {'order': 2, 'ncomp': 2})
    # the nodes of order 2 are the points of the grid twice as fine
    assert space.nnodes() == (2 * n + 1)**dim and space.size() == 2 * space.nnodes()
    key = np.round(space.coordinates()[:, :dim] * 2 * n).astype(int)
    assert np.unique(key, axis=0).shape[0] == space.nnodes()
    assert space.space_dim() == dim
    on_boundary = np.flatnonzero(np.any(np.logical_or(key == 0, key == 2 * n), axis=1))
    np.testing.assert_array_equal(space.boundary_nodes(), on_boundary)
    left = space.boundary_nodes(lambda x: x[:, 0] < 1.0e-9)
    np.testing.assert_array_equal(left, np.flatnonzero(key[:, 0] == 0))
    np.testing.assert_array_equal(space.dofs(left[:2], 1), 2 * left[:2] + 1)
    assert space.facet_owner().shape == (space.boundary_facets().shape[0], 2)


class _Coupled(AbstractForm):
    """A vector field and a scalar field of different order, with every kind of
    term: convection, divergence, data per element, old solution, parameter."""
    def __init__(self, nelem):
        self._w = np.linspace(1.0, 2.0, nelem)

    def element_data(self):
        return({'w': self._w})

    def parameters(self):
        return({'dt': 0.3})

    def residual(self, fields, old, x, data, params):
        (u, du), (p, dp) = fields
        w    = data['w'][:, None, None]
        div  = tf.linalg.trace(du)[..., None]
        conv = tf.einsum('eqiJ,eqJ->eqi', du, u)
        eye  = tf.eye(u.shape[-1], dtype=u.dtype)
        f1   = w[..., None] * du * (1.0 + p[..., None]**2) - p[..., None] * eye
        return({0: ((u - old[0][0][0]) / params['dt'] + conv, f1), 1: (div + p**3, 0.1 * dp)})

    def tangent(self, fields, old, x, data, params):
        (u, du), (p, dp) = fields
        eye  = tf.eye(u.shape[-1], dtype=u.dtype)
        w    = data['w'][:, None, None, None]
        c01  = tf.einsum('ik,eqL->eqikL', eye, u)
        c11  = tf.einsum('eq,ik,JL->eqiJkL', data['w'][:, None] * (1.0 + p[..., 0]**2), eye, eye)
        up   = (2.0 * w * p[..., None] * du - eye)[..., None]
        one  = tf.ones_like(p)
        return({(0, 0): (du + eye / params['dt'], c01, None, c11),
                (0, 1): (None, None, up, None),
                (1, 0): (None, one[..., None, None] * eye[None, None, None], None, None),
                (1, 1): (3.0 * p[..., None]**2, None, None,
                         0.1 * one[..., None, None, None] * eye[None, None, None, :, None, :])})


def _coupled(dim: int, **config) -> NonlinearAssembler:
    mesh   = cube_mesh(dim, 3, distort=0.02)
    spaces = [FunctionSpace(mesh, {'order': 2, 'ncomp': dim}), FunctionSpace(mesh, {'order': 1})]
    nelem  = spaces[0].vertices().shape[0]
    out    = NonlinearAssembler(spaces, _Coupled(nelem), config)
    out.set_old_states([np.random.default_rng(5).standard_normal((out.size(), 1))])
    return(out)


@pytest.mark.parametrize('dim', [2, 3])
@pytest.mark.parametrize('fixed', [False, True], ids=['free', 'fixed'])
def test_jacobian_is_the_derivative_of_the_residual(dim, fixed):
    assembler = _coupled(dim)
    rng       = np.random.default_rng(0)
    U         = rng.standard_normal((assembler.size(), 1))
    V         = rng.standard_normal((assembler.size(), 1))
    if fixed:
        space = assembler.spaces()[0]
        dofs  = space.dofs(space.boundary_nodes(lambda x: x[:, 0] < 1.0e-9))
        assembler.set_fixed_dofs(dofs)
        V[dofs] = 0.0
    JV   = tf.raw_ops.SparseMatrixMatMul(a=assembler.jacobian(U)._matrix, b=tf.constant(V)).numpy()
    h    = 1.0e-6
    diff = (assembler.residual(U + h * V).numpy() - assembler.residual(U - h * V).numpy()) / (2.0 * h)
    assert np.abs(JV - diff).max() < 1.0e-7 * np.abs(diff).max()
    if fixed:
        assert np.abs(assembler.residual(U).numpy()[dofs]).max() == 0.0
        e        = np.zeros_like(V)
        e[dofs]  = 1.0
        A        = tf.raw_ops.SparseMatrixMatMul(a=assembler.jacobian(U)._matrix, b=tf.constant(e)).numpy()
        np.testing.assert_array_equal(A, e)


def test_batches_give_the_same_result():
    whole = _coupled(2)
    parts = _coupled(2, batch=5)
    U     = np.random.default_rng(0).standard_normal((whole.size(), 1))
    np.testing.assert_allclose(parts.residual(U), whole.residual(U), rtol=0.0, atol=1.0e-12)
    np.testing.assert_allclose(parts.jacobian_values(U), whole.jacobian_values(U), rtol=0.0, atol=1.0e-11)
    # the batch that follows from a memory limit
    small = _coupled(2, batch_mb=0.05)
    assert len(list(whole._batches())) == 1 and len(list(small._batches())) > 1
    np.testing.assert_allclose(small.jacobian_values(U), whole.jacobian_values(U), rtol=0.0, atol=1.0e-11)


def test_pattern_is_in_csr_order_without_duplicates():
    assembler = _coupled(2)
    assembler.jacobian_values(np.ones((assembler.size(), 1)))
    I, J      = assembler.pattern()
    assert np.all(np.diff(I * assembler.size() + J) > 0)


@pytest.mark.parametrize('dim,sizes', [(1, (16, 32)), (2, (8, 16)), (3, (4, 8))])
@pytest.mark.parametrize('order', [1, 2])
def test_convergence_to_a_manufactured_solution(dim, sizes, order):
    """Nonlinear diffusion: the error in L2 decreases as h^(order+1), and Newton
    converges quadratically. The linear systems are solved directly by SciPy."""
    errors = []
    for n in sizes:
        space     = FunctionSpace(cube_mesh(dim, n, distort=0.03), {'order': order})
        assembler = NonlinearAssembler([space], NonlinearDiffusion(), {'quad_degree': 5})
        exact     = np.sin(space.coordinates() @ np.array([1.0, 2.0, 3.0]) )[:, None]
        nodes     = space.boundary_nodes()
        assembler.set_fixed_dofs(nodes)
        U         = np.zeros_like(exact)
        U[nodes]  = exact[nodes]
        norms     = []
        for _ in range(12):
            R = assembler.residual(U).numpy()
            norms.append(np.linalg.norm(R))
            if norms[-1] < 1.0e-12:
                break
            U = U - spla.spsolve(scipy_jacobian(assembler, U).tocsc(), R)[:, None]
        assert norms[-1] < 1.0e-12
        assert newton_order(norms) > 1.8, norms
        # L2 norm of the error with the consistent mass of a fine quadrature
        x, w  = quadrature(space.elemtype(), 5)
        N, _  = shape_functions(space.elemtype(), order, x)
        Nv, _ = shape_functions(space.elemtype(), 1, x)
        xq    = np.einsum('qa,eaJ->eqJ', Nv, space.coordinates()[space.vertices()])
        uq    = np.einsum('qa,ea->eq', N, U[space.element_nodes(), 0])
        dx    = np.asarray(assembler._groups[0]['arrays']['wdx'])
        errors.append(np.sqrt(np.sum(dx * (uq - np.sin(xq @ np.array([1.0, 2.0, 3.0])))**2)))
    rate = np.log2(errors[0] / errors[1])
    print('dim {} order {} errors {} rate {:.2f}'.format(dim, order, errors, rate))
    assert rate > order + 1 - 0.3


class _Traction(AbstractForm):
    """Boundary term that uses the normal, the value and the full gradient."""
    def residual(self, fields, old, x, data, params):
        (u, du), (p, _) = fields
        n = data['normal'][:, None, :]
        return({0: (p * n + tf.einsum('eqiJ,eqJ->eqi', du, tf.broadcast_to(n, u.shape if None not in u.shape else tf.shape(u))), None)})

    def tangent(self, fields, old, x, data, params):
        (u, _), (p, _) = fields
        n    = data['normal'][:, None, :] * tf.ones_like(p)
        eye  = tf.eye(u.shape[-1], dtype=u.dtype)
        return({(0, 0): (None, tf.einsum('ik,eqL->eqikL', eye, n), None, None),
                (0, 1): (n[..., None], None, None, None)})


class _Flux(AbstractForm):
    """int g(x) . n v on the boundary, with g = (x0^2, x0 x1, x1 + x2)."""
    def residual(self, fields, old, x, data, params):
        dim = x.shape[-1]
        g   = tf.stack([x[..., 0]**2] + ([x[..., 0] * x[..., 1]] if dim > 1 else [])
                       + ([x[..., 1] + x[..., 2]] if dim > 2 else []), axis=-1)
        return({0: (tf.einsum('eqJ,eJ->eq', g, data['normal'])[..., None], None)})

    def tangent(self, fields, old, x, data, params):
        return({})


class _Nothing(AbstractForm):
    def residual(self, fields, old, x, data, params):
        return({})

    def tangent(self, fields, old, x, data, params):
        return({})


@pytest.mark.parametrize('dim', [1, 2, 3])
def test_boundary_integral_satisfies_the_divergence_theorem(dim):
    """Sum of the residual = flux of g = integral of div g, on the unit box.
    The whole boundary is curved inside only, so the box keeps its volume."""
    space     = FunctionSpace(cube_mesh(dim, 3, distort=0.02), {'order': 2})
    assembler = NonlinearAssembler([space], _Nothing())
    assembler.add_boundary_form(_Flux())
    total     = float(tf.reduce_sum(assembler.residual(np.zeros((space.size(), 1)))))
    # div g = 2 x0 + x0 + 1, term by term
    exact     = 1.0 + (0.5 if dim > 1 else 0.0) + (1.0 if dim > 2 else 0.0)
    assert abs(total - exact) < 1.0e-13
    one_side  = NonlinearAssembler([space], _Nothing())
    one_side.add_boundary_form(_Flux(), lambda x: x[:, 0] > 1.0 - 1.0e-9)
    assert abs(float(tf.reduce_sum(one_side.residual(np.zeros((space.size(), 1))))) - 1.0) < 1.0e-13
    with pytest.raises(ValueError, match='no boundary facet'):
        one_side.add_boundary_form(_Flux(), lambda x: x[:, 0] > 5.0)


@pytest.mark.parametrize('dim', [2, 3])
def test_jacobian_with_a_boundary_form(dim):
    assembler = _coupled(dim)
    assembler.add_boundary_form(_Traction(), lambda x: x[:, 0] > 1.0 - 1.0e-9)
    rng       = np.random.default_rng(0)
    U, V      = rng.standard_normal((2, assembler.size(), 1))
    JV        = scipy_jacobian(assembler, U) @ V
    h         = 1.0e-6
    diff      = (assembler.residual(U + h * V).numpy() - assembler.residual(U - h * V).numpy()) / (2.0 * h)
    assert np.abs(JV - diff).max() < 1.0e-7 * np.abs(diff).max()
    plain     = _coupled(dim)
    assert np.abs(scipy_jacobian(plain, U) @ V - JV).max() > 1.0e-3


class _Saddle(AbstractForm):
    """Stokes: no pressure-pressure block."""
    def residual(self, fields, old, x, data, params):
        (u, du), (p, _) = fields
        return({0: (None, du - p[..., None] * tf.eye(u.shape[-1], dtype=u.dtype)), 1: (tf.linalg.trace(du)[..., None], None)})

    def tangent(self, fields, old, x, data, params):
        (u, _), (p, _) = fields
        eye = tf.eye(u.shape[-1], dtype=u.dtype)
        one = tf.ones_like(p)[..., 0]
        return({(0, 0): (None, None, None, tf.einsum('eq,ik,JL->eqiJkL', one, eye, eye)),
                (0, 1): (None, None, -tf.einsum('eq,iJ->eqiJ', one, eye)[..., None], None),
                (1, 0): (None, tf.einsum('eq,kL->eqkL', one, eye)[:, :, None], None, None)})


@pytest.mark.parametrize('when', ['before', 'after'])
def test_a_pressure_can_be_fixed_without_a_pressure_block(when):
    mesh      = cube_mesh(2, 3)
    spaces    = [FunctionSpace(mesh, {'order': 2, 'ncomp': 2}), FunctionSpace(mesh, {'order': 1})]
    assembler = NonlinearAssembler(spaces, _Saddle())
    U         = np.zeros((assembler.size(), 1))
    dofs      = np.concatenate([spaces[0].dofs(spaces[0].boundary_nodes()), [assembler.offsets()[1]]])
    if when == 'after':
        assembler.jacobian_values(U)
    assembler.set_fixed_dofs(dofs)
    A         = scipy_jacobian(assembler, U).toarray()
    np.testing.assert_array_equal(A[dofs], np.eye(assembler.size())[dofs])
    np.testing.assert_allclose(A[:-spaces[1].size(), :][:, :-spaces[1].size()], A[:-spaces[1].size(), :][:, :-spaces[1].size()].T, atol=1.0e-13)
    # Taylor-Hood is stable: with one pressure fixed the matrix is invertible
    assert np.linalg.cond(A) < 1.0e5


def test_the_matrix_keeps_its_indices_on_the_device():
    """matrix() copied the indices of the pattern from the host at every call (0.048 s of
    the 0.05 s of a CSR matrix of 5.9 million entries on the GPU, 0.0027 s without the
    copy); they are kept once, and the matrix is the same."""
    from tensorflow.python.ops.linalg.sparse.sparse_csr_matrix_ops import CSRSparseMatrix
    assembler = _coupled(2)
    values    = assembler.jacobian_values(np.random.default_rng(1).standard_normal((assembler.size(), 1)))
    I, J      = assembler.pattern()
    reference = CSRSparseMatrix(tf.sparse.SparseTensor(np.stack([I, J], axis=1).astype(np.int64), values,
                                                       (assembler.size(), assembler.size()))).to_sparse_tensor()
    first     = assembler.matrix(values)
    kept      = assembler._device_indices
    second    = assembler.matrix(2.0 * values).to_sparse_tensor()
    assert isinstance(kept, tf.Tensor) and assembler._device_indices is kept
    np.testing.assert_array_equal(first.to_sparse_tensor().indices.numpy(), reference.indices.numpy())
    np.testing.assert_array_equal(first.to_sparse_tensor().values.numpy(), reference.values.numpy())
    np.testing.assert_array_equal(second.values.numpy(), 2.0 * reference.values.numpy())


def test_a_pattern_that_failed_is_built_again(monkeypatch):
    """An error while the pattern was built (an out-of-memory, an interruption) left it
    half done, and the next assembly failed on what it lacked."""
    import gpuSolve.matrices.nonlinearAssembler as assembler_module
    space     = FunctionSpace(cube_mesh(2, 4), {'order': 1})
    assembler = NonlinearAssembler([space], NonlinearDiffusion(), {'quad_degree': 3})
    U         = tf.constant(0.1 * np.ones((assembler.size(), 1)))

    def broken(*args, **kwargs):
        raise MemoryError('out of memory')

    monkeypatch.setattr(assembler_module.np, 'argsort', broken)
    with pytest.raises(MemoryError):
        assembler.jacobian_values(U)
    monkeypatch.undo()
    fresh     = NonlinearAssembler([space], NonlinearDiffusion(), {'quad_degree': 3})
    np.testing.assert_array_equal(assembler.jacobian_values(U).numpy(), fresh.jacobian_values(U).numpy())


def test_a_fixed_unknown_in_no_element_is_named():
    """A fixed node in no element left the pattern None in the middle of its set-up, and
    the assembly failed with an AttributeError."""
    from gpuSolve.entities.boxmesh import box_mesh
    mesh       = box_mesh((3, 3))
    mesh._Pts  = np.vstack([mesh.Pts(), [[5.0, 5.0, 0.0]]])
    space      = FunctionSpace(mesh, {'order': 1})
    assembler  = NonlinearAssembler([space], NonlinearDiffusion(), {'quad_degree': 3})
    assembler.set_fixed_dofs(np.concatenate([space.boundary_nodes(), [space.nnodes() - 1]]))
    with pytest.raises(ValueError, match='in no element'):
        assembler.jacobian_values(tf.zeros((assembler.size(), 1), dtype=tf.float64))
