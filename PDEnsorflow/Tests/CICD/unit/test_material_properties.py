#!/usr/bin/env python
"""
    Tier-1 tests of MaterialProperties.element_array, the one place where a solver,
    linear (the conductivities) or nonlinear (the materials and the tension of the
    mechanics), turns a property into one value per element.

      * each type of property (uniform, per region, per element) gives, element by
        element, the value of ElementProperty: the array path and the per-element
        path cannot disagree;
      * a missing property and a per-element property of the wrong length are
        refused, not filled in;
      * conductivity_tensors, the batch tensor of the assembly, is the tensor of
        conductivity_tensor on every element.

    Copyright 2022-2023 Cesare Corrado (c.corrado@imperial.ac.uk)
"""
import numpy as np
import pytest

from gpuSolve.entities.materialproperties import MaterialProperties
from gpuSolve.physics import conductivity_tensor, conductivity_tensors

_REGIONS = np.array([3, 1, 1, 7, 3, 7, 7, 1], dtype=np.int64)


def _properties() -> MaterialProperties:
    props = MaterialProperties()
    props.add_element_property('u', 'uniform', 2.5)
    props.add_element_property('r', 'region', {1: 0.1, 3: 0.3, 7: 0.7})
    props.add_element_property('e', 'elem', {'Tetras': np.arange(_REGIONS.shape[0], dtype=np.float64) / 8.0})
    return(props)


def test_element_array_equals_element_property():
    props = _properties()
    for name in ('u', 'r', 'e'):
        values = props.element_array(name, 'Tetras', _REGIONS)
        assert values.dtype == np.float64 and values.shape == _REGIONS.shape
        expected = [props.ElementProperty(name, 'Tetras', i, int(r)) for i, r in enumerate(_REGIONS)]
        assert np.array_equal(values, np.array(expected, dtype=np.float64))


def test_element_array_keeps_the_shape_free():
    # the regions of the nodes of each element (shape (nelem,k)) are read flat
    props   = _properties()
    regions = np.stack([_REGIONS, _REGIONS[::-1]], axis=1)
    values  = props.element_array('r', 'Tetras', regions)
    assert np.array_equal(values.reshape(regions.shape), np.vectorize({1: 0.1, 3: 0.3, 7: 0.7}.get)(regions))


def test_element_array_refuses_what_it_cannot_give():
    props = _properties()
    with pytest.raises(KeyError):
        props.element_array('missing', 'Tetras', _REGIONS)
    with pytest.raises(ValueError):
        props.element_array('e', 'Tetras', _REGIONS[:-1])
    with pytest.raises(KeyError):
        # a region that the map does not have
        props.element_array('r', 'Tetras', np.array([1, 2]))


class _Domain:
    def __init__(self, elements: np.ndarray, fibres: np.ndarray):
        self._elements = elements
        self._fibres   = fibres

    def Elems(self) -> dict:
        return({'Tetras': self._elements})

    def Fibres(self) -> np.ndarray:
        return(self._fibres)


@pytest.mark.parametrize('columns', [3, 6])
def test_conductivity_tensors_equal_the_element_tensor(columns):
    """With the sheets (a .lon file of 6 columns) the fibre is the first 3: the batch
    tensor failed on them before."""
    rng      = np.random.default_rng(3)
    fibres   = rng.normal(size=(_REGIONS.shape[0], columns))
    fibres[:, :3] /= np.linalg.norm(fibres[:, :3], axis=1, keepdims=True)
    elements = np.concatenate([np.zeros((_REGIONS.shape[0], 4), dtype=np.int64), _REGIONS[:, None]], axis=1)
    props    = MaterialProperties()
    props.add_element_property('sigma_l', 'region', {1: 0.3, 3: 0.2, 7: 0.5})
    props.add_element_property('sigma_t', 'region', {1: 0.1, 3: 0.05, 7: 0.2})
    sigma_l  = props.element_array('sigma_l', 'Tetras', _REGIONS)
    sigma_t  = props.element_array('sigma_t', 'Tetras', _REGIONS)
    batch    = conductivity_tensors(sigma_l, sigma_t, fibres)
    domain   = _Domain(elements, fibres)
    single   = np.stack([conductivity_tensor('Tetras', i, domain, props) for i in range(_REGIONS.shape[0])])
    # the same formula; the products are grouped differently, so to round-off
    assert np.allclose(batch, single, rtol=1e-14, atol=1e-16)


def test_the_batch_stiffness_follows_the_registered_function():
    """The batch path of the stiffness built the transversely isotropic tensor whenever
    sigma_l and sigma_t were region properties, whatever function was registered: an
    orthotropic one (with the sheets) was replaced without a word (0.235 of the largest
    entry). The registered function now decides, as for the mass."""
    from gpuSolve.entities.boxmesh import box_mesh
    from gpuSolve.matrices.globalMatrices import _batch_contrabasis_dispatch, _batch_local_matrices, _batch_local_stiffness_vectorized
    from gpuSolve.matrices.localStiffness import localStiffness
    mesh   = box_mesh((2, 2, 2))
    count  = mesh.Elems()['Tetras'].shape[0]
    rng    = np.random.default_rng(0)
    fibre  = rng.normal(size=(count, 3))
    fibre /= np.linalg.norm(fibre, axis=1, keepdims=True)
    sheet  = rng.normal(size=(count, 3))
    sheet -= np.sum(sheet * fibre, axis=1, keepdims=True) * fibre
    sheet /= np.linalg.norm(sheet, axis=1, keepdims=True)
    mesh._Fibres = np.hstack([fibre, sheet])
    props  = MaterialProperties()
    props.add_element_property('sigma_l', 'region', {1: 0.3})
    props.add_element_property('sigma_t', 'region', {1: 0.1})

    def orthotropic(elemtype, iElem, domain, matprop):
        f, s = domain.Fibres()[iElem, :3], domain.Fibres()[iElem, 3:]
        n    = np.cross(f, s)
        return(0.3 * np.outer(f, f) + 0.1 * np.outer(s, s) + 0.03 * np.outer(n, n))
    E      = mesh.Elems()['Tetras']
    basis  = _batch_contrabasis_dispatch['Tetras'](mesh.Pts(), E[:, :-1])
    for function in (conductivity_tensor, orthotropic):
        props.add_ud_function('stiffness', function)
        batch, _ = _batch_local_matrices('Tetras', E, mesh, {'stiffness': localStiffness}, props)
        sigma    = np.stack([function('Tetras', i, mesh, props) for i in range(count)])
        single   = _batch_local_stiffness_vectorized('Tetras', basis, basis['meas'], sigma)
        error    = np.abs(batch['stiffness'] - single).max() / np.abs(single).max()
        print(function.__name__, 'batch against the registered function', error)
        assert error < 1.0e-12


def _regions(mesh):
    """ region 2 in the middle of the box, away from the first, middle and last element """
    E       = mesh.Elems()['Tetras']
    centre  = mesh.Pts()[E[:, :4]].mean(axis=1)
    inside  = np.all(np.abs(centre - centre.mean(axis=0)) < 0.2 * np.ptp(centre, axis=0), axis=1)
    E[:, -1] = np.where(inside, 2, 1)
    count   = E.shape[0]
    assert inside.sum() > 0 and not inside[[0, count // 2, count - 1]].any()
    return(E)


def test_a_function_different_in_one_region_is_not_replaced():
    """A function equal to the standard law except in a region (a scar) passed a check on
    three elements, none of them in that region, and its tensors were replaced by the law
    (0.95 of the largest entry away); float32 fibres hid it, they failed the check. Only
    conductivity_tensor itself is vectorised now, in float64 for both."""
    from gpuSolve.entities.boxmesh import box_mesh
    from gpuSolve.matrices.globalMatrices import _batch_contrabasis_dispatch, _batch_local_matrices, _batch_local_stiffness_vectorized
    from gpuSolve.matrices.localStiffness import localStiffness
    mesh  = box_mesh((6, 6, 6))
    E     = _regions(mesh)
    count = E.shape[0]
    rng   = np.random.default_rng(1)
    fibre = rng.normal(size=(count, 3))
    fibre = fibre / np.linalg.norm(fibre, axis=1, keepdims=True)
    props = MaterialProperties()
    props.add_element_property('sigma_l', 'region', {1: 0.3, 2: 0.3})
    props.add_element_property('sigma_t', 'region', {1: 0.1, 2: 0.1})

    def scar(elemtype, iElem, domain, matprop):
        if domain.Elems()[elemtype][iElem, -1] == 2:
            return(0.05 * np.eye(3))
        return(conductivity_tensor(elemtype, iElem, domain, matprop))
    basis = _batch_contrabasis_dispatch['Tetras'](mesh.Pts(), E[:, :-1])
    for dtype in (np.float64, np.float32):
        mesh._Fibres = fibre.astype(dtype)
        for function in (conductivity_tensor, scar):
            props.add_ud_function('stiffness', function)
            batch, _ = _batch_local_matrices('Tetras', E, mesh, {'stiffness': localStiffness}, props)
            sigma    = np.stack([function('Tetras', i, mesh, props) for i in range(count)])
            single   = _batch_local_stiffness_vectorized('Tetras', basis, basis['meas'], sigma)
            error    = np.abs(batch['stiffness'] - single).max() / np.abs(single).max()
            print(function.__name__, np.dtype(dtype).name, 'batch against the registered function', error)
            assert error < 1.0e-12


def test_a_mass_coefficient_different_in_one_region_is_not_replaced():
    """The mass coefficient was checked on the first element only: a function giving 7 in a
    region where beta/beta_ref is 3 got 3, and one with no coefficient in its first region
    left the whole mass unweighted."""
    from gpuSolve.entities.boxmesh import box_mesh
    from gpuSolve.matrices.globalMatrices import _batch_local_matrices
    from gpuSolve.matrices.localMass import localMass
    from gpuSolve.physics import mass_beta_weight
    mesh  = box_mesh((6, 6, 6))
    E     = _regions(mesh)
    props = MaterialProperties()
    props.add_element_property('beta', 'region', {1: 1.0, 2: 3.0})
    props.add_element_property('beta_ref', 'uniform', 1.0)

    def seven(elemtype, iElem, domain, matprop):
        return(7.0 if domain.Elems()[elemtype][iElem, -1] == 2 else 1.0)

    def none_first(elemtype, iElem, domain, matprop):
        return(None if domain.Elems()[elemtype][iElem, -1] == 1 else 3.0)
    geometric = None
    for function in (None, mass_beta_weight, seven, none_first):
        if function is not None:
            props.add_ud_function('mass', function)
        batch, _ = _batch_local_matrices('Tetras', E, mesh, {'mass': localMass}, props)
        if function is None:
            geometric = batch['mass']
            continue
        weight = np.array([function('Tetras', i, mesh, props) or 1.0 for i in range(E.shape[0])])
        error  = np.abs(batch['mass'] - weight[:, None, None] * geometric).max() / np.abs(geometric).max()
        print(function.__name__, 'mass against the registered function', error)
        assert error < 1.0e-12


def test_an_empty_element_type_assembles():
    """The check of the function on its elements asked for element -1 of an empty type."""
    from gpuSolve.entities.boxmesh import box_mesh
    from gpuSolve.matrices.globalMatrices import _batch_local_matrices
    from gpuSolve.matrices.localStiffness import localStiffness
    mesh  = box_mesh((2, 2, 2))
    mesh._Fibres = np.tile([1.0, 0.0, 0.0], (mesh.Elems()['Tetras'].shape[0], 1))
    props = MaterialProperties()
    props.add_element_property('sigma_l', 'region', {1: 0.3})
    props.add_element_property('sigma_t', 'region', {1: 0.1})
    props.add_ud_function('stiffness', conductivity_tensor)
    empty    = np.zeros((0, 5), dtype=mesh.Elems()['Tetras'].dtype)
    batch, _ = _batch_local_matrices('Tetras', empty, mesh, {'stiffness': localStiffness}, props)
    assert batch['stiffness'].shape == (0, 4, 4)


def test_the_scatter_positions_are_those_of_the_search_in_each_row():
    """The positions of the entries of every element in the COO arrays: one search over
    the keys of all the rows gives the integers of a search in the row of each entry (a
    loop over the elements, 1.6 s of 1.7 s for 48k tetrahedra), so the matrices are the
    same to the bit. A missing function gives None, also with no function at all."""
    from gpuSolve.entities.boxmesh import box_mesh
    from gpuSolve.matrices.globalMatrices import _scatter_positions, compute_coo_pattern
    mesh     = box_mesh((3, 2, 2))
    E        = mesh.Elems()['Tetras'][:, :-1]
    conn     = mesh.mesh_connectivity(True)
    k0       = compute_coo_pattern(conn)['StartIndex']
    expected = np.array([[[k0[E[e, i]] + np.searchsorted(conn[E[e, i]], E[e, j]) for e in range(E.shape[0])]
                          for j in range(E.shape[1])] for i in range(E.shape[1])])
    np.testing.assert_array_equal(_scatter_positions(conn, k0, E), expected)
    assert MaterialProperties().execute_ud_func('stiffness') is None
    # nor does removing from nothing
    empty = MaterialProperties()
    empty.remove_ud_function('stiffness')
    empty.remove_element_property('sigma_l')
    empty.remove_nodal_property('beta')


@pytest.mark.parametrize('kind', ['uniform', 'elem'])
@pytest.mark.parametrize('dtype', [np.float64, np.float32])
def test_the_batch_takes_uniform_and_per_element_properties(kind, dtype):
    """A uniform or per-element conductivity, beta or beta_ref called the functions on
    every element (0.53 s against 0.13 s on 48k tetrahedra, 3.2 s with beta_ref). The
    batch takes them when their values are float64: it gives the same matrices to the
    bit. Those of float32 stay with the functions, which compute in float32 (2e-7 away)."""
    from gpuSolve.entities.boxmesh import box_mesh
    from gpuSolve.matrices.globalMatrices import _batch_local_matrices, _try_batch_sigma
    from gpuSolve.matrices.localMass import localMass
    from gpuSolve.matrices.localStiffness import localStiffness
    from gpuSolve.physics.diffusion_tensor import mass_beta_weight
    mesh   = box_mesh((3, 2, 2))
    E      = mesh.Elems()['Tetras']
    count  = E.shape[0]
    rng    = np.random.default_rng(0)
    fibre  = rng.normal(size=(count, 3))
    mesh._Fibres = fibre / np.linalg.norm(fibre, axis=1, keepdims=True)

    def values(base):
        if kind == 'uniform':
            return(dtype(base))
        return({'Tetras': (base * (1.0 + 0.3 * rng.random(count))).astype(dtype)})

    def each_tensor(elemtype, iElem, domain, matprop):
        return(conductivity_tensor(elemtype, iElem, domain, matprop))

    def each_weight(elemtype, iElem, domain, matprop):
        return(mass_beta_weight(elemtype, iElem, domain, matprop))
    for beta in (None, 'beta', 'beta_ref'):
        props = MaterialProperties()
        for name, base in (('sigma_l', 0.3), ('sigma_t', 0.1)) + ((('beta', 0.14),) if beta else ()):
            props.add_element_property(name, kind, values(base))
        if beta == 'beta_ref':
            props.add_element_property('beta_ref', 'uniform', dtype(0.14))
        matrices = []
        for tensor, weight in ((conductivity_tensor, mass_beta_weight), (each_tensor, each_weight)):
            props.add_ud_function('stiffness', tensor)
            props.add_ud_function('mass', weight)
            batch, _ = _batch_local_matrices('Tetras', E, mesh, {'mass': localMass, 'stiffness': localStiffness}, props)
            matrices.append(batch)
        props.add_ud_function('stiffness', conductivity_tensor)
        assert _try_batch_sigma('stiffness', 'Tetras', E, mesh, props)[1] == (dtype is np.float64)
        for name in ('mass', 'stiffness'):
            np.testing.assert_array_equal(matrices[0][name], matrices[1][name])


def test_the_batch_leaves_what_the_functions_compute_otherwise():
    """With a float32 beta_ref the batch weighted the mass in float64 (4e-9 away from
    mass_beta_weight); a float32 property per region with a uniform one went to the batch
    in float64 (2e-8 away); a per-element map given as a dictionary failed in the batch.
    Only the value of the first element was checked: a float32 value in another region,
    and a float32 array per element, went to the batch (6e-8)."""
    from gpuSolve.entities.boxmesh import box_mesh
    from gpuSolve.matrices.globalMatrices import _batch_local_matrices
    from gpuSolve.matrices.localMass import localMass
    from gpuSolve.matrices.localStiffness import localStiffness
    from gpuSolve.physics.diffusion_tensor import mass_beta_weight
    mesh   = box_mesh((3, 2, 2))
    E      = mesh.Elems()['Tetras']
    # two regions: the second half of the elements in region 2
    E[E.shape[0] // 2:, -1] = 2
    count  = E.shape[0]
    rng    = np.random.default_rng(0)
    fibre  = rng.normal(size=(count, 3))
    mesh._Fibres = fibre / np.linalg.norm(fibre, axis=1, keepdims=True)

    def each_tensor(elemtype, iElem, domain, matprop):
        return(conductivity_tensor(elemtype, iElem, domain, matprop))

    def each_weight(elemtype, iElem, domain, matprop):
        return(mass_beta_weight(elemtype, iElem, domain, matprop))
    cases = {'float32 beta_ref': [('sigma_l', 'uniform', 0.3), ('sigma_t', 'uniform', 0.1), ('beta', 'uniform', 0.15),
                                  ('beta_ref', 'uniform', np.float32(0.14))],
             'float32 region and uniform': [('sigma_l', 'region', {1: np.float32(0.3), 2: np.float32(0.3)}), ('sigma_t', 'uniform', 0.1)],
             'dictionary': [('sigma_l', 'elem', {'Tetras': {i: 0.3 + 0.01 * i for i in range(count)}}), ('sigma_t', 'uniform', 0.1)],
             'float32 in a second region': [('sigma_l', 'region', {1: 0.3, 2: np.float32(0.39)}), ('sigma_t', 'uniform', 0.1)],
             'float32 array per element': [('sigma_l', 'elem', {'Tetras': np.full(count, 0.3, dtype=np.float32)}), ('sigma_t', 'uniform', 0.1)]}
    for name, properties in cases.items():
        props = MaterialProperties()
        for pname, ptype, value in properties:
            props.add_element_property(pname, ptype, value)
        matrices = []
        for tensor, weight in ((conductivity_tensor, mass_beta_weight), (each_tensor, each_weight)):
            props.add_ud_function('stiffness', tensor)
            props.add_ud_function('mass', weight)
            matrices.append(_batch_local_matrices('Tetras', E, mesh, {'mass': localMass, 'stiffness': localStiffness}, props)[0])
        for matrix in ('mass', 'stiffness'):
            print(name, matrix, np.abs(matrices[0][matrix] - matrices[1][matrix]).max())
            np.testing.assert_array_equal(matrices[0][matrix], matrices[1][matrix])
