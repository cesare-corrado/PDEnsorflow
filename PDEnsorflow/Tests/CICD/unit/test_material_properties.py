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
