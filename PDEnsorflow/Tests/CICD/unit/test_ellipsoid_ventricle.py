#!/usr/bin/env python
"""
    Tier-1 unit test for EllipsoidVentricle and for fibres given at the quadrature points.

    Copyright 2022-2023 Cesare Corrado (c.corrado@imperial.ac.uk)
"""
import os
os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '2')

import numpy as np
import pytest

from nonlinear_helpers import cube_mesh, scipy_jacobian
from gpuSolve.entities import EllipsoidVentricle
from gpuSolve.entities.functionspace import FunctionSpace
from gpuSolve.matrices.nonlinearAssembler import NonlinearAssembler
from gpuSolve.physics.mechanics import ActiveStress, Guccione, HyperelasticForm, PrescribedTension


def _volume(short, long, base):
    """ below the plane z = base, in an ellipsoid """
    return(np.pi * short**2 * (base + 2.0 / 3.0 * long - base**3 / (3.0 * long**2)))


@pytest.mark.parametrize('config', [{}, {'endo': (2.5, 9.0), 'epi': (3.5, 9.7), 'base': (2.647, 2.425), 'angles': (-60.0, 60.0)}])
def test_mesh(config):
    """The elements have a positive volume, the facets of the three surfaces are those of
    the construction, also on a coarse mesh, and the boundary is closed."""
    shape = EllipsoidVentricle(config)
    n, rings, layers = cells = (4, 6, 2)
    space = FunctionSpace(shape.mesh(cells), {'order': 1})
    x     = space.coordinates()
    tetra = x[space.element_nodes()]
    assert np.linalg.det(tetra[:, 1:] - tetra[:, :1]).min() > 0.0
    facet = x[space.boundary_facets()]
    area  = 0.5 * np.cross(facet[:, 1] - facet[:, 0], facet[:, 2] - facet[:, 0])
    parts = [select(facet.mean(axis=1)) for select in (shape.endocardium, shape.epicardium, shape.base)]
    wall  = 2 * (n**2 + 4 * n * rings)
    assert [int(part.sum()) for part in parts] == [wall, wall, 8 * n * layers]
    assert np.all(np.sum(parts, axis=0) == 1)
    assert facet.shape[0] == 2 * wall + 8 * n * layers and np.linalg.norm(area, axis=1).min() > 0.0


def test_volume_converges():
    exact = _volume(10.0, 20.0, 5.0) - _volume(7.0, 17.0, 5.0)
    error = []
    for scale in (1, 2):
        mesh  = EllipsoidVentricle().mesh((4 * scale, 6 * scale, 2 * scale))
        tetra = np.asarray(mesh.Pts())[mesh.Elems()['Tetras'][:, :4]]
        error.append(abs(np.linalg.det(tetra[:, 1:] - tetra[:, :1]).sum() / 6.0 - exact))
    assert np.log2(error[0] / error[1]) > 1.8


def test_coordinates_and_directions():
    """coordinates is the inverse of points, also where the base is not a plane; the fibres
    are tangent to the wall, turn from one angle to the other and make a right-handed
    system with the other two directions."""
    shape = EllipsoidVentricle({'base': (5.0, 4.0), 'angles': (60.0, -30.0)})
    t, h, v = np.random.default_rng(0).uniform([[0.0], [0.05], [-3.0]], [[1.0], [1.0], [3.0]], (3, 50))
    for given, found in zip((t, h, v), shape.coordinates(shape.points(t, h, v))):
        np.testing.assert_allclose(found, given, atol=1.0e-10)
    x     = shape.points(t, h, v)
    f, n, s = shape.directions(x)
    axes  = np.stack([f, n, s], axis=1)
    np.testing.assert_allclose(axes @ np.swapaxes(axes, 1, 2), np.tile(np.eye(3), (50, 1, 1)), atol=1.0e-12)
    np.testing.assert_allclose(np.linalg.det(axes), 1.0)
    # the two tangents by differences
    step  = 1.0e-6
    long  = shape.points(t, h + step, v) - shape.points(t, h - step, v)
    around = shape.points(t, h, v + step) - shape.points(t, h, v - step)
    for tangent, part in ((long, np.sin), (around, np.cos)):
        cosine = np.sum(f * tangent, axis=1) / np.linalg.norm(tangent, axis=1)
        np.testing.assert_allclose(cosine, part(np.radians(60.0 - 90.0 * t)), atol=1.0e-8)
    # any shape of the array of the points
    np.testing.assert_array_equal(shape.directions(x.reshape(5, 10, 3))[0].reshape(-1, 3), f)
    # a depth given from outside: its own one changes nothing, another one turns the fibres
    depth   = shape.coordinates(x)[0]
    for mine, same in zip((f, n, s), shape.directions(x.reshape(5, 10, 3), depth.reshape(5, 10))):
        np.testing.assert_allclose(same.reshape(-1, 3), mine, atol=1.0e-10)
    moved   = shape.directions(x, depth + 0.01)[0]
    turn    = np.radians(0.01 * (shape._angles[1] - shape._angles[0]))
    np.testing.assert_allclose(np.sum(moved * f, axis=1), np.cos(turn), atol=1.0e-4)


def test_quadrature_points():
    """The default points are those of the assembler."""
    mesh  = cube_mesh(3, 2, distort=0.03)
    space = FunctionSpace(mesh, {'order': 2, 'ncomp': 3})
    form  = HyperelasticForm(Guccione({'fibres': mesh.Fibres()}))
    x     = space.quadrature_points()
    for i in range(3):
        np.testing.assert_allclose(NonlinearAssembler([space], form).interpolate(mesh.Pts()[:, i]), x[..., i], atol=1.0e-14)


def test_fibres_at_the_quadrature_points():
    """Constant in the element they give the same residual as one direction per element;
    when they vary the Jacobian is still the derivative of the residual."""
    mesh   = cube_mesh(3, 2, distort=0.03)
    space  = FunctionSpace(mesh, {'order': 2, 'ncomp': 3})
    nq     = space.quadrature_points().shape[1]
    rng    = np.random.default_rng(0)
    fibres, sheets = rng.standard_normal((2, mesh.Fibres().shape[0], 3))
    U, V   = rng.standard_normal((2, space.size(), 1))
    U      = 0.01 * U

    def problem(f, s):
        form = HyperelasticForm(Guccione({'fibres': f}))
        form.set_active_stress(ActiveStress(PrescribedTension(2.0, f.shape[0]), {'fibres': f, 'sheets': s, 'fractions': (1.0, 0.3, 0.1)}))
        return(NonlinearAssembler([space], form))

    every  = [np.repeat(axis[:, None], nq, axis=1) for axis in (fibres, sheets)]
    same   = problem(fibres, sheets).residual(U).numpy()
    np.testing.assert_allclose(problem(*every).residual(U).numpy(), same, atol=1.0e-12 * np.abs(same).max())
    varied = problem(rng.standard_normal(every[0].shape), sheets)
    h      = 1.0e-6
    diff   = (varied.residual(U + h * V).numpy() - varied.residual(U - h * V).numpy()) / (2.0 * h)
    assert np.abs(scipy_jacobian(varied, U) @ V - diff).max() < 1.0e-6 * np.abs(diff).max()
