#!/usr/bin/env python
"""
    Tier-1 unit test for CavityVolume: the volume of a lining closed at its openings, its
    derivative, and the force of a cavity pressure.

    Copyright 2022-2023 Cesare Corrado (c.corrado@imperial.ac.uk)
"""
import os
os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '2')

import numpy as np
import pytest

from gpuSolve.entities.boxmesh import box_mesh
from gpuSolve.entities.ellipsoidventricle import EllipsoidVentricle
from gpuSolve.entities.functionspace import FunctionSpace
from gpuSolve.physics import ElasticitySolver
from gpuSolve.physics.mechanics import CavityVolume, NeoHooke


def _ellipsoid(short, long, base):
    """ below the plane z = base, in an ellipsoid """
    return(np.pi * short**2 * (base + 2.0 / 3.0 * long - base**3 / (3.0 * long**2)))


def _cavity(space, select, config=None):
    cavity = CavityVolume(select, config)
    cavity.setup(space)
    return(cavity)


def _box_without(holes):
    """ the outer surface of the unit cube but the facets whose centre is in one of the holes,
        boxes (low, high) """
    def select(x):
        keep = np.ones(x.shape[0], dtype=bool)
        for low, high in holes:
            keep &= ~np.all((x > np.asarray(low) - 1.0e-9) & (x < np.asarray(high) + 1.0e-9), axis=1)
        return(keep)
    return(select)


def test_ventricle():
    """The wall of EllipsoidVentricle is the difference of the volumes of its two linings,
    each closed by its base, to round-off; the cavity converges to the ellipsoid."""
    error = []
    for scale in (1, 2):
        shape  = EllipsoidVentricle()
        mesh   = shape.mesh((4 * scale, 6 * scale, 2 * scale))
        space  = FunctionSpace(mesh, {'order': 2, 'ncomp': 3})
        endo   = _cavity(space, shape.endocardium)
        epi    = _cavity(space, shape.epicardium)
        tetra  = np.asarray(mesh.Pts())[mesh.Elems()['Tetras'][:, :4]]
        wall   = np.linalg.det(tetra[:, 1:] - tetra[:, :1]).sum() / 6.0
        zero   = np.zeros((space.nnodes(), 3))
        assert endo.openings() == 1 and epi.openings() == 1
        assert abs(epi.volume(zero) - endo.volume(zero) - wall) < 1.0e-11 * wall
        error.append(abs(endo.volume(zero) - _ellipsoid(7.0, 17.0, 5.0)))
    print(error)
    assert np.log2(error[0] / error[1]) > 1.8


@pytest.mark.parametrize('dim,order', [(3, 2), (3, 1), (2, 2), (2, 1)])
def test_gradient(dim, order):
    """dV/du against central differences, for a lining with an opening, deformed."""
    if dim == 3:
        shape  = EllipsoidVentricle()
        space  = FunctionSpace(shape.mesh((4, 6, 2)), {'order': order, 'ncomp': 3})
        select, scale = shape.endocardium, 0.3
    else:
        space  = FunctionSpace(box_mesh((4, 2), (2.0, 1.0)), {'order': order, 'ncomp': 2})
        select, scale = (lambda x: x[:, 1] < 1.0 - 1.0e-9), 0.02
    cavity = _cavity(space, select)
    rng    = np.random.default_rng(3)
    u, d   = scale * rng.standard_normal((2, space.nnodes(), dim))
    h      = 1.0e-6
    diff   = (cavity.volume(u + h * d) - cavity.volume(u - h * d)) / (2.0 * h)
    exact  = np.sum(cavity.gradient(u) * d)
    print(dim, order, diff, exact)
    assert abs(diff - exact) < 1.0e-7 * np.abs(cavity.gradient(u)).sum() * np.abs(d).max()


def test_several_openings():
    """A cube open on two faces: one cap for each opening keeps its volume exact, also after
    an affine deformation; the force of a pressure on the closed surface has no resultant
    and no moment, but the lining alone has one."""
    space  = FunctionSpace(box_mesh((4, 4, 4)), {'order': 2, 'ncomp': 3})
    holes  = [((0.0, 0.0, 0.0), (0.0, 0.5, 0.5)), ((1.0, 0.25, 0.25), (1.0, 1.0, 0.75)), ((0.25, 1.0, 0.0), (0.75, 1.0, 0.25))]
    cavity = _cavity(space, _box_without(holes))
    x      = space.coordinates()
    A      = np.array([[0.1, 0.05, -0.02], [0.0, -0.1, 0.03], [0.04, 0.0, 0.2]])
    u      = x @ A.T
    assert cavity.openings() == 3
    assert abs(cavity.volume(0.0 * u) - 1.0) < 1.0e-13
    assert abs(cavity.volume(u) - np.linalg.det(np.eye(3) + A)) < 1.0e-13
    g      = cavity.gradient(u)
    assert np.abs(g.sum(axis=0)).max() < 1.0e-13 and np.abs(np.cross(x + u, g).sum(axis=0)).max() < 1.0e-13
    assert np.abs(cavity.lining_gradient(u).sum(axis=0)).max() > 0.1


def test_closed_surface_and_rigid_motion():
    """The whole surface of a cube needs no cap; a rotation and a translation change
    neither the volume nor the size of the derivative."""
    space  = FunctionSpace(box_mesh((3, 3, 3)), {'order': 2, 'ncomp': 3})
    cavity = _cavity(space, lambda x: np.ones(x.shape[0], dtype=bool), {"caps": False})
    x      = space.coordinates()
    R      = np.array([[np.cos(0.7), -np.sin(0.7), 0.0], [np.sin(0.7), np.cos(0.7), 0.0], [0.0, 0.0, 1.0]])
    u      = x @ R.T + np.array([1.0, -2.0, 0.5]) - x
    assert cavity.openings() == 0
    assert abs(cavity.volume(u) - 1.0) < 1.0e-13
    np.testing.assert_allclose(cavity.gradient(u), cavity.gradient(0.0 * u) @ R.T, atol=1.0e-14)


def test_two_dimensions():
    """A rectangle open at the top: the area, also after an affine deformation."""
    space  = FunctionSpace(box_mesh((4, 2), (2.0, 1.0)), {'order': 2, 'ncomp': 2})
    cavity = _cavity(space, lambda x: x[:, 1] < 1.0 - 1.0e-9)
    A      = np.array([[0.1, 0.3], [-0.05, 0.2]])
    u      = space.coordinates()[:, :2] @ A.T
    assert cavity.openings() == 1
    assert abs(cavity.volume(u) - 2.0 * np.linalg.det(np.eye(2) + A)) < 1.0e-13


def test_inflation_of_a_ventricle():
    """A cavity pressure inflates the ventricle. With the derivative of the force on the cap
    Newton takes 4 iterations (3 for the pressure on the lining alone, 9 without that
    derivative). On springs only, the force on the cap lifts the base: the cavity grows
    more than with the lining alone (measured 2819 against 2697 mm^3, 2397 at rest), and
    the total force of the cavity pressure on the solid is zero."""
    shape  = EllipsoidVentricle()
    found  = {}
    for kind in ('cavity', 'pressure'):
        solver = ElasticitySolver({'kappa': None, 'preconditioner': 'lu'})
        solver.set_mesh(shape.mesh((4, 6, 2)))
        solver.set_material(NeoHooke({'mu': 10.0}))
        # springs only: the base is free to rise under the force on the cap
        solver.add_support(shape.base, {'stiffness': 1.0})
        solver.add_support(shape.epicardium, {'normal_stiffness': 1.0})
        if kind == 'cavity':
            cavity = solver.add_cavity(shape.endocardium, 1.0)
        else:
            solver.add_pressure(shape.endocardium, 1.0)
            cavity = solver.add_cavity(shape.endocardium, 0.0)
        assert solver.solve()
        found[kind] = (cavity.volume(np.zeros((solver.space().nnodes(), 3))), solver.cavity_volumes()[0],
                       [n for _, n, _ in solver.load_history()])
    print(found)
    rest, inflated, iterations = found['cavity']
    assert inflated > 1.1 * rest and max(iterations) <= 5
    assert inflated > found['pressure'][1] + 0.2 * (found['pressure'][1] - rest)


def test_two_sheets_that_touch_along_an_edge():
    """Two unit cubes that share one edge: their outer surface is closed, with an edge of
    4 facets (two run it one way, two the other), as where two sheets of a real lining
    touch. It needs no cap and holds the volume of both."""
    mesh   = box_mesh((2, 2, 1), (2.0, 2.0, 1.0))
    pts, el = mesh.Pts(), mesh.Elems()['Tetras']
    centre = pts[el[:, :4]].mean(axis=1)
    keep   = el[((centre[:, 0] < 1.0) & (centre[:, 1] < 1.0)) | ((centre[:, 0] > 1.0) & (centre[:, 1] > 1.0))]
    used, local = np.unique(keep[:, :4], return_inverse=True)
    mesh._Elems = {'Tetras': np.hstack([local.reshape(-1, 4), keep[:, 4:]])}
    mesh.set_Pts(pts[used])
    space  = FunctionSpace(mesh, {'order': 1, 'ncomp': 3})
    cavity = _cavity(space, lambda x: np.ones(x.shape[0], dtype=bool), {"caps": False})
    assert cavity.openings() == 0
    assert abs(cavity.volume(0.0 * space.coordinates()) - 2.0) < 1.0e-13


def test_errors():
    space = FunctionSpace(box_mesh((2, 2, 2)), {'order': 2, 'ncomp': 3})
    with pytest.raises(ValueError, match='openings'):
        _cavity(space, _box_without([((0.0, 0.0, 0.0), (0.0, 1.0, 1.0))]), {'caps': False})
    with pytest.raises(ValueError, match='no facet'):
        _cavity(space, lambda x: np.zeros(x.shape[0], dtype=bool))


@pytest.mark.parametrize('dim', [2, 3])
def test_cap_jacobian(dim):
    """The derivative of the force on the caps against central differences."""
    if dim == 3:
        shape  = EllipsoidVentricle()
        space  = FunctionSpace(shape.mesh((4, 6, 2)), {'order': 2, 'ncomp': 3})
        select, scale = shape.endocardium, 0.3
    else:
        space  = FunctionSpace(box_mesh((4, 2), (2.0, 1.0)), {'order': 2, 'ncomp': 2})
        select, scale = (lambda x: x[:, 1] < 1.0 - 1.0e-9), 0.02
    cavity = _cavity(space, select)
    cavity.set_pressure(1.7)
    rng    = np.random.default_rng(4)
    u, d   = scale * rng.standard_normal((2, space.nnodes() * dim, 1))
    h      = 1.0e-6
    diff   = (cavity.cap_residual(u + h * d) - cavity.cap_residual(u - h * d)) / (2.0 * h)
    exact  = cavity.cap_jacobian(u) @ d
    assert np.abs(diff - exact).max() < 1.0e-7 * np.abs(diff).max()


def test_the_loads_of_the_last_displacement_are_kept():
    """The volume and the gradients for the displacement of the last call are the same as
    from a new cavity, also when the caller changes its array in place afterwards."""
    space  = FunctionSpace(box_mesh((4, 4, 4)), {'order': 1, 'ncomp': 3})
    holes  = [((0.0, 0.0, 0.0), (0.0, 0.5, 0.5))]
    cavity = _cavity(space, _box_without(holes))
    u      = 0.05 * np.random.default_rng(3).standard_normal(space.coordinates().shape)
    first  = (cavity.volume(u), cavity.gradient(u), cavity.lining_gradient(u), cavity.cap_gradient(u))
    u     *= 2.0
    for k in range(2):
        fresh = _cavity(space, _box_without(holes))
        again = (cavity.volume(u), cavity.gradient(u), cavity.lining_gradient(u), cavity.cap_gradient(u))
        new   = (fresh.volume(u), fresh.gradient(u), fresh.lining_gradient(u), fresh.cap_gradient(u))
        assert again[0] == new[0] != first[0]
        for a, b in zip(again[1:], new[1:]):
            assert np.array_equal(a, b)
