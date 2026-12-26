#!/usr/bin/env python
"""
    Tier-1 tests of ElementPressure and of ElasticitySolver.reset_supports: the normal
    springs of a support rest at the present displacement, their force kept as a
    pressure per element (the reference simulator after the loading, nspring_update 1).

    Copyright 2022-2023 Cesare Corrado (c.corrado@imperial.ac.uk)
"""
import os
os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '2')

import numpy as np
import tensorflow as tf

from nonlinear_helpers import cube_mesh, scipy_jacobian
from gpuSolve.entities.boxmesh import box_mesh
from gpuSolve.entities.functionspace import FunctionSpace
from gpuSolve.matrices.nonlinearAssembler import NonlinearAssembler
from gpuSolve.physics import ElasticitySolver
from gpuSolve.physics.mechanics import ElementPressure, HyperelasticForm, NeoHooke, PressureLoad

STIFFNESS = 3.0


def _top(x):
    return(x[:, 2] > 1.0 - 1.0e-9)


def _block() -> ElasticitySolver:
    """A unit cube of order 1 on a resettable tissue at its top"""
    solver = ElasticitySolver({'kappa': 50.0, 'mixed': False, 'order': 1, 'preconditioner': 'lu'})
    solver.set_mesh(box_mesh((2, 2, 2), (1.0, 1.0, 1.0)))
    solver.set_material(NeoHooke({'mu': 1.0}))
    solver.add_support(_top, {'normal_stiffness': STIFFNESS}, resettable=True)
    solver.finalize_for_run()
    return(solver)


def _assembler(form) -> tuple:
    mesh  = cube_mesh(3, 2, distort=0.05)
    space = FunctionSpace(mesh, {'order': 1, 'ncomp': 3})
    problem = NonlinearAssembler([space], HyperelasticForm(NeoHooke({'mu': 1.0}), {'kappa': 10.0}))
    problem.add_boundary_form(form, _top)
    return(problem, space)


def test_one_value_everywhere_is_a_pressure_load():
    """The same value in every element gives the force and the tangent of PressureLoad"""
    out   = []
    for which in ('element', 'load'):
        if which == 'element':
            form = ElementPressure(cube_mesh(3, 2, distort=0.05).Elems()['Tetras'].shape[0])
            form.set_values(np.full(form.values().shape, 0.7))
        else:
            form = PressureLoad(0.7)
        problem, _ = _assembler(form)
        U = 0.1 * np.random.default_rng(1).standard_normal((problem.size(), 1))
        out.append((problem.residual(U).numpy(), scipy_jacobian(problem, U).toarray()))
    np.testing.assert_allclose(out[0][0], out[1][0], atol=1.0e-13)
    np.testing.assert_allclose(out[0][1], out[1][1], atol=1.0e-13)


def test_tangent_with_a_value_per_element():
    form  = ElementPressure(cube_mesh(3, 2, distort=0.05).Elems()['Tetras'].shape[0])
    form.set_values(np.random.default_rng(2).uniform(-1.0, 2.0, form.values().shape))
    problem, _ = _assembler(form)
    rng   = np.random.default_rng(3)
    U, V  = 0.03 * rng.standard_normal((2, problem.size(), 1))
    h     = 1.0e-6
    diff  = (problem.residual(U + h * V).numpy() - problem.residual(U - h * V).numpy()) / (2.0 * h)
    assert np.abs(scipy_jacobian(problem, U) @ V - diff).max() < 1.0e-7 * np.abs(diff).max()


def test_a_translation_is_held_as_before():
    """Moved by d along the normal of the tissue, the springs push back with STIFFNESS d;
    after the reset they rest there and the element pressure STIFFNESS d holds the block
    instead: the same force there and further on (F = I, so cof(F) N = N)."""
    solver = _block()
    space  = solver.space()
    d, more = 0.1, 0.05
    shift  = lambda s: tf.constant(np.tile([0.0, 0.0, s], (space.nnodes(), 1)).reshape(-1, 1))
    A      = solver.Assembler()
    before = [A.reactions(shift(s)).numpy() for s in (d, d + more)]
    solver.set_U(shift(d))
    solver.reset_supports()
    after  = [A.reactions(shift(s)).numpy() for s in (d, d + more)]
    assert np.abs(before[0]).max() > 0.01
    np.testing.assert_allclose(after[0], before[0], atol=1.0e-12)
    np.testing.assert_allclose(after[1], before[1], atol=1.0e-12)
    # STIFFNESS d in the elements behind the top, 0 elsewhere
    values = solver.support_pressures()[0].values()
    behind = space.facet_owner()[_top(np.mean(space.coordinates()[space.boundary_facets()], axis=1)), 0]
    np.testing.assert_allclose(values[behind], STIFFNESS * d, rtol=1.0e-12)
    assert np.count_nonzero(values) == np.unique(behind).size


def test_the_pressure_follows_the_deformed_area():
    """A uniform dilation by 1 + s: at the top u . N = s and cof(F) N = (1 + s)^2 N, so
    p_e = STIFFNESS s (1 + s)^2. A second reset at the same place changes nothing (the
    springs are at rest); one after a further dilation by 1 + t adds STIFFNESS t (1 + s + t)^2."""
    solver = _block()
    x      = solver.space().coordinates()
    s      = 0.2
    solver.set_U(tf.constant((s * x).reshape(-1, 1)))
    solver.reset_supports()
    values = solver.support_pressures()[0].values().copy()
    first  = values[values != 0.0]
    np.testing.assert_allclose(first, STIFFNESS * s * (1.0 + s)**2, rtol=1.0e-12)
    A      = solver.Assembler()
    before = A.reactions(solver.U()).numpy()
    solver.reset_supports()
    np.testing.assert_allclose(solver.support_pressures()[0].values()[values != 0.0], first, rtol=1.0e-12)
    np.testing.assert_allclose(A.reactions(solver.U()).numpy(), before, atol=1.0e-12)
    t      = 0.1
    solver.set_U(tf.constant(((s + t) * x).reshape(-1, 1)))
    solver.reset_supports()
    np.testing.assert_allclose(solver.support_pressures()[0].values()[values != 0.0],
                               first + STIFFNESS * t * (1.0 + s + t)**2, rtol=1.0e-12)


def test_without_resettable_supports_nothing_changes():
    solver = ElasticitySolver({'kappa': 50.0, 'mixed': False, 'order': 1, 'preconditioner': 'lu'})
    solver.set_mesh(box_mesh((1, 1, 1), (1.0, 1.0, 1.0)))
    solver.set_material(NeoHooke({'mu': 1.0}))
    solver.add_support(_top, {'normal_stiffness': STIFFNESS})
    solver.finalize_for_run()
    U = tf.constant(0.1 * np.ones((solver.Assembler().size(), 1)))
    before = solver.Assembler().reactions(U).numpy()
    solver.set_U(U)
    solver.reset_supports()
    np.testing.assert_array_equal(solver.Assembler().reactions(U).numpy(), before)
    assert solver.support_pressures() == []
