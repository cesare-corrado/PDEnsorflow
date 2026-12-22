#!/usr/bin/env python
"""
    Tier-1 unit test for ActiveStress, LandTension and the contraction of a solid.

    Copyright 2022-2023 Cesare Corrado (c.corrado@imperial.ac.uk)
"""
import os
os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '2')

import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq
import tensorflow as tf
import pytest

from nonlinear_helpers import cube_mesh, scipy_jacobian
from gpuSolve.entities.functionspace import FunctionSpace
from gpuSolve.matrices.nonlinearAssembler import NonlinearAssembler
from gpuSolve.physics import ElasticitySolver
from gpuSolve.physics.mechanics import ActiveStress, HyperelasticForm, LandTension, NeoHooke, PrescribedTension

ONE = np.ones((1, 1))


def _calcium(t):
    """A transient from 0.1 to 1 uM, with its peak at 40 ms."""
    return(0.1 + 0.9 * (t / 40.0) * np.exp(1.0 - t / 40.0))


# ---- the model of Land et al. written a second time, as plain ODEs. The unknowns
# Y = Z - A l replace the distortions: the rate of the stretch l drops out
A = 25.0 * 0.25 / (0.75 * 0.5 + 0.25)


def _overlap(stretch):
    m = min(stretch, 1.2)
    return(max(0.0, 1.0 + 2.3 * (m + min(m, 0.87) - 1.87)))


def _tension(y, stretch):
    _, _, W, S, Yw, Ys = y
    return(_overlap(stretch) * 120.0 / 0.25 * ((Ys + A * stretch + 1.0) * S + (Yw + A * stretch) * W))


def _rhs(t, y, stretch):
    TRPN, B, W, S, Yw, Ys = y
    Zw, Zs = Yw + A * stretch, Ys + A * stretch
    k_uw, k_ws = 0.182, 0.012
    k_wu, k_su = k_uw - k_ws, k_ws * 0.5 * 3.0
    k_b        = 0.35**5 / (1.0 - 0.25 - 0.75 * 0.5)
    ca50       = 0.805 - 2.4 * (min(stretch, 1.2) - 1.0)
    U          = 1.0 - B - W - S
    strain_s   = 0.0085 * (Zs if Zs > 0.0 else -Zs - 1.0 if Zs < -1.0 else 0.0)
    return([0.1 * ((_calcium(t) / ca50)**2 * (1.0 - TRPN) - TRPN),
            k_b * min(100.0, TRPN**-2.5) * U - TRPN**2.5 * B,
            k_uw * U - (k_wu + k_ws + 0.615 * abs(Zw)) * W,
            k_ws * W - (k_su + strain_s) * S,
            -2.23 * k_uw * Zw,
            -2.23 * k_ws * 0.75 * 0.5 / 0.25 * Zs])


def _start(stretch=1.0):
    """the model at rest, and the same state for the plain ODEs"""
    model = LandTension()
    model.start(_calcium(0.0) * ONE, stretch * ONE)
    y     = np.array([value.item() for value in model.states().values()])
    y[4:] -= A * stretch
    return(model, y)


def _value(model, stretch):
    data = {name: tf.constant(value) for name, value in model.point_data().items()}
    return(model.tension(tf.constant(stretch * ONE, dtype=tf.float64), data, False)[0].numpy().item())


def test_rest_is_a_steady_state():
    model, y = _start()
    np.testing.assert_allclose(_rhs(0.0, y, 1.0), 0.0, atol=1.0e-15)
    model.advance(50.0, _calcium(0.0) * ONE)
    np.testing.assert_allclose([v.item() for v in model.states().values()][:4], y[:4], rtol=1.0e-10)


def test_tension_at_full_activation():
    """With no blocked site the tension is Tref times the overlap."""
    model = LandTension({'TRPN50': 1.0e-6})
    for stretch, overlap in ((1.0, 1.0), (1.1, 1.23), (1.3, 1.46), (0.8, 1.0 - 2.3 * 0.27), (0.5, 0.0)):
        model.start(100.0 * ONE, stretch * ONE)
        assert abs(_value(model, stretch) - 120.0 * overlap) < 1.0e-9


def test_land_tension_against_an_ode_solver():
    """A twitch while the fibre shortens and is stretched again. The length seen by
    the calcium binding is one step old: first order."""
    length   = lambda t: 1.0 - 0.08 * np.sin(np.pi * t / 150.0)**2
    model, y = _start()
    exact    = solve_ivp(lambda t, y: _rhs(t, y, length(t)), (0.0, 300.0), y, method='LSODA', rtol=1.0e-10, atol=1.0e-12,
                         dense_output=True)
    error    = []
    for dt in (0.5, 0.25):
        model, _ = _start()
        times    = np.arange(0.0, 300.0 + 0.5 * dt, dt)
        found    = []
        for b in times[1:]:
            model.advance(dt, _calcium(b) * ONE)
            before = _value(model, length(b))
            model.settle(length(b) * ONE)
            # the tension given to the solid is that of the state after settle
            assert abs(_value(model, length(b)) - before) < 1.0e-12 * max(before, 1.0)
            found.append(before)
        reference = [_tension(exact.sol(t), length(t)) for t in times[1:]]
        error.append(np.abs(np.array(found) - reference).max() / max(reference))
    print('relative error of the tension', error, 'peak', max(reference))
    assert max(reference) > 20.0
    assert error[1] < 5.0e-3 and 1.8 < error[0] / error[1] < 2.2


class _Ramp(PrescribedTension):
    """A tension that depends on the stretch."""
    def tension(self, stretch, data, second):
        return(data['active_T'] * stretch**3, 3.0 * data['active_T'] * stretch**2 if second else None)


@pytest.mark.parametrize('fractions', [(1.0, 0.0, 0.0), (0.7, 0.4, 0.2)])
@pytest.mark.parametrize('scaling', ['sqrt', 'scaled', 'constant'])
def test_active_stress_and_its_tangent(scaling, fractions):
    """The stress against its definition, the tangent against automatic differentiation."""
    nelem  = 4
    rng    = np.random.default_rng(3)
    f, s   = rng.standard_normal((2, nelem, 3))
    active = ActiveStress(_Ramp(np.arange(1.0, nelem + 1.0), nelem),
                          {'fibres': f, 'sheets': s, 'scaling': scaling, 'fractions': fractions})
    data   = {k: tf.constant(v) for k, v in active.element_data().items()}
    F      = np.eye(3) + 0.25 * rng.uniform(-1, 1, (nelem, 2, 3, 3))
    C      = tf.constant(np.swapaxes(F, 2, 3) @ F)
    with tf.GradientTape(persistent=True) as tape:
        tape.watch(C)
        S  = active.stress(0.5 * (C + tf.linalg.matrix_transpose(C)), data, False)[0]
    flat   = 2.0 * tape.batch_jacobian(S, C, experimental_use_pfor=False).numpy()
    tangent = np.einsum('eqABqCD->eqABCD', flat)
    _, D   = active.stress(C, data, True)
    np.testing.assert_allclose(D, tangent, atol=1.0e-12 * np.abs(tangent).max())
    # the definition, on the deformed directions
    f     /= np.linalg.norm(f, axis=1, keepdims=True)
    s     -= np.sum(s * f, axis=1, keepdims=True) * f
    s     /= np.linalg.norm(s, axis=1, keepdims=True)
    P      = np.zeros((nelem, 2, 3, 3))
    T      = np.arange(1.0, nelem + 1.0)[:, None] * np.linalg.norm(np.einsum('eqiA,eA->eqi', F, f), axis=-1)**3
    for part, d in zip(fractions, (f, s, np.cross(f, s))):
        Fd = np.einsum('eqiA,eA->eqi', F, d)
        g  = np.linalg.norm(Fd, axis=-1)**{'sqrt': -1, 'scaled': -2, 'constant': 0}[scaling]
        P += part * np.einsum('eq,eqi,eA->eqiA', T * g, Fd, d)
    np.testing.assert_allclose(np.einsum('eqiA,eqAB->eqiB', F, S), P, atol=1.0e-12 * np.abs(P).max())


def test_jacobian_with_an_active_stress():
    """Two fields and the tension of the calcium model, against finite differences."""
    mesh   = cube_mesh(3, 2, distort=0.04)
    nelem  = mesh.Elems()['Tetras'].shape[0]
    spaces = [FunctionSpace(mesh, {'order': 2, 'ncomp': 3}), FunctionSpace(mesh, {'order': 1})]
    model  = LandTension()
    one    = np.ones((nelem, 1))
    model.start(1.0 * one, 1.02 * one)
    form   = HyperelasticForm(NeoHooke({'mu': 2.0}), {'kappa': None, 'mixed': True})
    form.set_active_stress(ActiveStress(model, {'fibres': np.random.default_rng(5).standard_normal((nelem, 3))}))
    assembler = NonlinearAssembler(spaces, form)
    rng    = np.random.default_rng(0)
    U, V   = 0.02 * rng.standard_normal((assembler.size(), 1)), rng.standard_normal((assembler.size(), 1))
    JV     = scipy_jacobian(assembler, U) @ V
    h      = 1.0e-7
    diff   = (assembler.residual(U + h * V).numpy() - assembler.residual(U - h * V).numpy()) / (2.0 * h)
    assert np.abs(JV - diff).max() < 1.0e-5 * np.abs(diff).max()
    # the data of a new time replace the old ones
    before = assembler.residual(U).numpy()
    model.start(0.1 * one, 1.02 * one)
    assembler.update_element_data()
    assert np.abs(assembler.residual(U).numpy() - before).max() > 1.0e-2


def _cube(tension, mu=10.0, precond='lu'):
    """An incompressible cube that shortens freely along its fibres."""
    mesh   = cube_mesh(3, 1)
    solver = ElasticitySolver({'kappa': None, 'preconditioner': precond, 'toll': 1.0e-9, 'toll_rel': 0.0})
    solver.set_mesh(mesh)
    solver.set_material(NeoHooke({'mu': mu}))
    for i in range(3):
        solver.impose(lambda x, i=i: x[:, i] < 1.0e-9, 0.0, i)
    solver.set_active_stress(ActiveStress(tension, {'fibres': mesh.Fibres()}))
    return(solver)


@pytest.mark.parametrize('precond', ['lu', 'amg'])
def test_contraction_under_a_prescribed_tension(precond):
    """Balance of the axial force, mu (l - 1/l^2) + T = 0. Only planes of symmetry hold
    the cube: its displacement block is singular (uniform expansion), and the
    preconditioner must bear it."""
    solver = _cube(PrescribedTension(0.0, cube_mesh(3, 1).Elems()['Tetras'].shape[0]), precond=precond)
    solver._Active.Tension().set_tension(6.0)
    assert solver.advance(1.0)
    exact  = brentq(lambda l: 10.0 * (l - l**-2) + 6.0, 0.5, 1.0)
    np.testing.assert_allclose(solver.stretch(), exact, rtol=1.0e-9)
    assert max(solver.NonlinearSolver().linear_history()) <= 10


def test_a_contraction_with_inertia_is_of_second_order():
    """The cube with a density, under a tension that grows as sin^2, with the
    generalized-alpha method: the tension is the one between the two ends of the step
    (ActiveStress.set_interpolation). Measured orders, steps of 1/8, 1/16, 1/32 against
    1/128: 1.85 and 2.04; with the tension of the end of the step 0.79 and 1.10; Bossak
    1.70 and 1.97."""
    nelem = cube_mesh(3, 1).Elems()['Tetras'].shape[0]

    def run(steps):
        tension = PrescribedTension(0.0, nelem)
        solver  = _cube(tension)
        solver._rho, solver._time_scheme = 10.0, 'generalized_alpha'
        dt      = 1.0 / steps
        for n in range(1, steps + 1):
            tension.set_tension(6.0 * np.sin(0.5 * np.pi * n * dt)**2)
            assert solver.advance(dt)
        return(solver.displacement())
    reference = run(64)
    error     = [np.abs(run(steps) - reference).max() for steps in (8, 16)]
    print(error, np.log2(error[0] / error[1]))
    assert np.log2(error[0] / error[1]) > 1.8 and np.abs(reference).max() > 0.15


def test_a_free_contraction_follows_the_ode():
    """The calcium, the tension and the equilibrium together, against an ODE
    solver. Measured errors of the stretch over 120 ms: 0.033, 0.0079, 0.0019 and
    0.0006 with steps of 4, 2, 1 and 0.5 ms."""
    _, y     = _start()

    def balance(y):
        return(brentq(lambda l: 10.0 * (l - l**-2) + _tension(y, l), 0.3, 1.2, xtol=1.0e-14))

    # at rest the few bridges attached already shorten the cube: both start from
    # the distortions of length 1
    exact    = solve_ivp(lambda t, y: _rhs(t, y, balance(y)), (0.0, 60.0), y, method='LSODA', rtol=1.0e-9, atol=1.0e-11,
                         dense_output=True)
    error    = []
    for dt in (2.0, 1.0):
        solver = _cube(LandTension())
        found  = []
        for t in np.arange(dt, 60.0 + 0.5 * dt, dt):
            assert solver.advance(dt, _calcium(t))
            found.append(np.mean(solver.stretch()))
        reference = np.array([balance(exact.sol(t)) for t in np.arange(dt, 60.0 + 0.5 * dt, dt)])
        error.append(np.abs(np.array(found) - reference).max())
    print('stretch at the end', reference[-1], 'error', error)
    assert reference.min() < 0.9
    assert error[1] < 4.0e-3 and error[0] / error[1] > 1.8


def test_errors():
    with pytest.raises(ValueError, match='fibre direction'):
        ActiveStress(LandTension())
    fibres = np.ones((2, 3))
    with pytest.raises(ValueError, match='scaling'):
        ActiveStress(LandTension(), {'fibres': fibres, 'scaling': 'other'})
    with pytest.raises(ValueError, match='sheet'):
        ActiveStress(LandTension(), {'fibres': fibres, 'fractions': (1.0, 0.3, 0.0)})
    with pytest.raises(ValueError, match='length zero'):
        ActiveStress(LandTension(), {'fibres': 0.0 * fibres})
    with pytest.raises(ValueError, match='call start'):
        LandTension().point_data()
    solver = ElasticitySolver()
    solver.set_mesh(cube_mesh(3, 1))
    solver.set_material(NeoHooke())
    with pytest.raises(ValueError, match='no active stress'):
        solver.advance(1.0, 0.1)
