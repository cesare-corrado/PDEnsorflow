"""Tier-1 tests of TanhTension, the tension of the fibres as a function of the time
since the activation (Niederer et al. 2011)."""
import numpy as np
import pytest
import tensorflow as tf
from nonlinear_helpers import cube_mesh
from scipy.optimize import brentq

from gpuSolve.physics import ElasticitySolver
from gpuSolve.physics.mechanics import ActiveStress, NeoHooke, TanhTension


def _tension(model, stretch, second=True):
    data = {k: tf.constant(v) for k, v in model.point_data().items()}
    T, dT = model.tension(tf.constant(stretch, dtype=tf.float64), data, second)
    return(T.numpy(), None if dT is None else dT.numpy())


def _formula(ts, l, Tpeak=100.0, tau_c0=40.0, tau_r=110.0, t_dur=550.0, lambda_0=0.7, ld=5.0, ld_up=500.0, ldOn=0):
    phi = (0.5 * (1.0 + np.tanh(ld * (l - lambda_0))))**4 if ldOn else 1.0
    tau = tau_c0 + ld_up * (1.0 - phi)
    if ts <= 0.0 or ts >= t_dur:
        return(0.0)
    return(Tpeak * phi * np.tanh(ts / tau)**2 * np.tanh((t_dur - ts) / tau_r)**2)


@pytest.mark.parametrize('ldOn', [0, 1])
def test_the_tension_is_the_formula(ldOn):
    activation = np.array([0.0, 30.0, 100.0])
    model      = TanhTension(3, {'activation': activation, 'ldOn': ldOn, 'Tpeak': [80.0, 100.0, 120.0]})
    stretch    = np.array([[0.95, 1.0], [1.05, 1.1], [1.0, 0.9]])
    for time in (0.0, 20.0, 150.0, 400.0, 700.0):
        model.set_time(time)
        T, _ = _tension(model, stretch)
        for e in range(3):
            for q in range(2):
                ref = _formula(time - activation[e] - 15.0, stretch[e, q], Tpeak=[80.0, 100.0, 120.0][e], ldOn=ldOn)
                assert abs(T[e, q] - ref) <= 1.0e-12 * max(1.0, ref)


def test_the_derivative_is_that_of_the_tension():
    model = TanhTension(2, {'activation': [0.0, 50.0], 'ldOn': 1})
    model.set_time(200.0)
    l     = np.array([[0.8, 1.0], [1.1, 1.2]])
    _, dT = _tension(model, l)
    h     = 1.0e-6
    Tp, _ = _tension(model, l + h, False)
    Tm, _ = _tension(model, l - h, False)
    np.testing.assert_allclose(dT, (Tp - Tm) / (2.0 * h), rtol=1.0e-7)
    assert np.abs(dT).min() > 1.0


def test_without_length_dependence_the_derivative_is_zero():
    model = TanhTension(1, {'activation': 0.0})
    model.set_time(200.0)
    T, dT = _tension(model, np.array([[0.9, 1.1]]))
    assert T[0, 0] == T[0, 1] > 50.0
    assert np.all(dT == 0.0)


def test_a_cycle_repeats_the_twitch_and_the_state_goes_back():
    model = TanhTension(1, {'activation': 10.0, 'cycle': 800.0})
    model.advance(200.0, None)
    first, _ = _tension(model, np.ones((1, 1)))
    saved    = model.state()
    model.advance(800.0, None)
    again, _ = _tension(model, np.ones((1, 1)))
    assert first[0, 0] > 50.0
    assert abs(again[0, 0] - first[0, 0]) <= 1.0e-12 * first[0, 0]
    model.set_state(saved)
    assert model.time() == 200.0


def test_wrong_inputs_are_refused():
    with pytest.raises(ValueError, match='for 3 elements'):
        TanhTension(3, {'activation': [0.0, 1.0]})
    with pytest.raises(ValueError, match='cycle'):
        TanhTension(1, {'cycle': -1.0})



def test_several_times_per_element_average_their_tensions():
    """With k activation times per element (its nodes) the tension is the mean of the k
    tensions, each with its own time and parameters; k equal times give the tension of one
    time; during the upstroke the mean is above the tension at the mean time. Length
    dependence and wrong shapes are refused."""
    times = np.array([[10.0, 20.0, 30.0, 40.0], [5.0, 5.0, 5.0, 5.0]])
    peaks = np.array([[100.0, 100.0, 25.0, 100.0], [60.0, 60.0, 60.0, 60.0]])
    model = TanhTension(2, {'activation': times, 'Tpeak': peaks, 't_emd': 15.0})
    single = TanhTension(2, {'activation': [25.0, 5.0], 'Tpeak': [100.0, 60.0], 't_emd': 15.0})
    assert model.points() == 4 and single.points() == 1
    for time in (40.0, 60.0, 200.0, 700.0):
        model.set_time(time)
        single.set_time(time)
        T, dT  = _tension(model, np.ones((2, 1)))
        expect = [np.mean([_formula(time - t - 15.0, 1.0, Tpeak=p) for t, p in zip(times[e], peaks[e])]) for e in range(2)]
        np.testing.assert_allclose(T[:, 0], expect, rtol=1.0e-12, atol=1.0e-14)
        assert np.all(dT == 0.0)
        # the second element has four equal times: the tension of one time
        np.testing.assert_allclose(T[1, 0], _tension(single, np.ones((2, 1)))[0][1, 0], rtol=1.0e-14)
    model.set_time(60.0)
    spread = TanhTension(1, {'activation': [[10.0, 20.0, 30.0, 40.0]], 't_emd': 15.0, 'time': 60.0})
    middle = TanhTension(1, {'activation': 25.0, 't_emd': 15.0, 'time': 60.0})
    assert _tension(spread, np.ones((1, 1)))[0][0, 0] > 1.05 * _tension(middle, np.ones((1, 1)))[0][0, 0]
    with pytest.raises(ValueError, match='ldOn 0'):
        TanhTension(2, {'activation': times, 'ldOn': 1})
    with pytest.raises(ValueError, match='point'):
        TanhTension(2, {'activation': times, 'Tpeak': np.ones((2, 3))})


def test_a_free_cube_shortens_to_the_balance_of_the_tension():
    """An incompressible cube free along its fibres: mu (l - 1/l^2) + T(l,t) = 0 at each
    time, with the length dependence, so the stretch passed to the tension is checked."""
    mesh   = cube_mesh(3, 1)
    nelem  = mesh.Elems()['Tetras'].shape[0]
    config = {'activation': 0.0, 'ldOn': 1, 'Tpeak': 8.0, 'lambda_0': 0.7}
    solver = ElasticitySolver({'kappa': None, 'preconditioner': 'lu', 'toll': 1.0e-9, 'toll_rel': 0.0})
    solver.set_mesh(mesh)
    solver.set_material(NeoHooke({'mu': 10.0}))
    for i in range(3):
        solver.impose(lambda x, i=i: x[:, i] < 1.0e-9, 0.0, i)
    solver.set_active_stress(ActiveStress(TanhTension(nelem, config), {'fibres': mesh.Fibres()}))
    for time in (50.0, 100.0, 150.0):
        assert solver.advance(50.0)
        ts    = time - 15.0
        exact = brentq(lambda l: 10.0 * (l - l**-2) + _formula(ts, l, Tpeak=8.0, ldOn=1), 0.5, 1.0)
        np.testing.assert_allclose(solver.stretch(), exact, rtol=1.0e-8)
    assert exact < 0.95
