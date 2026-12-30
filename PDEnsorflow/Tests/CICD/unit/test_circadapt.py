#!/usr/bin/env python
"""
    Unit tests of CircAdapt: the closed circulation, alone and with a cavity whose pressure
    is given from outside.

    Copyright 2022-2023 Cesare Corrado (c.corrado@imperial.ac.uk)
"""
import numpy as np
import pytest
from gpuSolve.physics.circulation import CircAdapt


def _alone(duration: float, record: float, substep: float = 2.0e-4, impedance: bool = True) -> CircAdapt:
    model = CircAdapt({'cavities': [], 'substep': substep, 'chamber_impedance': impedance})
    model.advance(duration, record)
    return(model)


def test_the_blood_is_conserved():
    model = CircAdapt({'cavities': [], 'substep': 2.0e-4})
    start = model.blood_volume()
    model.advance(300.0, 10.0)
    history = model.history()
    total   = history['volume'].sum(axis=1)
    print(start, total.min(), total.max())
    assert np.abs(total - start).max() < 1.0e-12 * start
    # as in the run of the reference's tool from the same start (TriSeg off, no
    # pericardium): the ventricle starts above its atrium, so the mitral valve stays
    # closed, and the aortic valve opens at 255 ms (here 249 ms); when the left atrium
    # contracts, blood flows back into the pulmonary veins (to -433 mL/s; here -331)
    mitral, aortic, venous = history['flow'][:, 2], history['flow'][:, 0], history['flow'][:, 5]
    assert mitral.max() == 0.0
    assert 240.0 < history['time'][np.flatnonzero(aortic > 1.0)[0]] < 260.0
    assert venous.min() < -200.0


def test_the_integration_converges():
    """Classical Runge-Kutta, but the valves open and close inside a substep: the error
    falls, at an uneven rate (the largest is in the LV just after the aortic valve opens,
    where it depends on where the opening falls in the substep). Measured: 6.7e-6,
    2.1e-6, 1.8e-6, 4.1e-8 kPa."""
    exact  = _alone(300.0, 10.0, 2.5e-5).history()['pressure']
    errors = [np.abs(_alone(300.0, 10.0, h).history()['pressure'] - exact).max() for h in (4.0e-4, 2.0e-4, 1.0e-4, 5.0e-5)]
    print(errors)
    assert errors[0] < 1.0e-4 and all(b <= a for a, b in zip(errors, errors[1:])) and errors[-1] < 0.1 * errors[0]


def test_a_cavity_given_from_outside_follows_the_flows():
    """The left ventricle as a cavity of a solid that has the pressure of the ventricle of
    zero dimension: the volume of the cavity follows that of the ventricle, and the mean
    outflow of a step is the volume lost in it. A cavity has no wave impedance: the
    chambers of the model alone have none either."""
    dt      = 0.5
    alone   = _alone(250.0, dt, impedance=False)
    history = alone.history()
    # the pressure of the ventricle alone at the beginning
    pressure = np.concatenate([[CircAdapt({'cavities': []})._rhs(0.0, CircAdapt({'cavities': []})._y[None, :], np.zeros((1, 0)))[1][0, 0] / 1.0e3],
                               history['pressure'][:, 0]])
    model    = CircAdapt({'cavities': ['LV'], 'substep': 2.0e-4, 'pressures': [pressure[0]], 'chamber_impedance': False})
    volumes  = []
    for n in range(history['time'].shape[0]):
        model.begin_step(n * dt, dt)
        before  = model.volumes()[0]
        Q, dQ   = model.flow(np.array([pressure[n + 1]]))
        model.finish_step(np.array([pressure[n + 1]]))
        assert abs(before - Q[0] * dt - model.volumes()[0]) < 1.0e-9 * before
        volumes.append(model.volumes()[0])
    error = np.abs(np.array(volumes) - history['volume'][:, 0]).max()
    print(error, np.ptp(history['volume'][:, 0]))
    # the pressure of the solid is linear in a step: an error of second order in dt
    assert error < 1.0e-3 * np.ptp(history['volume'][:, 0])
    assert np.abs(model.history()['volume'].sum(axis=1) - alone.blood_volume()).max() < 1.0e-9 * alone.blood_volume()


def test_the_derivative_of_the_flow():
    model = CircAdapt({'cavities': ['LV', 'RV'], 'substep': 2.0e-4})
    model.set_time(120.0)
    p     = np.array([1.2, 0.4])
    model.begin_step(120.0, 5.0)
    Q, dQ = model.flow(p)
    for j in range(2):
        e     = np.zeros(2)
        e[j]  = 1.0e-4
        exact = (model.flow(p + e)[0] - model.flow(p - e)[0]) / 2.0e-4
        print(dQ[:, j], exact)
        assert np.allclose(dQ[:, j], exact, rtol=1.0e-4, atol=1.0e-6 * np.abs(dQ).max())
    # the ventricles fill: more pressure, less inflow
    assert dQ[0, 0] > 0.0 and dQ[1, 1] > 0.0


def test_state_goes_back():
    model = CircAdapt({'cavities': ['LV'], 'substep': 2.0e-4})
    model.set_cavity_volumes([100.0e3])
    saved = model.state()
    model.begin_step(0.0, 5.0)
    model.flow(np.array([1.0]))
    model.finish_step(np.array([1.0]))
    first = model.volumes().copy()
    model.set_state(saved)
    assert len(model.history()['time']) == 0
    model.begin_step(0.0, 5.0)
    model.finish_step(np.array([1.0]))
    assert np.array_equal(model.volumes(), first)


@pytest.mark.parametrize('config', [{'cavities': ['LX']}, {'cavities': ['LV', 'LV']}, {'parameters': {'heart_rate': 1.0}},
                                    {'parameters': {'valve_leak_area': [0.0, 0.0, 0.0, 0.0, 600.0e-6, 0.0]}}])
def test_errors(config):
    with pytest.raises(ValueError):
        CircAdapt(config)


def test_advance_needs_no_cavity():
    with pytest.raises(ValueError):
        CircAdapt({'cavities': ['LV']}).advance(1.0)


def test_one_valve_length_for_all_valves():
    """By default every valve has the length 22.36 mm (the square root of 500 mm^2) in its
    inertance, the one that matches the reference's tool; a length per valve, given as a
    parameter, changes the flows."""
    def run(config):
        model = CircAdapt({'cavities': [], 'substep': 2.0e-4, **config})
        model.advance(300.0, 10.0)
        return(model.history()['flow'])
    default  = run({})
    explicit = run({'parameters': {'valve_length': [np.sqrt(500.0e-6)] * 6}})
    own      = run({'parameters': {'valve_length': list(np.sqrt([500.0e-6, 500.0e-6, 750.0e-6, 750.0e-6, 500.0e-6, 500.0e-6]))}})
    print(np.abs(explicit - default).max(), np.abs(own - default).max())
    np.testing.assert_allclose(explicit, default, rtol=0.0, atol=1.0e-9 * np.abs(default).max())
    assert np.abs(own - default).max() > 1.0e-3 * np.abs(default).max()


def test_a_cycle_length_scales_the_activation_of_the_ventricles():
    """The reference's tool scales the activation of the ventricles with the cycle (0.425 s
    is half of 0.85 s). At a cycle of 0.6 s its left ventricle peaks at 114.1 mmHg; with
    the activation of 0.85 s kept, the peak here was 102.2 mmHg, and is now 113.5."""
    model = CircAdapt({'cavities': [], 'parameters': {'cycle_length': 0.6}})
    np.testing.assert_allclose(model._values['activation_time'][:2], 0.3)
    given = CircAdapt({'cavities': [], 'parameters': {'cycle_length': 0.6, 'activation_time': [0.4, 0.4, 0.15, 0.15]}})
    np.testing.assert_allclose(given._values['activation_time'][:2], 0.4)
    model.advance(3000.0, 1.0)
    history = model.history()
    last    = history['time'] > 2400.0
    peak    = history['pressure'][last, 0].max() * 1.0e3 / 133.322368
    print('peak pressure of the left ventricle at a cycle of 0.6 s', peak, 'mmHg')
    assert abs(peak - 114.1) < 3.0


def test_the_resistance_factors_lower_the_flows_as_in_the_reference_tool():
    """q = q_ref (dp / (r dp_ref))^k. With the factors 2 (systemic) and 1.5 (pulmonary)
    the reference's tool starts with 42.075 and 28.375 mL/s through the two beds; the
    factor on the drop instead gave 168.3 and 143.7 mL/s."""
    model = CircAdapt({'cavities': [], 'parameters': {'resistance_factor': [2.0, 1.5]}})
    y     = model._y[None, :]
    pt    = model._tubes(y[:, 4:8])[0]
    flow  = model._periphery(pt[:, :2] - pt[:, 2:])[0] * 1.0e6
    print('flows through the beds at the start', flow, 'mL/s')
    np.testing.assert_allclose(flow, [42.075, 28.375], atol=0.01)


@pytest.mark.parametrize('area', [400.0e-6, 600.0e-6])
def test_the_venous_orifices_are_open_both_ways_whatever_their_area(area):
    """Without a valve_leak_area the leak of SO and PO is their whole area: a fixed
    500 mm^2 refused a smaller orifice and closed part of a larger one."""
    model = CircAdapt({'cavities': [], 'parameters': {'valve_area': [500.0e-6, 500.0e-6, 750.0e-6, 750.0e-6, area, area]}})
    np.testing.assert_allclose(model._values['valve_leak_area'], [0.0, 0.0, 0.0, 0.0, area, area])


def test_the_pericardium():
    """eqs. A.29-A.31 of Augustin et al.: p_ref (V/V_ref)^k on the chambers of zero
    dimension, with V the blood and the walls of the four chambers and the septum; off by
    default (no change), and none on a cavity of the solid."""
    from gpuSolve.physics.circulation.circadapt import PERICARDIUM_PRESSURE
    V   = np.array([[120.0e-6, 90.0e-6, 60.0e-6, 50.0e-6]])
    Lsc = np.full((1, 4), 1.9)
    C   = np.full((1, 4), 0.3)
    off = CircAdapt({'cavities': ['LV']})
    on  = CircAdapt({'cavities': ['LV'], 'parameters': {'pericardium_pressure': PERICARDIUM_PRESSURE}})
    total = V.sum() + 169.0e-6 + 41.0e-6
    expected = PERICARDIUM_PRESSURE * (total / 500.0e-6)**10
    added = on._chambers(V, Lsc, C)[0] - off._chambers(V, Lsc, C)[0]
    np.testing.assert_allclose(added, [[0.0, expected, expected, expected]], rtol=1.0e-12, atol=0.0)
    # alone, the blood is still conserved and the chambers fill less
    runs = []
    for model in (CircAdapt({'cavities': []}), CircAdapt({'cavities': [], 'parameters': {'pericardium_pressure': 50.0 * PERICARDIUM_PRESSURE}})):
        blood = model.blood_volume()
        model.advance(850.0)
        np.testing.assert_allclose(model.blood_volume(), blood, rtol=1.0e-12)
        runs.append(model.volumes()[:4].sum())
    assert runs[1] < runs[0]


def test_triseg():
    """TriSeg (Augustin et al., Appendix A.4): at the start the tensions balance at the
    junction and the strains and pressures are those of the reference's tool (TriSeg on, at
    t = 0: fibre strain LV -0.031, RV -0.062, septum -0.028; LV 3.68 and RV 0.76 mmHg);
    the blood is conserved; a ventricle of the solid is refused."""
    model = CircAdapt({'cavities': [], 'triseg': True})
    Tx, Ty, Vm, Ls, _ = model._walls(model._y[None, :], model._y[None, 22:24])
    scale = np.abs(Tx).max()
    assert abs(Tx.sum()) < 1.0e-8 * scale and abs(Ty.sum()) < 1.0e-8 * scale
    np.testing.assert_allclose(np.log(Ls[0] / 2.0), [-0.031, -0.062, -0.028], atol=1.5e-3)
    _, p = model._rhs(0.0, model._y[None, :], np.zeros((1, 0)))
    np.testing.assert_allclose(p[0, :2] / 133.322368, [3.68, 0.76], atol=0.06)
    blood = model.blood_volume()
    model.advance(100.0, 10.0)
    np.testing.assert_allclose(model.blood_volume(), blood, rtol=1.0e-12)
    for cavities in (['LV'], ['RV']):
        with pytest.raises(ValueError, match='TriSeg'):
            CircAdapt({'cavities': cavities, 'triseg': True})
