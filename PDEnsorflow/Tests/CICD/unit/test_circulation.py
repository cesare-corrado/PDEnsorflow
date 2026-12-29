#!/usr/bin/env python
"""
    Tier-1 unit test for the circulation: Windkessel, CavityBorder, BorderedNewton and the
    cavities of ElasticitySolver joined to them.

    Copyright 2022-2023 Cesare Corrado (c.corrado@imperial.ac.uk)
"""
import os
os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '2')

import numpy as np
import pytest
from scipy.integrate import solve_ivp

from gpuSolve.entities.ellipsoidventricle import EllipsoidVentricle
from gpuSolve.physics import ElasticitySolver
from gpuSolve.physics.circulation import CircAdapt, Windkessel
from gpuSolve.physics.mechanics import ActiveStress, NeoHooke, PrescribedTension

WK = {'inflow_resistance': 0.05, 'atrial_pressure': 0.0, 'impedance': 0.2, 'resistance': 4.0, 'compliance': 30.0,
      'venous_pressure': 0.5, 'arterial_pressure': 8.0}


def test_windkessel_against_the_ode():
    """A cavity pressure that grows in time keeps the outflow valve open: p_c of second
    order."""
    p     = lambda t: 10.0 + 3.0 * np.sin(0.01 * t)
    Z, R, C, pv = WK['impedance'], WK['resistance'], WK['compliance'], WK['venous_pressure']
    exact = solve_ivp(lambda t, y: [((p(t) - y[0]) / Z - (y[0] - pv) / R) / C], (0.0, 100.0), [8.0],
                      rtol=1.0e-11, atol=1.0e-12).y[0, -1]
    error = []
    for n in (50, 100, 200):
        model = Windkessel({'cavities': [WK]})
        dt    = 100.0 / n
        for i in range(n):
            model.begin_step(i * dt, dt)
            while not model.check([p((i + 1) * dt)]):
                pass
            model.finish_step([p((i + 1) * dt)])
        assert model.valves()[1][0] and not model.valves()[0][0]
        error.append(abs(model.arterial_pressure()[0] - exact))
    print(error)
    assert min(np.log2(error[0] / error[1]), np.log2(error[1] / error[2])) > 1.9


def test_flow_and_valves():
    """The derivative of the mean flow against differences; each valve opens when the
    pressure behind it is the higher and closes when its flow goes back."""
    model = Windkessel({'cavities': [dict(WK, atrial_pressure=1.0), dict(WK, atrial_pressure=lambda t: 1.0 + 0.01 * t)]})
    model.begin_step(0.0, 2.0)
    assert not model.check([0.5, 9.0])
    in_open, out_open = model.valves()
    assert list(in_open) == [True, False] and list(out_open) == [False, True]
    assert model.check([0.5, 9.0])
    p, h  = np.array([0.5, 9.0]), 1.0e-6
    _, dQ = model.flow(p)
    for j in range(2):
        e = np.eye(2)[j] * h
        np.testing.assert_allclose((model.flow(p + e)[0] - model.flow(p - e)[0]) / (2.0 * h), dQ[:, j], rtol=1.0e-7)
    # the second cavity: its pressure falls below the arterial one, the flow goes back,
    # and below the atrial one
    assert not model.check([0.5, 0.2])
    assert list(model.valves()[1]) == [False, False] and list(model.valves()[0]) == [True, True]


def _ventricle(circulation, tension_of, **config):
    """ the small ventricle, on springs, with the cavity joined to the circulation and a
        tension of the fibres tension_of(t) """
    shape  = EllipsoidVentricle()
    mesh   = shape.mesh((4, 6, 2))
    solver = ElasticitySolver({'kappa': None, 'preconditioner': 'lu', **config})
    solver.set_mesh(mesh)
    solver.set_material(NeoHooke({'mu': 10.0}))
    solver.add_support(shape.base, {'stiffness': 1.0})
    solver.add_support(shape.epicardium, {'normal_stiffness': 1.0})
    centres = np.asarray(mesh.Pts())[mesh.Elems()['Tetras'][:, :4]].mean(axis=1)
    tension = PrescribedTension(0.0, centres.shape[0])
    solver.set_active_stress(ActiveStress(tension, {'fibres': shape.directions(centres)[0]}))
    cavity  = solver.add_cavity(shape.endocardium)
    solver.set_circulation(circulation)
    solver.finalize_for_run()
    rest    = cavity.volume(np.zeros((solver.space().nnodes(), 3)))

    def run(times):
        volume = [rest]
        for start, end in zip(times[:-1], times[1:]):
            tension.set_tension(tension_of(end))
            assert solver.advance(end - start, load=1.0)
            volume.append(solver.cavity_volumes()[0])
        return(np.array(volume))
    return(solver, run)


def test_filling_from_the_atrium():
    """The atrium at 1 kPa fills the ventricle through its valve, with a time constant of
    some 20 ms, towards the volume of the static inflation at 1 kPa; the volume gained is
    the integral of the inflow."""
    model       = Windkessel({'cavities': [dict(WK, atrial_pressure=1.0)]})
    solver, run = _ventricle(model, lambda t: 0.0)
    times       = np.arange(0.0, 100.0 + 1.0e-9, 10.0)
    volume      = run(times)
    history     = model.history()
    static      = ElasticitySolver({'kappa': None, 'preconditioner': 'lu'})
    shape       = EllipsoidVentricle()
    static.set_mesh(shape.mesh((4, 6, 2)))
    static.set_material(NeoHooke({'mu': 10.0}))
    static.add_support(shape.base, {'stiffness': 1.0})
    static.add_support(shape.epicardium, {'normal_stiffness': 1.0})
    static.add_cavity(shape.endocardium, 1.0)
    assert static.solve()
    target      = static.cavity_volumes()[0]
    inflow      = np.concatenate([[0.0], history['inflow'][:, 0]])
    gained      = np.cumsum(0.5 * (inflow[1:] + inflow[:-1]) * 10.0)
    print(volume, target, history['pressure'][:, 0])
    assert np.all(np.diff(volume) > 0.0) and np.all(history['inflow_open'][:, 0]) and not np.any(history['outflow_open'])
    assert abs(volume[-1] - target) < 0.03 * (target - volume[0])
    np.testing.assert_allclose(volume[1:] - volume[0], gained, rtol=1.0e-6)


@pytest.mark.parametrize('scheme', ['bossak', 'generalized_alpha'])
def test_isovolumic_contraction(scheme):
    """Both valves closed: the tension raises the pressure and the volume does not change
    (to the tolerance 1e-9 of the volume at rest), at the end of the step also with the
    generalized-alpha method."""
    model       = Windkessel({'cavities': [dict(WK, arterial_pressure=20.0)]})
    solver, run = _ventricle(model, lambda t: 0.5 * t, rho=1.0e-3, time_scheme=scheme)
    volume      = run(np.arange(0.0, 20.0 + 1.0e-9, 5.0))
    pressure    = model.history()['pressure'][:, 0]
    print(scheme, volume, pressure)
    assert not np.any(model.history()['inflow_open']) and not np.any(model.history()['outflow_open'])
    assert np.abs(volume - volume[0]).max() < 1.0e-8 * volume[0]
    assert np.all(np.diff(pressure) > 0.0) and pressure[-1] > 0.5


def test_circadapt_joined_to_a_ventricle():
    """The small ventricle as the left ventricle of the closed circulation: it fills from
    the atrium of zero dimension; its volume is that of the chamber of the model, and no
    blood is lost."""
    model       = CircAdapt({'cavities': ['LV'], 'substep': 2.0e-4})
    solver, run = _ventricle(model, lambda t: 0.0)
    blood       = model.blood_volume()
    volume      = run(np.arange(0.0, 3.0 + 1.0e-9, 1.0))
    history     = model.history()
    print(volume, history['volume'][:, 0], history['flow'][:, 2], model.blood_volume() - blood)
    assert np.all(np.diff(volume) > 0.0) and np.all(history['flow'][:, 2] > 0.0)
    assert np.abs(history['volume'][:, 0] - volume[1:]).max() < 1.0e-8 * volume[0]
    assert abs(model.blood_volume() - blood) < 1.0e-9 * blood


def test_the_chamber_takes_the_loaded_volume():
    """Loaded by solve before the first step (as the front end does), the cavity is larger
    than at rest; at the first step the chamber of the model takes its volume, on which
    the area of the chamber and so the flows depend, and they then follow the same flows."""
    model       = CircAdapt({'cavities': ['LV'], 'substep': 2.0e-4, 'pressures': [1.0]})
    solver, run = _ventricle(model, lambda t: 0.0)
    rest        = model.volumes()[0]
    cavity      = solver.cavities()[0]
    cavity.set_pressure(1.0)
    assert solver.solve()
    loaded      = solver.cavity_volumes()[0]
    assert loaded > 1.1 * rest and model.volumes()[0] == rest
    blood       = model.blood_volume()
    run(np.arange(0.0, 2.0 + 1.0e-9, 1.0))
    history     = model.history()
    print(rest, loaded, history['volume'][:, 0], solver.cavity_volumes())
    np.testing.assert_allclose(history['volume'][-1, 0], solver.cavity_volumes()[0], rtol=1.0e-8)
    # the blood of the model gained the inflation, and keeps it
    assert abs(model.blood_volume() - (blood + loaded - rest)) < 1.0e-9 * blood


def test_adaptive_linear_tolerance():
    """The isovolumic contraction with AMG and linear_toll 1e-10: with the tolerance of each
    linear solve chosen by the Newton method (the correction and the columns of the
    border alike), the same pressures, to the tolerance of the Newton method, in fewer
    linear iterations (measured: 323 against 1324, the pressures equal to 8 digits)."""
    pressures, iterations = [], []
    for adaptive in (False, True):
        model       = Windkessel({'cavities': [dict(WK, arterial_pressure=20.0)]})
        solver, run = _ventricle(model, lambda t: 0.5 * t, preconditioner='amg', linear_toll=1.0e-10,
                                 toll=1.0e-9, toll_rel=1.0e-8, adaptive_toll=adaptive)
        count       = 0
        # one step at a time, to add up the linear iterations of every step
        for start in (0.0, 5.0, 10.0, 15.0):
            run(np.array([start, start + 5.0]))
            count += sum(solver.NonlinearSolver().linear_history())
        pressures.append(model.history()['pressure'][:, 0])
        iterations.append(count)
        print(adaptive, pressures[-1], count)
    np.testing.assert_allclose(pressures[1], pressures[0], rtol=1.0e-6)
    assert iterations[1] < iterations[0]


def test_warm_columns():
    """The isovolumic contraction with the columns of the cavity started from those of the
    last Newton iteration: the same pressures, to the tolerance of the Newton method, in
    fewer linear iterations, and no more rebuilds of the preconditioner."""
    pressures, iterations, rebuilds = [], [], []
    for warm in (False, True):
        model       = Windkessel({'cavities': [dict(WK, arterial_pressure=20.0)]})
        solver, run = _ventricle(model, lambda t: 0.5 * t, preconditioner='amg', linear_toll=1.0e-10,
                                 toll=1.0e-9, toll_rel=1.0e-8, adaptive_toll=True, warm_columns=warm)
        assert solver.NonlinearSolver().warm_columns() is warm
        count, built = 0, 0
        for start in (0.0, 5.0, 10.0, 15.0):
            run(np.array([start, start + 5.0]))
            count += sum(solver.NonlinearSolver().linear_history())
            built += solver.NonlinearSolver().nprecond()
        pressures.append(model.history()['pressure'][:, 0])
        iterations.append(count)
        rebuilds.append(built)
        print(warm, pressures[-1], count, built)
    np.testing.assert_allclose(pressures[1], pressures[0], rtol=1.0e-6)
    assert iterations[1] < iterations[0]
    assert rebuilds[1] <= rebuilds[0]


def test_linear_predictor():
    """The isovolumic contraction and the ejection in steps of 1 ms, each Newton method
    started from the extrapolation of the last two steps (displacement and pressure):
    the same pressures, to the tolerance of the Newton method, in fewer Newton
    iterations."""
    pressures, iterations = [], []
    for predictor in ('constant', 'linear'):
        model       = Windkessel({'cavities': [dict(WK, arterial_pressure=4.0)]})
        solver, run = _ventricle(model, lambda t: 0.5 * t, preconditioner='lu', toll=1.0e-10, toll_rel=1.0e-9,
                                 predictor=predictor)
        assert solver.predictor() == predictor
        count = 0
        for start in np.arange(0.0, 12.0):
            run(np.array([start, start + 1.0]))
            count += solver.NonlinearSolver().niters()
        pressures.append(model.history()['pressure'][:, 0])
        iterations.append(count)
        print(predictor, pressures[-1][-3:], count)
    np.testing.assert_allclose(pressures[1], pressures[0], rtol=1.0e-6)
    assert iterations[1] < iterations[0]
    with pytest.raises(ValueError):
        solver.set_predictor('quadratic')


def test_the_mid_point_rule_does_not_make_the_cavity_pressure_oscillate():
    """With rho_inf = 1 the pressure at the end of a step, extrapolated from that of w,
    carried an error to the next step times -1: an isovolumic ventricle under a tension
    ramp went 1.198 -0.275 1.832 0.336 2.12 0.336 ... (steady value 1.186) and the negative
    pressure opened the inflow valve. The reaction of the step is that of its equations,
    with the cavity pressure of w (a free residual of 1.11 before)."""
    model = Windkessel({'cavities': [dict(WK, arterial_pressure=20.0)]})
    solver, run = _ventricle(model, lambda t: 0.5 * t if t < 12 else 6.0, rho=1.0e-3, time_scheme='generalized_alpha', rho_inf=1.0)
    run(np.arange(0.0, 21.0 + 1.0e-9, 3.0))
    history  = model.history()
    pressure = history['pressure'][:, 0]
    print('pressure of the mid-point rule', np.round(pressure, 3), 'inflow', np.round(history['inflow'][:, 0], 3))
    assert np.all(pressure > 0.0) and np.all(history['inflow'][:, 0] == 0.0)
    np.testing.assert_allclose(pressure[-3:], 1.185, atol=2.0e-3)
    # the first step goes from load 0 to 1: the solid felt the pressure of w at the load
    # of w, half of it, and the circulation saw twice the pressure (0.599)
    np.testing.assert_allclose(pressure[0], 0.300, atol=2.0e-3)
    free = solver.Assembler().free_mask().numpy()[:solver.space().size(), 0]
    R    = solver._solved_residual().numpy()[:solver.space().size(), 0]
    print('free residual of the reactions', np.abs(R * free).max())
    assert np.abs(R * free).max() < 1.0e-6


def test_one_flow_for_each_newton_iteration(monkeypatch):
    """residual() and diagonal() of a Newton iteration ask the circulation for the flows
    of the same pressures; CircAdapt computed them twice (an integration for each cavity
    and one more). The flows are kept until the pressures or the step change, and the
    results are the same. Not to the bit: two runs of the same code differ by one unit
    in the last place (4.5e-13 of 2399) in some processes, from the threaded kernels of
    TensorFlow on the CPU (with enable_op_determinism 24 runs were identical), and the
    comparison to the bit failed in 40% of the processes."""
    from gpuSolve.physics.circulation.cavity_border import CavityBorder

    def beat(cached):
        if not cached:
            monkeypatch.setattr(CavityBorder, '_flow', lambda self: self._Circulation.flow(self.end_pressures()))
        model       = CircAdapt({'cavities': ['LV'], 'substep': 2.0e-4})
        calls       = []
        flow        = model.flow
        model.flow  = lambda p: calls.append(1) or flow(p)
        solver, run = _ventricle(model, lambda t: 0.0)
        volume      = run(np.arange(0.0, 3.0 + 1.0e-9, 1.0))
        monkeypatch.undo()
        return(volume, len(calls))

    volume, calls = beat(True)
    again, before = beat(False)
    print('flow() calls with the kept flows', calls, 'without', before)
    np.testing.assert_allclose(volume, again, rtol=1.0e-13, atol=0.0)
    assert calls < 0.75 * before


@pytest.mark.parametrize('scheme', ['bossak', 'generalized_alpha'])
def test_a_failure_after_a_change_of_the_valves_keeps_the_last_step(scheme):
    """An attempt that converged, then check() changed the valves and the retry failed:
    the rates and the equations of the converged attempt stayed, and reaction() was not
    that of the last step (a residual of 3.7e-5 with Bossak, 0.62 with the
    generalized-alpha method)."""
    model       = Windkessel({'cavities': [dict(WK, atrial_pressure=1.0)]})
    solver, run = _ventricle(model, lambda t: 0.0, rho=1.0e-3, time_scheme=scheme, toll=1.0e-11, toll_rel=1.0e-12)
    run(np.arange(0.0, 20.0 + 1.0e-9, 10.0))
    before      = solver._solved_residual().numpy()
    calls       = {'find': 0, 'check': 0}
    find, check = solver._find, model.check

    def failing_find(*args, **kwargs):
        calls['find'] += 1
        return(False if calls['find'] == 2 else find(*args, **kwargs))

    def changing_check(pressures):
        calls['check'] += 1
        check(pressures)
        return(calls['check'] > 1)

    solver._find, model.check = failing_find, changing_check
    assert not solver.advance(5.0, load=1.0)
    solver._find, model.check = find, check
    after       = solver._solved_residual().numpy()
    print(scheme, 'attempts', calls, 'residual before', np.abs(before).max(), 'after', np.abs(after).max())
    assert calls == {'find': 2, 'check': 1}
    # equal up to the order of the sums on a GPU (4e-16)
    np.testing.assert_allclose(after, before, rtol=0.0, atol=1.0e-11)


@pytest.mark.parametrize('scheme', ['bossak', 'generalized_alpha'])
def test_an_error_after_the_circulation_took_the_step_keeps_the_last_one(scheme):
    """An error after the circulation took the step (in settle, an out-of-memory) left the
    cavity pressures of w and the state of that step: the free residual of the last one
    went from 1e-13 to 1.34."""
    model       = Windkessel({'cavities': [dict(WK, atrial_pressure=1.0)]})
    solver, run = _ventricle(model, lambda t: 0.0, rho=1.0e-3, time_scheme=scheme, toll=1.0e-11, toll_rel=1.0e-12)
    run(np.arange(0.0, 20.0 + 1.0e-9, 10.0))
    free        = solver.Assembler().free_mask().numpy()[:, 0]
    before      = solver._solved_residual().numpy()[:, 0]
    tension     = solver._Active.Tension()

    def broken(*args, **kwargs):
        raise MemoryError('out of memory')

    settle, tension.settle = tension.settle, broken
    with pytest.raises(MemoryError):
        solver.advance(10.0, load=1.0)
    tension.settle = settle
    after       = solver._solved_residual().numpy()[:, 0]
    print(scheme, 'free residual before', np.abs(before * free).max(), 'after', np.abs(after * free).max())
    np.testing.assert_allclose(after, before, rtol=0.0, atol=1.0e-11)
    assert solver.advance(10.0, load=1.0)


def test_the_cavity_keeps_its_geometry_for_each_shape_of_the_displacement():
    """The cavity keeps the geometry of the last displacement, but its callers give it as
    (n,1), (n,) and (nnodes,3): arrays of different shapes were never equal, and 22 of 34
    recomputations had the same values."""
    from gpuSolve.physics.mechanics import CavityVolume
    model       = Windkessel({'cavities': [dict(WK, atrial_pressure=1.0)]})
    solver, run = _ventricle(model, lambda t: 0.0, rho=1.0e-3)
    cavity      = solver._cavities[0]
    U           = np.linspace(0.0, 1.0e-3, cavity._nreal * 3)
    cavity._surface_loads(U[:, None])
    kept        = cavity._last
    for shape in ((-1,), (-1, 3)):
        cavity._surface_loads(U.reshape(shape))
        assert cavity._last is kept
    assert isinstance(cavity, CavityVolume)


def test_a_failed_try_gives_back_the_cavity_pressures():
    """When a try of a load did not converge, the next one started from the last
    solution but from the cavity pressure of the last iterate of the failed one."""
    circulation    = Windkessel({'cavities': [dict(WK, atrial_pressure=1.0)]})
    solver, run    = _ventricle(circulation, lambda t: 0.0, rho=1.0e-3, load_step=1.0)
    run(np.arange(0.0, 20.0 + 1.0e-9, 10.0))
    newton, starts = solver.NonlinearSolver(), []
    solve          = newton.solve

    def first_fails(U0):
        starts.append(solver.cavity_pressures().copy())
        if len(starts) > 1:
            return(solve(U0))
        keep = (newton._max_halvings, newton._maxiter)
        newton._max_halvings, newton._maxiter = 0, 1
        try:
            return(solve(U0))
        finally:
            newton._max_halvings, newton._maxiter = keep

    newton.solve   = first_fails
    assert solver.advance(10.0, load=1.5)
    print('cavity pressure at the start of the tries', starts)
    np.testing.assert_array_equal(starts[1], starts[0])


def _free_residual(solver) -> float:
    """ the largest residual of the equations of the last step on the free unknowns """
    residual = solver._solved_residual().numpy()[:, 0] * solver.Assembler().free_mask().numpy()[:, 0]
    return(float(np.abs(residual).max()))


@pytest.mark.parametrize('scheme', ['generalized_alpha', 'bossak'])
def test_a_second_set_up_keeps_the_circulation_where_the_step_left_it(scheme):
    """A second finalize_for_run put the rest volumes in the chambers of the circulation
    (187 mm3 off until the next step), and dropped the record that the circulation had
    taken the last step: a failed step after it forgot the pressures of w (a free residual
    of 0.65 with the generalized-alpha method)."""
    circulation = CircAdapt({'cavities': ['LV']})
    solver, run = _ventricle(circulation, lambda t: 0.0, rho=1.0e-3, time_scheme=scheme, rho_inf=0.5)
    run(np.arange(0.0, 20.0 + 1.0e-9, 10.0))
    volume      = circulation.volumes()[0]
    before      = _free_residual(solver)
    solver.finalize_for_run()
    assert circulation.volumes()[0] == volume and _free_residual(solver) <= before + 1.0e-12
    newton      = solver.NonlinearSolver()
    newton._maxiter, newton._max_halvings = 1, 0
    solver._min_load_step = 0.6
    assert not solver.advance(10.0, load=1.0)
    print(scheme, 'free residual of the last step after a failed one', before, _free_residual(solver))
    assert _free_residual(solver) <= before + 1.0e-12


def test_a_failed_try_from_the_prediction_gives_back_the_pressures_of_before_it():
    """With the linear predictor the cavities took the predicted pressures, and a failed
    try gave those back: the next try started from the last solution with them (0.880
    where the step began at 0.705)."""
    circulation    = Windkessel({'cavities': [dict(WK, atrial_pressure=1.0)]})
    solver, run    = _ventricle(circulation, lambda t: 0.0, rho=1.0e-3, load_step=1.0, predictor='linear')
    run(np.arange(0.0, 30.0 + 1.0e-9, 10.0))
    begin          = solver.cavity_pressures().copy()
    newton, starts = solver.NonlinearSolver(), []
    solve          = newton.solve

    def first_fails(U0):
        starts.append(solver.cavity_pressures().copy())
        if len(starts) > 1:
            return(solve(U0))
        keep = (newton._max_halvings, newton._maxiter)
        newton._max_halvings, newton._maxiter = 0, 1
        try:
            return(solve(U0))
        finally:
            newton._max_halvings, newton._maxiter = keep

    newton.solve   = first_fails
    assert solver.advance(10.0, load=1.5)
    print('pressures at the start, of the predicted try and of the next one', begin, starts[:2])
    assert not np.array_equal(starts[0], begin)
    np.testing.assert_array_equal(starts[1], begin)


def test_a_failed_set_up_of_the_circulation_is_not_ready():
    """A circulation for two cavities joined to one, or with Broyden: the set-up failed
    after it had marked the solver ready, and the next advance ran without the
    circulation (a cavity pressure of 0, no step in its history)."""
    for circulation, config in ((Windkessel({'cavities': [WK, WK]}), {}), (Windkessel({'cavities': [WK]}), {'nonlinear_solver': 'broyden'})):
        with pytest.raises(ValueError):
            _ventricle(circulation, lambda t: 0.0, rho=1.0e-3, **config)
    shape  = EllipsoidVentricle()
    solver = ElasticitySolver({'kappa': None, 'preconditioner': 'lu', 'rho': 1.0e-3})
    solver.set_mesh(shape.mesh((4, 6, 2)))
    solver.set_material(NeoHooke({'mu': 10.0}))
    solver.add_support(shape.base, {'stiffness': 1.0})
    solver.add_cavity(shape.endocardium)
    solver.set_circulation(Windkessel({'cavities': [WK, WK]}))
    for _ in range(2):
        with pytest.raises(ValueError, match='circulation for 2'):
            solver.advance(10.0, load=1.0)
    # an error in the set-up of the circulation itself, after that of the solid: the
    # next advance ran with the Newton method of the solid alone
    import gpuSolve.physics.elasticitySolver as elasticity
    solver.set_circulation(Windkessel({'cavities': [WK]}))
    bordered = elasticity.BorderedNewton

    def broken(*args, **kwargs):
        raise RuntimeError('no solver')
    elasticity.BorderedNewton = broken
    try:
        with pytest.raises(RuntimeError, match='no solver'):
            solver.finalize_for_run()
    finally:
        elasticity.BorderedNewton = bordered
    assert solver.advance(1.0, load=1.0)
    assert type(solver.NonlinearSolver()).__name__ == 'BorderedNewton'



def test_a_failed_try_from_the_prediction_at_a_constant_load_is_tried_again():
    """With a constant load a failed try from the linear prediction failed the step: the
    step of the load is 0, and halving it ended the steps. The try from the last
    solution comes next."""
    circulation = Windkessel({'cavities': [dict(WK, atrial_pressure=1.0)]})
    solver, run = _ventricle(circulation, lambda t: 0.0, rho=1.0e-3, load_step=1.0, predictor='linear')
    run(np.arange(0.0, 30.0 + 1.0e-9, 10.0))
    newton, calls = solver.NonlinearSolver(), []
    solve       = newton.solve

    def first_fails(U0):
        calls.append(1)
        if len(calls) > 1:
            return(solve(U0))
        keep = (newton._max_halvings, newton._maxiter)
        newton._max_halvings, newton._maxiter = 0, 1
        try:
            return(solve(U0))
        finally:
            newton._max_halvings, newton._maxiter = keep

    newton.solve = first_fails
    assert solver.advance(10.0, load=1.0)
    assert len(calls) == 2


def test_the_solve_of_a_solid_with_a_circulation_measures_the_energy():
    """With a circulation joined, solve() (no border) measured the residual in its line
    search, not the energy of the solid: four load steps of a bending cantilever failed."""
    solver, _ = _ventricle(Windkessel({'cavities': [WK]}), lambda t: 0.0, rho=1.0e-3)
    assert solver.NonlinearSolver().line_search_on() == 'energy'
