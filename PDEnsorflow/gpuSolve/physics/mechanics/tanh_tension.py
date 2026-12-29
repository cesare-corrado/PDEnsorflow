#!/usr/bin/env python
"""
    TanhTension: an active tension that is a function of the time since the activation.

    S.A. Niederer, G. Plank, P. Chinchapatnam et al., "Length-dependent tension in the
    failing heart and the efficacy of cardiac resynchronization therapy",
    Cardiovasc. Res. 89 (2011), doi:10.1093/cvr/cvq318.

    Copyright 2022-2023 Cesare Corrado (c.corrado@imperial.ac.uk)
"""
import numpy as np
import tensorflow as tf
from gpuSolve.physics.mechanics.abstract_tension import AbstractTension


class TanhTension(AbstractTension):
    """
    Class TanhTension
    With ts = t - t_act - t_emd, the time since the activation less the
    electromechanical delay, and for 0 < ts < t_dur (0 elsewhere):
        T = Tpeak phi tanh^2(ts / tau_c) tanh^2((t_dur - ts) / tau_r)
    Without length dependence (ldOn 0) phi = 1 and tau_c = tau_c0. With it, at the
    stretch l of the fibre,
        phi   = alpha^4, alpha = (1 + tanh(ld (l - lambda_0))) / 2
        tau_c = tau_c0 + ld_up (1 - phi)
    These are the formulas, the names, the units (ms, kPa) and the defaults of the
    TanhStress plugin of the reference simulator, so that a parameter file means the
    same here. Its source holds two forms of phi; the fourth power of alpha is the one
    of its build: a single cell of it agrees with this class within 1e-5 kPa, in the
    tension and in its derivative, with and without length dependence.
    config: the parameters above, each a number or one value per element, and
      * 'activation': t_act (ms), one value per element (or one for all): the time of
        the upstroke, e.g. a map of the activation times. It may also be k values per
        element, shape (nelem,k), such as the times of its nodes: the tension of the
        element is then the mean of the k tensions, each with its own time, and each
        parameter may have k values per element as well. This is what the reference
        simulator does: it computes the tension at the nodes and interpolates it to the
        element centre. During the upstroke the mean of the tensions is larger than the
        tension at the mean time (tanh^2 is convex there). Without length dependence
        only (ldOn 0): with it, each point would need its own stretch;
      * 'cycle': the length of the cycle (ms); 0 (default) for one beat. With a cycle,
        each element activates again every cycle after its t_act.
    The time is that of the model: advance(dt) adds dt to it.
    """
    PARAMETERS = ('Tpeak', 'tau_c0', 'tau_r', 't_dur', 't_emd', 'lambda_0', 'ld', 'ld_up')

    def __init__(self, nelem: int, config: dict = None):
        self._nelem : int            = nelem
        self._Tpeak : float          = 100.0
        self._tau_c0 : float         = 40.0
        self._tau_r : float          = 110.0
        self._t_dur : float          = 550.0
        self._t_emd : float          = 15.0
        self._lambda_0 : float       = 0.7
        self._ld : float             = 5.0
        self._ld_up : float          = 500.0
        self._ldOn : int             = 0
        self._activation : np.ndarray = 0.0
        self._cycle : float          = 0.0
        self._time : float           = 0.0
        if config is not None:
            for attribute in self.__dict__.keys():
                if attribute[1:] in config.keys():
                    setattr(self, attribute, config[attribute[1:]])
        # the time of the beginning of a run (restart): the one given, or by set_time
        self._start_time : float     = float(self._time)
        if self._cycle < 0.0:
            raise ValueError('TanhTension: the cycle must not be negative')
        activation          = np.asarray(self._activation, dtype=np.float64)
        # the points of an element whose tensions are averaged (1: the element itself)
        self._points : int  = activation.shape[1] if activation.ndim == 2 else 1
        if self._points > 1 and self._ldOn:
            raise ValueError('TanhTension: {} activation times per element need ldOn 0'.format(self._points))
        self._values : dict = {name: self.__column(getattr(self, '_' + name), name) for name in self.PARAMETERS}
        self._activation    = self.__column(activation, 'activation')

    def __column(self, value, name: str) -> np.ndarray:
        """ value as one value per element and point, shape (nelem,points) """
        value = np.asarray(value, dtype=np.float64)
        if value.ndim == 2 and value.shape == (self._nelem, self._points):
            return(value.copy())
        value = value.ravel()
        if value.ndim == 2 or value.shape[0] not in (1, self._nelem):
            raise ValueError('TanhTension: {} has shape {} for {} elements and {} point(s) each'.format(
                name, np.shape(value), self._nelem, self._points))
        return(np.broadcast_to(value.reshape(-1, 1), (self._nelem, self._points)).copy())

    def time(self) -> float:
        """ time() returns the time of the model (ms) """
        return(self._time)

    def set_time(self, time: float):
        """ set_time(time) assigns the time of the model (ms), also that of the beginning
            of a run (restart) """
        self._time       = float(time)
        self._start_time = float(time)

    def restart(self):
        """ restart() goes back to the time of the beginning of the run: a new mesh kept the
            clock running (a tension of 9.9 kPa where a new run has 2.1) """
        self._time = self._start_time

    def points(self) -> int:
        """ points() returns the number of activation times of an element, whose
            tensions are averaged (1: one time per element) """
        return(self._points)

    def activation(self) -> np.ndarray:
        """ activation() returns the activation times (ms), shape (nelem,points) """
        return(self._activation)

    def set_activation(self, activation):
        """ set_activation(activation) assigns the activation times (ms): one value, one
            per element, or points() per element """
        self._activation = self.__column(activation, 'activation')

    def since(self) -> np.ndarray:
        """ since() returns ts, the time since the activation less the delay, shape
            (nelem,points); negative before the first activation """
        ts = self._time - self._activation - self._values['t_emd']
        if self._cycle > 0.0:
            ts = np.where(ts >= 0.0, np.mod(ts, self._cycle), ts)
        return(ts)

    def point_data(self) -> dict:
        if self._points > 1:
            # the mean of the tensions of the points: ts of one point means nothing for
            # the element, and without length dependence tension() reads tanh_T only
            return({'tanh_T': np.mean(self.__tension_at(self.since()), axis=1, keepdims=True)})
        data = {'tanh_ts': self.since()}
        if self._ldOn:
            data.update({'tanh_' + name: self._values[name] for name in self.PARAMETERS})
        else:
            # no dependence on the stretch: the tension of the step is a number per
            # element, computed once here rather than at each quadrature point
            data['tanh_T'] = self.__tension_at(self.since())
        return(data)

    def __tension_at(self, ts: np.ndarray) -> np.ndarray:
        v      = self._values
        inside = (ts > 0.0) & (ts < v['t_dur'])
        up     = np.tanh(np.where(inside, ts, 0.0) / v['tau_c0'])
        down   = np.tanh((v['t_dur'] - ts) / v['tau_r'])
        return(np.where(inside, v['Tpeak'] * up**2 * down**2, 0.0))

    def tension(self, stretch: tf.Tensor, data: dict, second: bool) -> tuple:
        if not self._ldOn:
            T = data['tanh_T'] * tf.ones_like(stretch)
            return(T, tf.zeros_like(stretch) if second else None)
        ts     = data['tanh_ts'] * tf.ones_like(stretch)
        inside = tf.logical_and(ts > 0.0, ts < data['tanh_t_dur'])
        ts     = tf.where(inside, ts, tf.zeros_like(ts))
        th     = tf.tanh(data['tanh_ld'] * (stretch - data['tanh_lambda_0']))
        alpha  = 0.5 * (1.0 + th)
        phi    = alpha**4
        tau_c  = data['tanh_tau_c0'] + data['tanh_ld_up'] * (1.0 - phi)
        up     = tf.tanh(ts / tau_c)
        down   = tf.tanh((data['tanh_t_dur'] - ts) / data['tanh_tau_r'])
        zero   = tf.zeros_like(stretch)
        T      = tf.where(inside, data['tanh_Tpeak'] * phi * up**2 * down**2, zero)
        if not second:
            return(T, None)
        dphi   = 2.0 * alpha**3 * data['tanh_ld'] * (1.0 - th**2)
        # d tau_c = -ld_up dphi, and d up = (1 - up^2) (-ts / tau_c^2) d tau_c
        dup    = (1.0 - up**2) * ts / tau_c**2 * data['tanh_ld_up'] * dphi
        dT     = data['tanh_Tpeak'] * down**2 * (dphi * up**2 + 2.0 * phi * up * dup)
        return(T, tf.where(inside, dT, zero))

    def advance(self, dt: float, calcium: np.ndarray):
        # the calcium plays no part: the activation times drive the tension
        self._time += float(dt)

    def state(self) -> tuple:
        # with the activation times: a set_activation after a step changed the reaction of
        # the step (0.68), and a failed step kept it
        return((self._time, self._activation))

    def set_state(self, state: tuple):
        self._time = state[0]
        if len(state) > 1:
            self._activation = state[1]
