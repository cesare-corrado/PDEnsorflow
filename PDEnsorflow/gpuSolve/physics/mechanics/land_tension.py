#!/usr/bin/env python
"""
    LandTension: active tension of the human myocardium driven by the calcium.

    S. Land, S.-J. Park-Holohan, N.P. Smith, C.G. dos Remedios, J.C. Kentish,
    S.A. Niederer, "A model of cardiac contraction based on novel measurements of
    tension development in human cardiomyocytes", J. Mol. Cell. Cardiol. 106
    (2017) 68-83.

    Copyright 2022-2023 Cesare Corrado (c.corrado@imperial.ac.uk)
"""
import numpy as np
import tensorflow as tf
from gpuSolve.physics.mechanics.abstract_tension import AbstractTension


class LandTension(AbstractTension):
    """
    Class LandTension
    Calcium bound to troponin C, tropomyosin blocked (B) or not (U), and cross
    bridges before (W) and after (S) the power stroke, with their mean distortions
    Zw and Zs. With l the stretch of the fibre:

        Ta = h(l) Tref/rs ((Zs + 1) S + Zw W)
        h  = max(0, 1 + beta_0 (m + min(m, 0.87) - 1.87)),   m = min(l, 1.2)

    The calcium is in uM: multiply by 1000 that of a cell model in mM. The tension
    is in kPa and the time in ms. The calcium bound here is not taken from the cell
    model.

    The distortions follow dZ/dt = A dl/dt - c Z. For a stretch that goes from l0 to
    l at a constant rate during a step dt, the exact solution is
        Z = exp(-c dt) Z0 + A (1 - exp(-c dt)) / (c dt) (l - l0)
    advance() computes the first term and tension(l) adds the second: the bridges
    resist the change of length that the solid is computing. Without this stiffness
    the contraction oscillates and fails, whatever the time step. settle(l) stores
    the distortion at the end. The other states see the stretch l0 during the step,
    an error of first order in dt.
    """

    _STATE = ('TRPN', 'B', 'W', 'S', 'Zw', 'Zs')

    def __init__(self, config: dict = None):
        self._Tref : float     = 120.0
        # troponin: half activation (uM) at the reference length, and its change
        # with the length
        self._ca50 : float     = 0.805
        self._beta_1 : float   = -2.4
        self._n_TRPN : float   = 2.0
        self._k_TRPN : float   = 0.1
        # tropomyosin
        self._TRPN50 : float   = 0.35
        self._n_Tm : float     = 5.0
        self._k_u : float      = 1.0
        # cross bridges; r_s and r_w are the steady duty ratios at full activation
        self._k_uw : float     = 0.182
        self._k_ws : float     = 0.012
        self._r_w : float      = 0.5
        self._r_s : float      = 0.25
        self._gamma_s : float  = 0.0085
        self._gamma_w : float  = 0.615
        self._phi : float      = 2.23
        self._A_eff : float    = 25.0
        # overlap of the filaments
        self._beta_0 : float   = 2.3
        # largest step (ms) of the integration of the states
        self._max_dt : float   = 0.05
        if config is not None:
            for attribute in self.__dict__.keys():
                if attribute[1:] in config.keys():
                    setattr(self, attribute, config[attribute[1:]])
        free               = 1.0 - self._r_s
        self._k_wu : float = self._k_uw * (1.0 / self._r_w - 1.0) - self._k_ws
        self._k_su : float = self._k_ws * self._r_w * (1.0 / self._r_s - 1.0)
        self._k_b : float  = self._k_u * self._TRPN50**self._n_Tm / (free - free * self._r_w)
        self._A : float    = self._A_eff * self._r_s / (free * self._r_w + self._r_s)
        self._c_w : float  = self._phi * self._k_uw * (1.0 - self._r_w) / self._r_w
        self._c_s : float  = self._phi * self._k_ws * free * self._r_w / self._r_s
        self._state : tuple        = None
        self._calcium : tf.Tensor  = None
        self._stretch : np.ndarray = None
        # what is left, at the end of the step, of the distortion made during it:
        # Zw and Zs; 1 for a sudden change of length
        self._kept : tuple         = (1.0, 1.0)

    # ---- rates ---------------------------------------------------------------
    def _bound_calcium(self, calcium: tf.Tensor, stretch: tf.Tensor) -> tf.Tensor:
        """ rate of binding over rate of release """
        ca50 = self._ca50 + self._beta_1 * (tf.minimum(stretch, 1.2) - 1.0)
        return((calcium / ca50)**self._n_TRPN)

    def _blocking(self, TRPN: tf.Tensor) -> tuple:
        """ the rates U -> B and B -> U """
        half = 0.5 * self._n_Tm
        return(self._k_b * tf.minimum(TRPN**(-half), 100.0), self._k_u * TRPN**half)

    def start(self, calcium: np.ndarray, stretch: np.ndarray):
        """ start(calcium,stretch): the steady state, in closed form """
        calcium, stretch = [tf.constant(np.asarray(v), dtype=tf.float64) for v in (calcium, stretch)]
        bound   = self._bound_calcium(calcium, stretch)
        TRPN    = bound / (1.0 + bound)
        kb, ku  = self._blocking(TRPN)
        w       = self._k_uw / (self._k_wu + self._k_ws)
        s       = w * self._k_ws / self._k_su
        U       = ku / (ku * (1.0 + w + s) + kb)
        W, Q    = w * U, s * U
        self._state   = (TRPN, 1.0 - U - W - Q, W, Q, tf.zeros_like(U), tf.zeros_like(U))
        self._calcium = calcium
        self._stretch = stretch.numpy()
        self._kept    = (1.0, 1.0)

    @tf.function(reduce_retracing=True)
    def _integrate(self, state: tuple, ca0: tf.Tensor, ca1: tf.Tensor, stretch: tf.Tensor,
                   dt: tf.Tensor, nsteps: tf.Tensor) -> tuple:
        """ nsteps steps of dt. Every state decays at a known rate towards a known
            value while the others are held: that is integrated exactly, which is
            stable for any step (Rush-Larsen). The rates are those at half the step,
            found in the same way, so the error is of second order """
        none = tf.zeros_like(ca0)
        c_w  = self._c_w * tf.ones_like(ca0)
        c_s  = self._c_s * tf.ones_like(ca0)

        def relax(state, step, at, calcium):
            """ state after step, with the rates of the state `at` """
            TRPN, B, W, Q, Zw, Zs = at
            bound  = self._k_TRPN * self._bound_calcium(calcium, stretch)
            kb, ku = self._blocking(TRPN)
            lost_w = self._k_wu + self._k_ws + self._gamma_w * tf.abs(Zw)
            lost_s = self._k_su + self._gamma_s * tf.maximum(tf.maximum(Zs, -Zs - 1.0), 0.0)
            rates  = ((bound, bound + self._k_TRPN), (kb * (1.0 - W - Q), kb + ku),
                      (self._k_uw * (1.0 - B - Q), self._k_uw + lost_w), (self._k_ws * W, lost_s),
                      (none, c_w), (none, c_s))
            return(tuple(gain / loss + (y - gain / loss) * tf.exp(-step * loss) for y, (gain, loss) in zip(state, rates)))
        change = (ca1 - ca0) / tf.cast(nsteps, dt.dtype)
        for k in tf.range(nsteps):
            ca    = ca0 + tf.cast(k, dt.dtype) * change
            half  = relax(state, 0.5 * dt, state, ca + 0.25 * change)
            state = relax(state, dt, half, ca + 0.5 * change)
        return(state)

    def advance(self, dt: float, calcium: np.ndarray):
        if self._state is None:
            raise ValueError('LandTension: no state; call start')
        calcium       = tf.constant(np.asarray(calcium), dtype=tf.float64)
        nsteps        = max(1, int(np.ceil(dt / self._max_dt - 1.0e-9)))
        self._state   = self._integrate(self._state, self._calcium, calcium, tf.constant(self._stretch, dtype=tf.float64),
                                        tf.constant(dt / nsteps, dtype=tf.float64), tf.constant(nsteps))
        self._calcium = calcium
        self._kept    = tuple(-np.expm1(-c * dt) / (c * dt) for c in (self._c_w, self._c_s))

    def settle(self, stretch: np.ndarray):
        TRPN, B, W, Q, Zw, Zs = self._state
        change        = self._A * (np.asarray(stretch, dtype=np.float64) - self._stretch)
        self._state   = (TRPN, B, W, Q, Zw + self._kept[0] * change, Zs + self._kept[1] * change)
        self._stretch = np.asarray(stretch, dtype=np.float64)
        self._kept    = (1.0, 1.0)

    def state(self) -> tuple:
        return((self._state, self._calcium, self._stretch, self._kept))

    def set_state(self, state: tuple):
        self._state, self._calcium, self._stretch, self._kept = state

    def states(self) -> dict:
        """ states() returns the state variables by name """
        return({name: value.numpy() for name, value in zip(self._STATE, self._state)})

    # ---- tension ---------------------------------------------------------------
    def point_data(self) -> dict:
        if self._state is None:
            raise ValueError('LandTension: no state; call start')
        _, _, W, Q, Zw, Zs = self._state
        scale = self._Tref / self._r_s
        return({'active_T': (scale * ((Zs + 1.0) * Q + Zw * W)).numpy(),
                'active_K': (scale * self._A * (self._kept[1] * Q + self._kept[0] * W)).numpy(),
                'active_L': self._stretch})

    def tension(self, stretch: tf.Tensor, data: dict, second: bool) -> tuple:
        m      = tf.minimum(stretch, 1.2)
        h      = 1.0 + self._beta_0 * (m + tf.minimum(m, 0.87) - 1.87)
        on     = tf.cast(h > 0.0, stretch.dtype)
        bridge = data['active_T'] + data['active_K'] * (stretch - data['active_L'])
        if not second:
            return(on * h * bridge, None)
        dh     = self._beta_0 * (tf.cast(stretch < 1.2, stretch.dtype) + tf.cast(stretch < 0.87, stretch.dtype))
        return(on * h * bridge, on * (dh * bridge + h * data['active_K']))
