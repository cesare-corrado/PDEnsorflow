#!/usr/bin/env python
"""
    TimeScheme: velocity and acceleration of a solid from its displacement.

    W.L. Wood, M. Bossak, O.C. Zienkiewicz, "An alpha modification of Newmark's method",
    IJNME 15 (1980).
    J. Chung, G.M. Hulbert, "A time integration algorithm for structural dynamics with
    improved numerical dissipation: the generalized-alpha method", J. Appl. Mech. 60 (1993).
    S. Erlicher, L. Bonaventura, O.S. Bursi, "The analysis of the generalized-alpha method
    for non-linear dynamic problems", Comput. Mech. 28 (2002).
    J.C. Simo, N. Tarnow, "The discrete energy-momentum method. Conserving algorithms for
    nonlinear elastodynamics", ZAMP 43 (1992).

    Copyright 2022-2023 Cesare Corrado (c.corrado@imperial.ac.uk)
"""
import tensorflow as tf


class TimeScheme:
    """
    Class TimeScheme
    The equations are solved for w = (1 - af) u_new + af u_old, the displacement at the
    time t_old + (1 - af) dt. There the velocity is rate w + v0, and the acceleration of the
    equations is accel w + a0, with v0 and a0 known from the past. start(dt,u) gives the
    four of them, finish(w) moves on and returns u_new.

    With inertia, method 'bossak' (default): the method of Wood, Bossak and Zienkiewicz,
    af = 0, so w = u_new, and
        (1 - am) a_new + am a_old,   am = (rho_inf - 1) / (rho_inf + 1)
    in the place of the acceleration.
    Method 'generalized_alpha': the method of Chung and Hulbert,
        af = rho_inf / (rho_inf + 1),   am = (2 rho_inf - 1) / (rho_inf + 1),
    with the stress, the loads, the dashpots and the active tension of the configuration w
    (Erlicher et al. 2002), and the velocity (1 - af) v_new + af v_old in the dashpots. For
    a given rho_inf it damps the slow vibrations less than 'bossak'. With rho_inf = 1 it is
    the implicit mid-point rule: it keeps the angular momentum of a free hyperelastic body
    (Simo and Tarnow 1992), but not its energy, unless the material is linear (that needs
    the stress of their energy-momentum method): a spinning and stretching square of
    neo-Hookean material, which should keep its energy, changed it by 5.7e-3 at dt 0.05
    and 9.6e-4 at dt 0.025, to second order.
    Both are of second order with a constant dt, and with a dt that changes: the
    acceleration kept is that of the time t_old + (am - af) dt_old, and the next step
    needs the one of t_old + (am - af) dt, so it is moved by (am - af) (dt - dt_old) times
    its slope, (a_old - a_older) / dt_old. Without the move the displacement fell toward
    first order (steps of dt and dt/2 in turn, u'' + 0.3 u' + 4 u = sin t: orders 1.08
    for Bossak 0.5 and 1.17 for the generalized-alpha method 0.6, against 2.00 for both
    with it, and errors 19 and 8 times smaller at 1280 steps). With a constant dt the
    move is zero. rho_inf is the factor by which a step multiplies the fastest
    vibrations: 1 keeps them, 0 removes them.
    The first step after a rest uses the backward Euler method (af = am = 0), since the
    acceleration at the beginning is not known; the method is still of second order. The
    mid-point rule does not need it: there the old acceleration cancels, and its first step
    is like the others.

    Without inertia: the backward Euler method, of first order, for the viscous terms.
    """

    _METHODS = ('bossak', 'generalized_alpha')

    def __init__(self, inertia: bool, rho_inf: float = 0.5, method: str = 'bossak'):
        if not 0.0 <= rho_inf <= 1.0:
            raise ValueError('TimeScheme: rho_inf = {}, expected a value from 0 to 1'.format(rho_inf))
        if method not in self._METHODS:
            raise ValueError('TimeScheme: method is one of {}'.format(', '.join(self._METHODS)))
        self._inertia : bool     = inertia
        self._rho_inf : float    = rho_inf
        self._method : str       = method
        # the state at the beginning of the step; None when unknown
        self._u : tf.Tensor      = None
        self._v : tf.Tensor      = None
        self._a : tf.Tensor      = None
        # the acceleration that the last step kept from the one before (moved), and its dt:
        # the slope of the move to a new dt. None when unknown
        self._a_used : tf.Tensor = None
        self._dt_old : float     = None
        # the step in progress: dt, beta, keep, drift, a, rate, v0, af, known
        self._step : tuple       = None

    def method(self) -> str:
        """ method() returns 'bossak' or 'generalized_alpha' """
        return(self._method)

    def reset(self, velocity: tf.Tensor = None):
        """ reset(velocity) forgets the past: the next step starts with this velocity,
            zero by default """
        self._v      = velocity
        self._a      = None
        self._a_used = None
        self._dt_old = None

    def state(self) -> tuple:
        """ state() returns what set_state needs to go back to the present time """
        return((self._v, self._a, self._a_used, self._dt_old))

    def set_state(self, state: tuple):
        """ set_state(state) goes back to a time saved with state() """
        self._v, self._a, self._a_used, self._dt_old = state

    def velocity(self) -> tf.Tensor:
        """ velocity() returns the velocity at the end of the last step, None at rest """
        return(self._v)

    def acceleration(self) -> tf.Tensor:
        """ acceleration() returns the acceleration at the end of the last step, or None.
            With the mid-point rule (generalized_alpha, rho_inf = 1) it is the one at the
            middle of the step, (v_new - v_old) / dt: of second order there """
        return(self._a)

    def _parameters(self) -> tuple:
        """ af, am, gamma, beta of the next step """
        rho = self._rho_inf
        if not self._inertia or (self._a is None and (self._method == 'bossak' or rho < 1.0)):
            return((0.0, 0.0, 1.0, 1.0))
        if self._method == 'bossak':
            af, am = 0.0, (rho - 1.0) / (rho + 1.0)
        else:
            af, am = rho / (rho + 1.0), (2.0 * rho - 1.0) / (rho + 1.0)
        return((af, am, 0.5 - am + af, 0.25 * (1.0 - am + af)**2))

    def alpha_f(self) -> float:
        """ alpha_f() returns the af of the next step: 0 when w is u_new """
        return(self._parameters()[0])

    def start(self, dt: float, u: tf.Tensor) -> tuple:
        """ start(dt,u) begins a step from the displacement u; returns rate, v0, accel, a0 """
        self._u              = u
        v                    = tf.zeros_like(u) if self._v is None else self._v
        af, am, gamma, beta  = self._parameters()
        # the terms with the old acceleration vanish when it is not known
        a, keep         = (tf.zeros_like(u), 0.0) if self._a is None or not self._inertia else (self._a, 0.5 / beta - 1.0)
        known           = self._a is not None and self._inertia
        if known and self._a_used is not None and self._dt_old is not None and dt != self._dt_old and am != af:
            # the kept acceleration to the time of this dt (see the class); not stored, so
            # that a step solved again is not moved twice
            a = a + ((am - af) * (dt - self._dt_old) / self._dt_old) * (a - self._a_used)
        rate, accel     = gamma / (beta * dt), (1.0 - am) / (beta * dt * dt)
        # a_new = (u_new - u - dt v) / (beta dt^2) - keep a; v_new = rate u_new + v0 and
        # (1 - am) a_new + am a = accel u_new + a0
        drift           = u + dt * v
        v0              = v + dt * (1.0 - gamma - gamma * keep) * a - rate * drift
        a0              = (am - (1.0 - am) * keep) * a - accel * drift
        self._step      = (dt, beta, keep, drift, a, rate, v0, af, known)
        if af == 0.0:
            return(rate, v0, accel, a0)
        # u_new = (w - af u) / (1 - af): (1 - af) v_new + af v = rate w + v0_w
        return(rate, (1.0 - af) * v0 + af * v - (rate * af) * u,
               accel / (1.0 - af), a0 - (accel * af / (1.0 - af)) * u)

    def finish(self, w: tf.Tensor) -> tf.Tensor:
        """ finish(w) ends the step with the w found; returns the displacement u_new """
        dt, beta, keep, drift, a, rate, v0, af, known = self._step
        u       = w if af == 0.0 else (w - af * self._u) / (1.0 - af)
        old     = tf.zeros_like(u) if self._v is None else self._v
        self._v = rate * u + v0
        if not self._inertia:
            self._a = None
        elif self._method == 'generalized_alpha' and self._rho_inf == 1.0:
            # the mid-point rule: its steps need no old acceleration (its terms cancel), and
            # the formula below would give a_new + a_old after a first step that does not
            # know a_old, an error that never decays (-8.0 for -4.0 on u'' = -4 u). The
            # change of the velocity is the acceleration of the equations, at the middle
            self._a = (self._v - old) / dt
        else:
            self._a = (u - drift) / (beta * dt * dt) - keep * a
        # the slope of the next move: from the acceleration this step used, if it knew one
        self._a_used, self._dt_old = (a if known else None), dt
        return(u)
