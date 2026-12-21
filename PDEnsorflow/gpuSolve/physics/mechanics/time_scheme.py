#!/usr/bin/env python
"""
    TimeScheme: velocity and acceleration of a solid from its displacement.

    W.L. Wood, M. Bossak, O.C. Zienkiewicz, "An alpha modification of Newmark's method",
    IJNME 15 (1980).
    J. Chung, G.M. Hulbert, "A time integration algorithm for structural dynamics with
    improved numerical dissipation: the generalized-alpha method", J. Appl. Mech. 60 (1993).

    Copyright 2022-2023 Cesare Corrado (c.corrado@imperial.ac.uk)
"""
import tensorflow as tf


class TimeScheme:
    """
    Class TimeScheme
    The equations are solved for the displacement u at the end of the step. There the
    velocity is rate u + v0, and the acceleration of the equations is accel u + a0, with v0
    and a0 known from the past. start(dt,u) gives the four of them, finish(u) moves on.

    With inertia: the method of Wood, Bossak and Zienkiewicz, the generalised-alpha method
    with every force at the end of the step (alpha_f = 0) and
        (1 - am) a_new + am a_old,   am = (rho_inf - 1) / (rho_inf + 1)
    in the place of the acceleration. It is of second order. Stress, loads, active tension
    and, for an incompressible solid, J = 1 all hold at the same time, that of u.
    rho_inf is the factor by which a step multiplies the fastest vibrations: 1 keeps
    them (trapezoidal rule), 0 removes them.
    The first step after a rest uses the backward Euler method, since the acceleration at
    the beginning is not known; the method is still of second order.

    Without inertia: the backward Euler method, of first order, for the viscous terms.
    """

    def __init__(self, inertia: bool, rho_inf: float = 0.5):
        if not 0.0 <= rho_inf <= 1.0:
            raise ValueError('TimeScheme: rho_inf = {}, expected a value from 0 to 1'.format(rho_inf))
        self._inertia : bool     = inertia
        self._rho_inf : float    = rho_inf
        # the state at the beginning of the step; None when unknown
        self._u : tf.Tensor      = None
        self._v : tf.Tensor      = None
        self._a : tf.Tensor      = None
        # the step in progress: dt, gamma, beta and the four quantities of start
        self._step : tuple       = None

    def reset(self, velocity: tf.Tensor = None):
        """ reset(velocity) forgets the past: the next step starts with this velocity,
            zero by default """
        self._v = velocity
        self._a = None

    def velocity(self) -> tf.Tensor:
        """ velocity() returns the velocity at the end of the last step, None at rest """
        return(self._v)

    def acceleration(self) -> tf.Tensor:
        """ acceleration() returns the acceleration at the end of the last step, or None """
        return(self._a)

    def start(self, dt: float, u: tf.Tensor) -> tuple:
        """ start(dt,u) begins a step from the displacement u; returns rate, v0, accel, a0 """
        self._u = u
        v       = tf.zeros_like(u) if self._v is None else self._v
        if not self._inertia or self._a is None:
            # the terms with the old acceleration vanish
            am, gamma, beta = 0.0, 1.0, 1.0
            a, keep         = tf.zeros_like(u), 0.0
        else:
            am              = (self._rho_inf - 1.0) / (self._rho_inf + 1.0)
            gamma, beta     = 0.5 - am, 0.25 * (1.0 - am)**2
            a, keep         = self._a, 0.5 / beta - 1.0
        rate, accel     = gamma / (beta * dt), (1.0 - am) / (beta * dt * dt)
        # a_new = (u_new - u - dt v) / (beta dt^2) - keep a
        drift           = u + dt * v
        v0              = v + dt * (1.0 - gamma - gamma * keep) * a - rate * drift
        a0              = (am - (1.0 - am) * keep) * a - accel * drift
        self._step      = (dt, beta, keep, drift, a, rate, v0)
        return(rate, v0, accel, a0)

    def finish(self, u: tf.Tensor):
        """ finish(u) ends the step with the displacement found """
        dt, beta, keep, drift, a, rate, v0 = self._step
        self._v = rate * u + v0
        self._a = (u - drift) / (beta * dt * dt) - keep * a if self._inertia else None
