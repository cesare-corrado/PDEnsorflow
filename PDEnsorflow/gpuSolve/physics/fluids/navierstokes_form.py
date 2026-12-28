#!/usr/bin/env python
"""
    NavierStokesForm: incompressible flow, velocity and pressure.

    Copyright 2022-2023 Cesare Corrado (c.corrado@imperial.ac.uk)
"""
import numpy as np
import tensorflow as tf
from gpuSolve.matrices.abstractForm import AbstractForm


class NavierStokesForm(AbstractForm):
    """
    class NavierStokesForm
    Field 0 is the velocity u, field 1 the pressure p (order 2 and 1 are a stable
    pair, Taylor-Hood):

        rho (du/dt + (u . grad) u) - div(2 mu eps(u)) + grad p = f,   div u = 0

    mu = 0 gives the Euler equations: only the normal velocity can then be imposed
    on a wall (see SlipWall). On a boundary with no condition the force
    -p n + 2 mu eps(u) n is zero.

    Time: du/dt = (a0 u + a1 u_old + a2 u_older)/dt, with u_old and u_older the
    states given to NonlinearAssembler.set_old_states. No state is needed for a
    steady flow (the default).
    """

    _FACTORS = {'skew': 0.5, 'conservative': 1.0, 'convective': 0.0}

    def __init__(self, config: dict = None):
        self._rho : float             = 1.0
        self._mu : float              = 1.0
        # the convective term is rho ((u . grad) u + c (div u) u). The forms are equal
        # for the exact solution, but the discrete velocity is not exactly free of
        # divergence:
        #   'skew'         c = 1/2 (R. Temam, 1968): it creates no kinetic energy
        #   'conservative' c = 1, div(u u): it creates no momentum
        #   'convective'   c = 0: neither of the two
        self._convection : str        = 'skew'
        # Smagorinsky model: the viscosity rho (cs h)^2 sqrt(2 eps:eps) is added,
        # h the size of the element; 0 switches it off. Euler flows need it, or
        # another dissipation, when the mesh does not resolve the solution
        self._cs : float              = 0.0
        # grad-div stabilisation, rho gamma (div u)(div v): better conservation
        # of mass; it has the units of a kinematic viscosity
        self._graddiv : float         = 0.0
        # False: mu grad(u) instead of 2 mu eps(u). Same flow, but the condition
        # on an open boundary changes: a developed channel flow satisfies it
        self._symmetric_stress : bool = True
        # force per unit of volume, one value per component
        self._body_force : tuple      = None
        if config is not None:
            for attribute in self.__dict__.keys():
                if attribute[1:] in config.keys():
                    setattr(self, attribute, config[attribute[1:]])
        if self._convection not in self._FACTORS:
            raise ValueError("NavierStokesForm: convection '{}', expected one of {}".format(self._convection, list(self._FACTORS)))
        self._a0 : float              = 0.0
        self._a1 : float              = 0.0
        self._a2 : float              = 0.0
        self._time : float            = 0.0
        self._size : np.ndarray       = None

    def rho(self) -> float:
        """ rho() returns the density """
        return(self._rho)

    def mu(self) -> float:
        """ mu() returns the dynamic viscosity """
        return(self._mu)

    def set_mu(self, mu: float):
        """ set_mu(mu) sets the dynamic viscosity, e.g. to reach a high Reynolds
            number by steps """
        self._mu = mu

    def graddiv(self) -> float:
        """ graddiv() returns the coefficient of the grad-div stabilisation """
        return(self._graddiv)

    def a0(self) -> float:
        """ a0() returns the coefficient of u in du/dt, 0 for a steady flow """
        return(self._a0)

    def time_coefficients(self) -> tuple:
        """ time_coefficients() returns a0, a1 and a2, divided by dt """
        return(self._a0, self._a1, self._a2)

    def divergence_factor(self) -> float:
        """ divergence_factor() returns c in the convective term (u . grad) u + c (div u) u """
        return(self._FACTORS[self._convection])

    def symmetric_stress(self) -> bool:
        """ symmetric_stress() returns True for the stress 2 mu eps(u) """
        return(self._symmetric_stress)

    def set_time_coefficients(self, coefficients: tuple):
        """ set_time_coefficients(coefficients) gives back a0, a1 and a2 of
            time_coefficients() """
        self._a0, self._a1, self._a2 = coefficients

    def set_time_scheme(self, dt: float, order: int):
        """ set_time_scheme(dt,order) selects du/dt: order 1 is implicit Euler (one
            old state), order 2 is BDF2 (two old states), 0 is a steady flow """
        coefficients = {0: (0.0, 0.0, 0.0), 1: (1.0, -1.0, 0.0), 2: (1.5, -2.0, 0.5)}[order]
        self._a0, self._a1, self._a2 = [a / dt if order > 0 else 0.0 for a in coefficients]

    def set_time(self, time: float):
        """ set_time(time) sets the time given to body_force """
        self._time = time

    def set_element_size(self, size: np.ndarray):
        """ set_element_size(size) sets the length h of every element, needed by the
            Smagorinsky model """
        self._size = np.asarray(size, dtype=np.float64)

    def element_data(self) -> dict:
        if self._cs == 0.0:
            return({})
        if self._size is None:
            raise ValueError('NavierStokesForm: the Smagorinsky model needs set_element_size')
        return({'length2': (self._cs * self._size)**2})

    def parameters(self) -> dict:
        return({'mu': self._mu, 'a0': self._a0, 'a1': self._a1, 'a2': self._a2, 'time': self._time})

    def body_force(self, x: tf.Tensor, params: dict) -> tf.Tensor:
        """ body_force(x,params) returns the force at the points x, or None """
        if self._body_force is None:
            return(None)
        return(tf.constant(self._body_force, dtype=x.dtype) * tf.ones_like(x))

    def _strain(self, du: tf.Tensor) -> tf.Tensor:
        return(0.5 * (du + tf.linalg.matrix_transpose(du)))

    def residual(self, fields: list, old: list, x: tf.Tensor, data: dict, params: dict) -> dict:
        (u, du), (p, _) = fields
        eye  = tf.eye(u.shape[-1], dtype=u.dtype)
        div  = tf.linalg.trace(du)[..., None]
        eps  = self._strain(du)
        f0   = tf.linalg.matvec(du, u)
        if self.divergence_factor() != 0.0:
            f0 = f0 + self.divergence_factor() * div * u
        f0   = f0 + params['a0'] * u
        for name, state in zip(('a1', 'a2'), old):
            f0 = f0 + params[name] * state[0][0]
        f0   = self._rho * f0
        b    = self.body_force(x, params)
        if b is not None:
            f0 = f0 - b
        f1   = (self._rho * self._graddiv * div - p)[..., None] * eye
        f1   = f1 + params['mu'] * (2.0 * eps if self._symmetric_stress else du)
        if self._cs != 0.0:
            rate = tf.sqrt(2.0 * tf.reduce_sum(eps * eps, axis=(-2, -1)))
            f1   = f1 + (2.0 * self._rho * data['length2'][:, None] * rate)[..., None, None] * eps
        # the sign of the continuity equation makes the two coupling blocks the
        # transpose of each other
        return({0: (f0, f1), 1: (-div, None)})

    def tangent(self, fields: list, old: list, x: tf.Tensor, data: dict, params: dict) -> dict:
        (u, du), (p, _) = fields
        dim  = u.shape[-1]
        eye  = tf.eye(dim, dtype=u.dtype)
        one  = tf.ones_like(p)[..., 0]
        c00  = du + (params['a0'] * one)[..., None, None] * eye
        c01  = tf.einsum('ik,eqL->eqikL', eye, u)
        if self.divergence_factor() != 0.0:
            c00 = c00 + self.divergence_factor() * tf.linalg.trace(du)[..., None, None] * eye
            c01 = c01 + self.divergence_factor() * tf.einsum('eqi,kL->eqikL', u, eye)
        # derivatives of grad u, of its transpose and of its trace
        same  = tf.einsum('ik,JL->iJkL', eye, eye)
        cross = tf.einsum('iL,Jk->iJkL', eye, eye)
        trace = tf.einsum('iJ,kL->iJkL', eye, eye)
        fixed = self._rho * self._graddiv * trace
        fixed = fixed + params['mu'] * (same + cross if self._symmetric_stress else same)
        c11   = one[..., None, None, None, None] * fixed
        if self._cs != 0.0:
            eps   = self._strain(du)
            rate  = tf.sqrt(2.0 * tf.reduce_sum(eps * eps, axis=(-2, -1)))
            scale = self._rho * data['length2'][:, None]
            # fluid at rest: the derivative is zero, not 0/0
            inv   = tf.math.divide_no_nan(4.0 * scale, rate)
            c11   = c11 + ((scale * rate)[..., None, None, None, None] * (same + cross)
                           + inv[..., None, None, None, None] * tf.einsum('eqiJ,eqkL->eqiJkL', eps, eps))
        grad  = -one[..., None, None] * eye
        return({(0, 0): (self._rho * c00, self._rho * c01, None, c11),
                (0, 1): (None, None, grad[..., None], None),
                (1, 0): (None, grad[..., None, :, :], None, None)})
