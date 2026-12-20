#!/usr/bin/env python
"""
    PressureBoundary: a given pressure, static or total, on an open boundary.

    J.G. Heywood, R. Rannacher, S. Turek, "Artificial boundaries and flux and pressure
    conditions for the incompressible Navier-Stokes equations", IJNMF 22 (1996).

    Copyright 2022-2023 Cesare Corrado (c.corrado@imperial.ac.uk)
"""
import tensorflow as tf
from gpuSolve.matrices.abstractForm import AbstractForm


class PressureBoundary(AbstractForm):
    """
    class PressureBoundary
    The force on an open boundary is -pb n instead of zero, with
        pb = P                     static pressure
        pb = P - rho |u|^2 / 2     total pressure
    P is a number or a function of the time. With the total pressure the kinetic energy
    that the fluid brings in is part of P, so an inlet cannot feed an unlimited amount of
    it to the flow.
    """

    def __init__(self, value, total: bool = True, rho: float = 1.0):
        self._value          = value
        self._total : bool   = total
        self._rho : float    = rho
        self._time : float   = 0.0

    def set_time(self, time: float):
        """ set_time(time) sets the time at which P is evaluated """
        self._time = time

    def value(self) -> float:
        """ value() returns P at the present time """
        return(float(self._value(self._time) if callable(self._value) else self._value))

    def total(self) -> bool:
        """ total() returns True if P is the total pressure """
        return(self._total)

    def parameters(self) -> dict:
        return({'pressure': self.value()})

    def residual(self, fields: list, old: list, x: tf.Tensor, data: dict, params: dict) -> dict:
        u  = fields[0][0]
        pb = params['pressure'] * tf.ones_like(u[..., :1])
        if self._total:
            pb = pb - 0.5 * self._rho * tf.reduce_sum(u * u, axis=-1, keepdims=True)
        return({0: (pb * data['normal'][:, None, :], None)})

    def tangent(self, fields: list, old: list, x: tf.Tensor, data: dict, params: dict) -> dict:
        u = fields[0][0]
        n = data['normal'][:, None, :] * tf.ones_like(u)
        return({(0, 0): ((-self._rho if self._total else 0.0) * tf.einsum('eqi,eqk->eqik', n, u), None, None, None)})
