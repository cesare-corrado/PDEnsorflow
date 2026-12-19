#!/usr/bin/env python
"""
    ScalarForm: linear reaction, diffusion and convection of one field.

    Copyright 2022-2023 Cesare Corrado (c.corrado@imperial.ac.uk)
"""
import tensorflow as tf
from gpuSolve.matrices.abstractForm import AbstractForm


class ScalarForm(AbstractForm):
    """
    class ScalarForm
    int mass u v + diffusion grad u . grad v + convection (w . grad u) v
    for field 0. The velocity w is field 1 of the solution given to the
    assembler; it is needed only when convection is not 0. With one coefficient
    at 1 and the others at 0 the Jacobian is the mass, the stiffness or the
    convection matrix.
    """

    def __init__(self, mass: float = 0.0, diffusion: float = 0.0, convection: float = 0.0):
        self._mass : float       = mass
        self._diffusion : float  = diffusion
        self._convection : float = convection

    def residual(self, fields: list, old: list, x: tf.Tensor, data: dict, params: dict) -> dict:
        u, du = fields[0]
        f0    = self._mass * u
        if self._convection != 0.0:
            f0 = f0 + self._convection * tf.linalg.matvec(du, fields[1][0])
        return({0: (f0, self._diffusion * du)})

    def tangent(self, fields: list, old: list, x: tf.Tensor, data: dict, params: dict) -> dict:
        u, du = fields[0]
        one   = tf.ones_like(u)[..., None]
        eye   = tf.eye(du.shape[-1], dtype=u.dtype)
        c00   = self._mass * one if self._mass != 0.0 else None
        c01   = self._convection * fields[1][0][:, :, None, None, :] if self._convection != 0.0 else None
        c11   = self._diffusion * one[..., None, None] * eye[:, None, :] if self._diffusion != 0.0 else None
        return({(0, 0): (c00, c01, None, c11)})
