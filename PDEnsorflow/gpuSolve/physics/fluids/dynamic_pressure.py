#!/usr/bin/env python
"""
    DynamicPressure: the part of PressureBoundary that depends on the velocity.

    Copyright 2022-2023 Cesare Corrado (c.corrado@imperial.ac.uk)
"""
import tensorflow as tf
from gpuSolve.matrices.abstractForm import AbstractForm


class DynamicPressure(AbstractForm):
    """
    class DynamicPressure
    -rho (w . u) / 2 n . v on a boundary where the total pressure is given, with the
    convecting velocity w given as in MomentumForm: linear in u.
    """

    def __init__(self, rho: float = 1.0):
        self._rho : float = rho

    def residual(self, fields: list, old: list, x: tf.Tensor, data: dict, params: dict) -> dict:
        wu = tf.reduce_sum(old[0][0][0] * fields[0][0], axis=-1, keepdims=True)
        return({0: (-0.5 * self._rho * wu * data['normal'][:, None, :], None)})

    def tangent(self, fields: list, old: list, x: tf.Tensor, data: dict, params: dict) -> dict:
        w = old[0][0][0]
        n = data['normal'][:, None, :] * tf.ones_like(w)
        return({(0, 0): (-0.5 * self._rho * tf.einsum('eqi,eqk->eqik', n, w), None, None, None)})
