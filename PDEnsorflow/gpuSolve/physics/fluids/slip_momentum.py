#!/usr/bin/env python
"""
    SlipMomentum: the part of SlipWall that acts on the velocity alone.

    Copyright 2022-2023 Cesare Corrado (c.corrado@imperial.ac.uk)
"""
import tensorflow as tf
from gpuSolve.matrices.abstractForm import AbstractForm


class SlipMomentum(AbstractForm):
    """
    class SlipMomentum
        penalty (u . n) n . v - rho (w . n) u . v / 2
    the terms of SlipWall without the pressure, with the convecting velocity w given
    as in MomentumForm. The terms of the pressure are in the coupling block.
    """

    def __init__(self, penalty: float, rho: float = 1.0, skew: bool = True):
        self._penalty : float = penalty
        self._rho : float     = rho
        self._skew : bool     = skew

    def _leak(self, w: tf.Tensor, n: tf.Tensor) -> tf.Tensor:
        return((-0.5 * self._rho if self._skew else 0.0) * tf.reduce_sum(w * n, axis=-1, keepdims=True))

    def residual(self, fields: list, old: list, x: tf.Tensor, data: dict, params: dict) -> dict:
        u = fields[0][0]
        n = data['normal'][:, None, :]
        return({0: (self._penalty * tf.reduce_sum(u * n, axis=-1, keepdims=True) * n + self._leak(old[0][0][0], n) * u, None)})

    def tangent(self, fields: list, old: list, x: tf.Tensor, data: dict, params: dict) -> dict:
        w   = old[0][0][0]
        n   = data['normal'][:, None, :] * tf.ones_like(w)
        eye = tf.eye(w.shape[-1], dtype=w.dtype)
        return({(0, 0): (self._penalty * tf.einsum('eqi,eqk->eqik', n, n) + self._leak(w, n)[..., None] * eye, None, None, None)})
