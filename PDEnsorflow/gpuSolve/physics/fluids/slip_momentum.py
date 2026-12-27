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
        penalty (u . n) n . v - factor rho (w . n) u . v - c mu s(u) n . v - c mu (u . n) s(v)
    the terms of SlipWall without the pressure, with the convecting velocity w given
    as in MomentumForm. The terms of the pressure are in the coupling block. form, the
    equations, gives mu to the viscous terms (see SlipWall); None leaves them out.
    """

    def __init__(self, penalty: float, rho: float = 1.0, factor: float = 0.5, form=None):
        self._penalty : float = penalty
        self._rho : float     = rho
        self._factor : float  = factor
        self._form            = form
        self._c : float       = 0.0 if form is None else (2.0 if form.symmetric_stress() else 1.0)

    def parameters(self) -> dict:
        return({'mu': 0.0 if self._form is None else self._form.mu()})

    def _leak(self, w: tf.Tensor, n: tf.Tensor) -> tf.Tensor:
        return(-self._factor * self._rho * tf.reduce_sum(w * n, axis=-1, keepdims=True))

    def residual(self, fields: list, old: list, x: tf.Tensor, data: dict, params: dict) -> dict:
        u = fields[0][0]
        n = data['normal'][:, None, :]
        f0 = self._penalty * tf.reduce_sum(u * n, axis=-1, keepdims=True) * n + self._leak(old[0][0][0], n) * u
        f1 = None
        if self._c != 0.0:
            m   = n * tf.ones_like(u)
            cmu = self._c * params['mu']
            f0  = f0 - cmu * tf.einsum('eqi,eqiJ,eqJ->eq', m, fields[0][1], m)[..., None] * m
            f1  = -cmu * tf.reduce_sum(u * m, axis=-1)[..., None, None] * tf.einsum('eqi,eqJ->eqiJ', m, m)
        return({0: (f0, f1)})

    def tangent(self, fields: list, old: list, x: tf.Tensor, data: dict, params: dict) -> dict:
        w   = old[0][0][0]
        n   = data['normal'][:, None, :] * tf.ones_like(w)
        eye = tf.eye(w.shape[-1], dtype=w.dtype)
        nnn = None
        if self._c != 0.0:
            nnn = -self._c * params['mu'] * tf.einsum('eqi,eqk,eqL->eqikL', n, n, n)
        return({(0, 0): (self._penalty * tf.einsum('eqi,eqk->eqik', n, n) + self._leak(w, n)[..., None] * eye, nnn, nnn, None)})
