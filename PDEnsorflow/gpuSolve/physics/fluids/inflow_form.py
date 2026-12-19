#!/usr/bin/env python
"""
    InflowForm: boundary term of the pressure convection-diffusion operator.

    Copyright 2022-2023 Cesare Corrado (c.corrado@imperial.ac.uk)
"""
import tensorflow as tf
from gpuSolve.matrices.abstractForm import AbstractForm


class InflowForm(AbstractForm):
    """
    class InflowForm
    -coefficient int min(w . n, 0) u v on the boundary, with u field 0 and the
    velocity w field 1. Added to the convection and diffusion of u it imposes
    mu du/dn = (w . n) u where the fluid enters. It is zero on a wall.
    """

    def __init__(self, coefficient: float = 1.0):
        self._coefficient : float = coefficient

    def _inflow(self, w: tf.Tensor, normal: tf.Tensor) -> tf.Tensor:
        return(-self._coefficient * tf.minimum(tf.einsum('eqi,ei->eq', w, normal), 0.0)[..., None])

    def residual(self, fields: list, old: list, x: tf.Tensor, data: dict, params: dict) -> dict:
        return({0: (self._inflow(fields[1][0], data['normal']) * fields[0][0], None)})

    def tangent(self, fields: list, old: list, x: tf.Tensor, data: dict, params: dict) -> dict:
        return({(0, 0): (self._inflow(fields[1][0], data['normal'])[..., None], None, None, None)})
