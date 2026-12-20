#!/usr/bin/env python
"""
    MomentumForm: the momentum equation alone, linear in the velocity.

    Copyright 2022-2023 Cesare Corrado (c.corrado@imperial.ac.uk)
"""
import tensorflow as tf
from gpuSolve.matrices.abstractForm import AbstractForm
from gpuSolve.physics.fluids.navierstokes_form import NavierStokesForm


class MomentumForm(AbstractForm):
    """
    class MomentumForm
    The equation of NavierStokesForm for the velocity u, without the pressure, and
    with the convecting velocity w given:

        rho (a0 u + h + (w . grad) u + c (div w) u) - div(2 mu eps(u)) = f

    The two vectors to give to NonlinearAssembler.set_old_states are w and h, the
    part of du/dt that comes from the old velocities. The viscosity of the
    Smagorinsky model is the one of w. All the coefficients are read from the
    NavierStokesForm.
    """

    def __init__(self, flow: NavierStokesForm):
        self._Flow : NavierStokesForm = flow

    def element_data(self) -> dict:
        return(self._Flow.element_data())

    def parameters(self) -> dict:
        return(self._Flow.parameters())

    def _eddy_viscosity(self, dw: tf.Tensor, data: dict) -> tf.Tensor:
        """ viscosity of the Smagorinsky model, 0 when it is off """
        if 'length2' not in data:
            return(tf.zeros_like(dw[..., 0, 0]))
        eps = 0.5 * (dw + tf.linalg.matrix_transpose(dw))
        return(self._Flow.rho() * data['length2'][:, None] * tf.sqrt(2.0 * tf.reduce_sum(eps * eps, axis=(-2, -1))))

    def residual(self, fields: list, old: list, x: tf.Tensor, data: dict, params: dict) -> dict:
        u, du = fields[0]
        w, dw = old[0][0]
        f0    = params['a0'] * u + old[1][0][0] + tf.linalg.matvec(du, w)
        if self._Flow.divergence_factor() != 0.0:
            f0 = f0 + self._Flow.divergence_factor() * tf.linalg.trace(dw)[..., None] * u
        f0    = self._Flow.rho() * f0
        b     = self._Flow.body_force(x, params)
        if b is not None:
            f0 = f0 - b
        both  = du + tf.linalg.matrix_transpose(du)
        f1    = params['mu'] * (both if self._Flow.symmetric_stress() else du)
        f1    = f1 + self._eddy_viscosity(dw, data)[..., None, None] * both
        f1    = f1 + self._Flow.rho() * self._Flow.graddiv() * tf.linalg.trace(du)[..., None, None] * tf.eye(u.shape[-1], dtype=u.dtype)
        return({0: (f0, f1)})

    def tangent(self, fields: list, old: list, x: tf.Tensor, data: dict, params: dict) -> dict:
        w, dw = old[0][0]
        eye   = tf.eye(w.shape[-1], dtype=w.dtype)
        react = params['a0'] * tf.ones_like(w[..., 0])
        if self._Flow.divergence_factor() != 0.0:
            react = react + self._Flow.divergence_factor() * tf.linalg.trace(dw)
        same  = tf.einsum('ik,JL->iJkL', eye, eye)
        both  = same + tf.einsum('iL,Jk->iJkL', eye, eye)
        c11   = params['mu'] * (both if self._Flow.symmetric_stress() else same)
        c11   = c11 + self._Flow.rho() * self._Flow.graddiv() * tf.einsum('iJ,kL->iJkL', eye, eye)
        c11   = c11 + self._eddy_viscosity(dw, data)[..., None, None, None, None] * both
        return({(0, 0): (self._Flow.rho() * react[..., None, None] * eye,
                         self._Flow.rho() * tf.einsum('ik,eqL->eqikL', eye, w), None, c11)})
