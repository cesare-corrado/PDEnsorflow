#!/usr/bin/env python
"""
    SlipWall: a wall that the fluid follows without friction.

    J. Nitsche, Abh. Math. Semin. Univ. Hamburg 36 (1971); for the incompressible
    flow: J. Freund, R. Stenberg, "On weakly imposed boundary conditions for
    second order problems" (1995).

    Copyright 2022-2023 Cesare Corrado (c.corrado@imperial.ac.uk)
"""
import tensorflow as tf
from gpuSolve.matrices.abstractForm import AbstractForm


class SlipWall(AbstractForm):
    """
    class SlipWall
    This class imposes u . n = 0 in a weak sense. On a plane wall aligned with the
    axes it is simpler to fix the normal component of the velocity; on any other
    wall, and at its corners, the nodes have no single normal.

    The terms on the wall are, with g = u . n and s(u) = n . grad u . n:
        p n . v  - factor rho (u . n) u . v  + q g  + penalty g n . v
        - c mu s(u) n . v  - c mu g s(v)
    The first one is the force of the wall on the fluid, which the integration by
    parts leaves there; the third one makes the pair of the coupling blocks
    symmetric; the second one cancels the flux of the convective term through a wall
    that leaks (factor: see NavierStokesForm.divergence_factor).
    penalty has the units of rho times a velocity; a viscous fluid needs a value larger
    than about 10 c mu/h (c below): with the symmetric stress 10 mu/h left a uniform flow
    along the wall 6.3 away (its speed is 1) on 8 x 4 cells, and the pressure correction
    diverged, with no failure to see; 15 mu/h gave 1e-8 and 40 mu/h 1.4e-10. Without the
    symmetric stress 10 mu/h is enough (1.5e-10).
    The last two are the viscous normal stress, c = 2 with the symmetric stress and 1
    without, and its symmetric pair (Freund and Stenberg): without them the error on
    a flow that the elements represent exactly was of first order in h (3e-2 to 8e-3
    from 4 to 16 cells, penalty 10 mu/h) and the pressure did not converge. They need
    form, the equations (NavierStokesForm), for mu; None leaves them out.
    To give to NonlinearAssembler.add_boundary_form.
    """

    def __init__(self, penalty: float, rho: float = 1.0, factor: float = 0.5, form=None):
        self._penalty : float = penalty
        self._rho : float     = rho
        self._factor : float  = factor
        # the equations, read for mu at every assembly (a continuation changes it)
        self._form            = form
        self._c : float       = 0.0 if form is None else (2.0 if form.symmetric_stress() else 1.0)

    def parameters(self) -> dict:
        return({'penalty': self._penalty, 'mu': 0.0 if self._form is None else self._form.mu()})

    def residual(self, fields: list, old: list, x: tf.Tensor, data: dict, params: dict) -> dict:
        u, p = fields[0][0], fields[1][0]
        n    = data['normal'][:, None, :]
        g    = tf.reduce_sum(u * n, axis=-1, keepdims=True)
        f0   = (p + params['penalty'] * g) * n
        if self._factor != 0.0:
            f0 = f0 - self._factor * self._rho * g * u
        f1 = None
        if self._c != 0.0:
            m   = n * tf.ones_like(u)
            cmu = self._c * params['mu']
            f0  = f0 - cmu * tf.einsum('eqi,eqiJ,eqJ->eq', m, fields[0][1], m)[..., None] * m
            f1  = -cmu * g[..., None] * tf.einsum('eqi,eqJ->eqiJ', m, m)
        return({0: (f0, f1), 1: (g, None)})

    def tangent(self, fields: list, old: list, x: tf.Tensor, data: dict, params: dict) -> dict:
        u, p = fields[0][0], fields[1][0]
        n    = data['normal'][:, None, :] * tf.ones_like(p)
        g    = tf.reduce_sum(u * n, axis=-1, keepdims=True)
        c00  = params['penalty'] * tf.einsum('eqi,eqk->eqik', n, n)
        if self._factor != 0.0:
            eye = tf.eye(u.shape[-1], dtype=u.dtype)
            c00 = c00 - self._factor * self._rho * (tf.einsum('eqi,eqk->eqik', u, n) + g[..., None] * eye)
        c01 = None
        c10 = None
        if self._c != 0.0:
            # d f0_i / d grad u_kL and d f1_iJ / d u_k: the same tensor n n n
            c01 = -self._c * params['mu'] * tf.einsum('eqi,eqk,eqL->eqikL', n, n, n)
            c10 = c01
        return({(0, 0): (c00, c01, c10, None), (0, 1): (n[..., None], None, None, None),
                (1, 0): (n[..., None, :], None, None, None)})
