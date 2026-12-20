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

    The terms on the wall are, with g = u . n:
        p n . v  - factor rho (u . n) u . v  + q g  + penalty g n . v
    The first one is the force of the wall on the fluid, which the integration by
    parts leaves there; the third one makes the pair of the coupling blocks
    symmetric; the second one cancels the flux of the convective term through a wall
    that leaks (factor: see NavierStokesForm.divergence_factor).
    penalty has the units of rho times a velocity; a viscous
    fluid needs a value larger than about 10 mu/h.
    To give to NonlinearAssembler.add_boundary_form. The viscous normal stress at
    the wall is neglected, so the method is first order accurate in mu.
    """

    def __init__(self, penalty: float, rho: float = 1.0, factor: float = 0.5):
        self._penalty : float = penalty
        self._rho : float     = rho
        self._factor : float  = factor

    def parameters(self) -> dict:
        return({'penalty': self._penalty})

    def residual(self, fields: list, old: list, x: tf.Tensor, data: dict, params: dict) -> dict:
        u, p = fields[0][0], fields[1][0]
        n    = data['normal'][:, None, :]
        g    = tf.reduce_sum(u * n, axis=-1, keepdims=True)
        f0   = (p + params['penalty'] * g) * n
        if self._factor != 0.0:
            f0 = f0 - self._factor * self._rho * g * u
        return({0: (f0, None), 1: (g, None)})

    def tangent(self, fields: list, old: list, x: tf.Tensor, data: dict, params: dict) -> dict:
        u, p = fields[0][0], fields[1][0]
        n    = data['normal'][:, None, :] * tf.ones_like(p)
        g    = tf.reduce_sum(u * n, axis=-1, keepdims=True)
        c00  = params['penalty'] * tf.einsum('eqi,eqk->eqik', n, n)
        if self._factor != 0.0:
            eye = tf.eye(u.shape[-1], dtype=u.dtype)
            c00 = c00 - self._factor * self._rho * (tf.einsum('eqi,eqk->eqik', u, n) + g[..., None] * eye)
        return({(0, 0): (c00, None, None, None), (0, 1): (n[..., None], None, None, None),
                (1, 0): (n[..., None, :], None, None, None)})
