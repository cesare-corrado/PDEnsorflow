#!/usr/bin/env python
"""
    Meshes and problems shared by the unit tests of the nonlinear solvers.

    Copyright 2022-2023 Cesare Corrado (c.corrado@imperial.ac.uk)
"""
import numpy as np
import scipy.sparse as sp
import tensorflow as tf

from gpuSolve.entities.boxmesh import box_mesh
from gpuSolve.entities.triangulation import Triangulation
from gpuSolve.matrices.abstractForm import AbstractForm

TYPES = ['Edges', 'Trias', 'Tetras']


def cube_mesh(dim: int, n: int, distort: float = 0.0) -> Triangulation:
    """Unit segment, square or cube, n cells per side; the inner points are moved
    by a smooth map when distort is not 0."""
    return(box_mesh((n,) * dim, transform=lambda x: x + distort * np.prod(
        np.sin(np.pi * x), axis=1, keepdims=True) * np.arange(1, dim + 1)))


def scipy_jacobian(assembler, U) -> sp.csr_matrix:
    """The Jacobian as a SciPy matrix."""
    values = assembler.jacobian_values(U).numpy()
    return(sp.csr_matrix((values, assembler.pattern()), shape=(assembler.size(),) * 2))


def newton_order(norms: list) -> float:
    """Order of convergence measured on three successive residuals, the last ones
    above the round-off: 2 for Newton, 1 for a linear method. It does not depend
    on the units of the residual."""
    e = [x for x in norms if x > 1.0e-13 * norms[0]][-3:]
    return(np.log(e[2] / e[1]) / np.log(e[1] / e[0]))


class NonlinearDiffusion(AbstractForm):
    """-div((1 + u^2) grad u) + u^3 = s, with s for the exact solution
    u = sin(x0 + 2 x1 + 3 x2) (only the directions of the mesh)."""
    def _source(self, x):
        c    = tf.constant([1.0, 2.0, 3.0], dtype=x.dtype)[:x.shape[-1]]
        arg  = tf.reduce_sum(c * x, axis=-1, keepdims=True)
        u    = tf.sin(arg)
        c2   = tf.reduce_sum(c * c)
        return(-c2 * (2.0 * u * tf.cos(arg)**2 - (1.0 + u**2) * u) + u**3)

    def residual(self, fields, old, x, data, params):
        u, du = fields[0]
        return({0: (u**3 - self._source(x), (1.0 + u[..., None]**2) * du)})

    def tangent(self, fields, old, x, data, params):
        u, du = fields[0]
        eye   = tf.eye(du.shape[-1], dtype=u.dtype)
        c11   = (1.0 + u**2)[..., None, None, None] * eye[None, None, None, :, None, :]
        return({(0, 0): (3.0 * u[..., None]**2, None, (2.0 * u[..., None] * du)[..., None], c11)})
