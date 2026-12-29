#!/usr/bin/env python
"""
    MassSchur: the Schur complement of a mixed elasticity or Stokes problem,
    replaced by a scaled mass matrix of the pressure.

    A.J. Wathen, "Realistic eigenvalue bounds for the Galerkin mass matrix",
    IMA J. Numer. Anal. 7 (1987).

    Copyright 2022-2023 Cesare Corrado (c.corrado@imperial.ac.uk)
"""
import numpy as np
import tensorflow as tf
from gpuSolve.entities.functionspace import FunctionSpace
from gpuSolve.linearsolvers.abstract_precond import AbstractPrecond
from gpuSolve.matrices.nonlinearAssembler import NonlinearAssembler
from gpuSolve.matrices.scalarForm import ScalarForm


class MassSchur(AbstractPrecond):
    """
    Class MassSchur
    S is close to -scale M, with M the mass matrix of the pressure space (order 1)
    and scale = 1/mu + 1/kappa, mu the shear modulus (the viscosity for a Stokes
    flow) and kappa the bulk modulus. M is solved with a few Chebyshev iterations:
    the eigenvalues of M scaled by its diagonal lie between 1/2 and (dim+2)/2 on
    any mesh.
    """

    def __init__(self, space: FunctionSpace, scale: float, config: dict = None):
        self._dtype : tf.DType     = tf.float64
        self._degree : int         = 4
        if config is not None:
            for attribute in self.__dict__.keys():
                if attribute[1:] in config.keys():
                    setattr(self, attribute, config[attribute[1:]])
        if space.order() != 1:
            raise ValueError('MassSchur: the pressure space must be of order 1')
        self._scale : float        = scale
        self._Space                = space
        assembler                  = NonlinearAssembler([space], ScalarForm(mass=1.0), {'dtype': self._dtype})
        values                     = assembler.jacobian_values(np.zeros((space.size(), 1)))
        rows, cols                 = assembler.pattern()
        self._M                    = assembler.matrix(values)._matrix
        self._dinv                 = tf.constant(1.0 / values.numpy()[rows == cols][:, None], dtype=self._dtype)
        self._bounds : tuple       = (0.5, 0.5 * (space.vertices().shape[1] + 1))
        self._fixed : tf.Tensor    = None

    def set_fixed(self, fixed: np.ndarray):
        """ set_fixed(fixed): the pressure unknowns with an imposed value, whose
            row in the matrix is that of the identity """
        fixed             = np.asarray(fixed, dtype=np.int64)
        if fixed.size > 0 and (fixed.min() < 0 or fixed.max() >= self._Space.size()):
            # a negative one fixed the last unknown with no word
            raise ValueError('MassSchur: fixed unknowns from {} to {} for {} unknowns'.format(
                fixed.min(), fixed.max(), self._Space.size()))
        mask              = np.zeros((self._Space.size(), 1))
        mask[fixed]       = 1.0
        self._fixed       = tf.constant(mask, dtype=self._dtype) if len(fixed) > 0 else None

    def set_scale(self, scale: float):
        """ set_scale(scale) sets the factor of the mass matrix """
        self._scale = scale

    def build_preconditioner(self, I: np.ndarray, J: np.ndarray, V: np.ndarray, msize: int):
        """ build_preconditioner(I,J,V,msize): nothing to do, the mass matrix does not change """
        if msize != self._Space.size():
            raise ValueError('MassSchur: {} pressure unknowns, {} in the space'.format(msize, self._Space.size()))

    def solve_mass(self, r: tf.Tensor) -> tf.Tensor:
        """ solve_mass(r) returns the approximation of M^-1 r """
        low, high = self._bounds
        center    = 0.5 * (high + low)
        delta     = 0.5 * (high - low)
        sigma     = center / delta
        rho       = 1.0 / sigma
        d         = self._dinv * r / center
        x         = d
        for _ in range(self._degree - 1):
            r      = r - tf.raw_ops.SparseMatrixMatMul(a=self._M, b=d)
            rhonew = 1.0 / (2.0 * sigma - rho)
            d      = rhonew * rho * d + 2.0 * rhonew / delta * self._dinv * r
            x      = x + d
            rho    = rhonew
        return(x)

    def solve_precond_system(self, residual: tf.constant) -> tf.constant:
        """ solve_precond_system(residual) returns -(scale M)^-1 residual """
        if self._fixed is None:
            return(-self.solve_mass(residual) / self._scale)
        free = 1.0 - self._fixed
        return(-free * self.solve_mass(free * residual) / self._scale + self._fixed * residual)
