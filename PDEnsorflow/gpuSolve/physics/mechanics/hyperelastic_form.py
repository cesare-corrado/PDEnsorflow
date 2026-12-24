#!/usr/bin/env python
"""
    HyperelasticForm: equilibrium of a hyperelastic solid in large deformations.

    Copyright 2022-2023 Cesare Corrado (c.corrado@imperial.ac.uk)
"""
import numpy as np
import tensorflow as tf
from gpuSolve.matrices.smallContraction import contract, small_matmul
from gpuSolve.matrices.abstractForm import AbstractForm
from gpuSolve.physics.mechanics.abstract_material import AbstractMaterial, sym_product
from gpuSolve.physics.mechanics.active_stress import ActiveStress


class HyperelasticForm(AbstractForm):
    """
    class HyperelasticForm
    Total Lagrangian form: the integrals are on the reference configuration and
    the unknown is the displacement u, F = I + grad u. With P = F S the first
    Piola-Kirchhoff stress:

        int P : grad v - b . v = 0

    The energy of the change of volume is U(J), with volume_law
      * 'quadratic' (default): U = kappa/2 (J - 1)^2;
      * 'logarithmic':         U = kappa/4 (J^2 - 1 - 2 ln J), which grows without limit when
                               an element is crushed.
    Two formulations:
      * one field: S gets the term U'(J) J C^-1. First order tetrahedra
        lock when kappa is much larger than the shear modulus.
      * two fields (mixed True): the pressure p = U'(J), the mean of the
        Cauchy stress of U, positive in tension, is an unknown with the equation
            int q (U'(J) - p)/kappa = 0
        kappa None is an incompressible material. Displacement of order 2 and
        pressure of order 1 are a stable pair.

    An active stress, if there is one, is added to S in both. During a step in time
    (set_rates) there are also
      * the inertia, rho a . v, with rho the density at rest;
      * a mass damping, rho mass_damping u' . v (1/ms), the first part of the
        damping of Rayleigh (the second, the stiffness damping, is in ElasticitySolver);
      * a viscous stress viscosity dE/dt in S, E = (F^T F - I)/2.

    In two dimensions the strain is plane.
    """

    def __init__(self, material: AbstractMaterial, config: dict = None):
        self._kappa : float            = 100.0
        self._mixed : bool             = False
        self._volume_law : str         = 'quadratic'
        self._rho : float              = 0.0
        self._viscosity : float        = 0.0
        # 0 (default): no damping proportional to the mass
        self._mass_damping : float     = 0.0
        # force per unit of reference volume, one value per component
        self._body_force : tuple       = None
        if config is not None:
            for attribute in self.__dict__.keys():
                if attribute[1:] in config.keys():
                    setattr(self, attribute, config[attribute[1:]])
        self._Material : AbstractMaterial = material
        self._Active : ActiveStress    = None
        self._load : float             = 1.0
        # velocity rate u + old[0], acceleration accel u + old[1], see TimeScheme
        self._rate : float             = 0.0
        self._accel : float            = 0.0
        if self._kappa is None and not self._mixed:
            raise ValueError('HyperelasticForm: an incompressible material needs the mixed formulation')
        if self._volume_law not in ('quadratic', 'logarithmic'):
            raise ValueError("HyperelasticForm: volume_law is 'quadratic' or 'logarithmic'")

    def Material(self) -> AbstractMaterial:
        """ Material() returns the material """
        return(self._Material)

    def set_active_stress(self, active: ActiveStress):
        """ set_active_stress(active) adds the stress of the contracting fibres """
        self._Active = active

    def Active(self) -> ActiveStress:
        """ Active() returns the active stress, or None """
        return(self._Active)

    def kappa(self) -> float:
        """ kappa() returns the bulk modulus, None for an incompressible material """
        return(self._kappa)

    def set_load(self, load: float):
        """ set_load(load) sets the factor that multiplies the body force """
        self._load = load

    def set_rates(self, rate: float, accel: float):
        """ set_rates(rate,accel) sets the factors of the displacement in the velocity and
            in the acceleration. The rest of them is what the assembler receives with
            set_old_states: nothing for an equilibrium at rest. """
        self._rate, self._accel = rate, accel

    def element_data(self) -> dict:
        data = dict(self._Material.element_data())
        if self._Active is not None:
            data.update(self._Active.element_data())
        return(data)

    def parameters(self) -> dict:
        return({'load': self._load, 'rate': self._rate, 'accel': self._accel})

    def stretch(self, du: tf.Tensor, data: dict) -> tf.Tensor:
        """ stretch(du,data) returns the stretch of the contracting fibres, shape (e,q) """
        return(self._Active.stretch(self._kinematics(du)[1], data['active_f']))

    def _kinematics(self, du: tf.Tensor) -> tuple:
        """ F, C, J in three dimensions """
        dim = du.shape[-1]
        if dim < 3:
            du = tf.pad(du, [[0, 0], [0, 0], [0, 3 - dim], [0, 3 - dim]])
        F = du + tf.eye(3, dtype=du.dtype)
        # the determinant by hand: tf.linalg.det factorises every 3x3 matrix
        J = tf.reduce_sum(F[..., 0, :] * tf.linalg.cross(F[..., 1, :], F[..., 2, :]), axis=-1)
        # an element turned inside out has no energy: not a number, which the
        # line search of the nonlinear solver refuses
        J = tf.where(J > 0.0, J, tf.constant(np.nan, dtype=J.dtype))
        return(F, small_matmul(F, F, transpose_a=True), J)

    def _volume(self, J: tf.Tensor) -> tuple:
        """ U'(J) / kappa and U''(J) / kappa; J - 1 and 1 for an incompressible material """
        if self._kappa is None or self._volume_law == 'quadratic':
            return(J - 1.0, tf.ones_like(J))
        return(0.5 * (J - 1.0 / J), 0.5 * (1.0 + 1.0 / (J * J)))

    @staticmethod
    def _gradient_rate(du: tf.Tensor, old: list, params: dict) -> tf.Tensor:
        """ dF/dt in three dimensions """
        dim = du.shape[-1]
        return(tf.pad(params['rate'] * du + old[0][0][1], [[0, 0], [0, 0], [0, 3 - dim], [0, 3 - dim]]))

    def body_force(self, x: tf.Tensor, params: dict) -> tf.Tensor:
        """ body_force(x,params) returns the force at the points x, or None """
        if self._body_force is None:
            return(None)
        return(params['load'] * tf.constant(self._body_force, dtype=x.dtype) * tf.ones_like(x))

    def residual(self, fields: list, old: list, x: tf.Tensor, data: dict, params: dict) -> dict:
        u, du      = fields[0]
        dim        = du.shape[-1]
        F, C, J    = self._kinematics(du)
        Cinv, S, _ = self._Material.stress(C, J, data, False)
        if self._Active is not None:
            S      = S + self._Active.stress(C, data, False)[0]
        if len(old) > 0 and self._viscosity != 0.0:
            FdF    = small_matmul(F, self._gradient_rate(du, old, params), transpose_a=True)
            S      = S + 0.5 * self._viscosity * (FdF + tf.linalg.matrix_transpose(FdF))
        p          = fields[1][0][..., 0] if self._mixed else self._kappa * self._volume(J)[0]
        P          = small_matmul(F, S + (p * J)[..., None, None] * Cinv)
        b          = self.body_force(x, params)
        f0         = None if b is None else -b
        if len(old) > 0 and self._rho != 0.0:
            inertia = self._rho * (params['accel'] * u + old[1][0][0])
            if self._mass_damping != 0.0:
                inertia = inertia + self._rho * self._mass_damping * (params['rate'] * u + old[0][0][0])
            f0     = inertia if f0 is None else f0 + inertia
        out        = {0: (f0, P[..., :dim, :dim])}
        if self._mixed:
            change = self._volume(J)[0]
            change = change if self._kappa is None else change - p / self._kappa
            out[1] = (change[..., None], None)
        return(out)

    def tangent(self, fields: list, old: list, x: tf.Tensor, data: dict, params: dict) -> dict:
        du            = fields[0][1]
        dim           = du.shape[-1]
        F, C, J       = self._kinematics(du)
        Cinv, S, D    = self._Material.stress(C, J, data, True)
        if self._Active is not None:
            Sa, Da    = self._Active.stress(C, data, True)
            S, D      = S + Sa, D + Da
        four          = (..., None, None, None, None)
        CiCi          = contract('eqAB,eqCD->eqABCD', Cinv, Cinv)
        if self._mixed:
            p         = fields[1][0][..., 0]
            D         = D + (p * J)[four] * (CiCi - 2.0 * sym_product(Cinv))
        else:
            slope, curve = self._volume(J)
            p         = self._kappa * slope
            D         = D + (J * (p + self._kappa * J * curve))[four] * CiCi - (2.0 * p * J)[four] * sym_product(Cinv)
        S             = S + (p * J)[..., None, None] * Cinv
        viscous       = len(old) > 0 and self._viscosity != 0.0
        if viscous:
            dF        = self._gradient_rate(du, old, params)
            FdF       = small_matmul(F, dF, transpose_a=True)
            S         = S + 0.5 * self._viscosity * (FdF + tf.linalg.matrix_transpose(FdF))
            # the derivative of dE/dt along d is the symmetric part of d^T G
            G         = (dF + params['rate'] * F)[..., :dim, :]
        # dP_iJ/dF_kL = delta_ik S_JL + F_iM D_MJNL F_kN
        F             = F[..., :dim, :]
        c11           = contract('eqiM,eqMJNL,eqkN->eqiJkL', F, D[..., :, :dim, :, :dim], F, optimize='optimal')
        c11           = c11 + contract('ik,eqJL->eqiJkL', tf.eye(dim, dtype=du.dtype), S[..., :dim, :dim])
        if viscous:
            FG        = small_matmul(F, G, transpose_b=True)
            c11       = c11 + 0.5 * self._viscosity * (contract('eqiL,eqkJ->eqiJkL', F[..., :dim], G[..., :dim])
                                                       + contract('eqik,JL->eqiJkL', FG, tf.eye(dim, dtype=du.dtype)))
        c00           = None
        if len(old) > 0 and self._rho != 0.0:
            factor    = params['accel'] + self._mass_damping * params['rate']
            c00       = self._rho * factor * tf.eye(dim, dtype=du.dtype) * tf.ones_like(J)[..., None, None]
        out           = {(0, 0): (c00, None, None, c11)}
        if self._mixed:
            # J F^-T, the derivative of J
            cof       = J[..., None, None] * small_matmul(F, Cinv)[..., :dim]
            out[(0, 1)] = (None, None, cof[..., None], None)
            out[(1, 0)] = (None, (self._volume(J)[1][..., None, None] * cof)[..., None, :, :], None, None)
            if self._kappa is not None:
                out[(1, 1)] = (-tf.ones_like(p)[..., None, None] / self._kappa, None, None, None)
        return(out)
