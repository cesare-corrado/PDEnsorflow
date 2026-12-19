#!/usr/bin/env python
"""
    AbstractMaterial: stress and tangent of a hyperelastic material.

    G.A. Holzapfel, "Nonlinear solid mechanics", Wiley (2000), chapter 6.

    Copyright 2022-2023 Cesare Corrado (c.corrado@imperial.ac.uk)
"""
from abc import ABCMeta, abstractmethod
import tensorflow as tf


class AbstractMaterial(metaclass=ABCMeta):
    """
    class AbstractMaterial
    The energy per unit of reference volume is W(Cbar) + U(J), where
    C = F^T F, J = det F and Cbar = J^(-2/3) C has no change of volume. A derived
    material gives W and its derivatives with respect to Cbar; this class takes
    the change of volume out of them. U(J) belongs to the formulation, see
    HyperelasticForm.

    The tensors have the shape (e,q,3,3) and (e,q,3,3,3,3); data holds the
    tensors of element_data() for the same elements.
    """

    def __init__(self, config: dict = None):
        if config is not None:
            for attribute in self.__dict__.keys():
                if attribute[1:] in config.keys():
                    setattr(self, attribute, config[attribute[1:]])

    @abstractmethod
    def energy(self, Cbar: tf.Tensor, data: dict) -> tf.Tensor:
        """ energy(Cbar,data) returns W, shape (e,q) """
        pass

    @abstractmethod
    def derivatives(self, Cbar: tf.Tensor, data: dict, second: bool) -> tuple:
        """ derivatives(Cbar,data,second) returns Sbar = 2 dW/dCbar and
            2 dSbar/dCbar; the latter is None when it is zero or second is False """
        pass

    @abstractmethod
    def shear_modulus(self) -> float:
        """ shear_modulus() returns the shear modulus at rest (a representative one
            for an anisotropic material): it scales the preconditioner """
        pass

    def element_data(self) -> dict:
        """ element_data() returns the data per element, e.g. the fibres """
        return({})

    def stress(self, C: tf.Tensor, J: tf.Tensor, data: dict, second: bool) -> tuple:
        """ stress(C,J,data,second) returns the inverse of C, the second
            Piola-Kirchhoff stress of W, and its tangent 2 dS/dC (None when second
            is False) """
        Cinv       = sym_inverse(C, J)
        Jm         = J**(-2.0 / 3.0)
        Jm2        = Jm[..., None, None]
        Sbar, D    = self.derivatives(Jm2 * C, data, second)
        trace      = Jm * tf.einsum('eqAB,eqAB->eq', Sbar, C)
        S          = Jm2 * Sbar - (trace / 3.0)[..., None, None] * Cinv
        if not second:
            return(Cinv, S, None)
        CiCi       = tf.einsum('eqAB,eqCD->eqABCD', Cinv, Cinv)
        SCi        = tf.einsum('eqAB,eqCD->eqABCD', S, Cinv)
        tangent    = ((2.0 / 3.0 * trace)[..., None, None, None, None] * (sym_product(Cinv) - CiCi / 3.0)
                      - 2.0 / 3.0 * (SCi + tf.transpose(SCi, (0, 1, 4, 5, 2, 3))))
        if D is not None:
            # P : D : P^T with P = I - 1/3 Cinv x C; D is symmetric
            DC      = tf.einsum('eqABCD,eqCD->eqAB', D, C)
            CDC     = tf.einsum('eqAB,eqAB->eq', DC, C)
            mixed   = tf.einsum('eqAB,eqCD->eqABCD', DC, Cinv)
            tangent = tangent + (Jm**2)[..., None, None, None, None] * (
                D - (mixed + tf.transpose(mixed, (0, 1, 4, 5, 2, 3))) / 3.0
                + (CDC / 9.0)[..., None, None, None, None] * CiCi)
        return(Cinv, S, tangent)


def sym_inverse(C: tf.Tensor, J: tf.Tensor) -> tf.Tensor:
    """ sym_inverse(C,J) returns the inverse of C, with det C = J^2, from its
        cofactors. tf.linalg.inv stops the run when one matrix of the batch is
        singular or not a number; here the result is not a number, and the line
        search of the nonlinear solver takes a shorter step. """
    a, b, c = C[..., 0, :], C[..., 1, :], C[..., 2, :]
    cof     = tf.stack([tf.linalg.cross(b, c), tf.linalg.cross(c, a), tf.linalg.cross(a, b)], axis=-2)
    return(cof / (J * J)[..., None, None])


def sym_product(A: tf.Tensor) -> tf.Tensor:
    """ sym_product(A) returns 1/2 (A_AC A_BD + A_AD A_BC), minus the derivative
        of the inverse when A = C^-1 """
    return(0.5 * (tf.einsum('eqAC,eqBD->eqABCD', A, A) + tf.einsum('eqAD,eqBC->eqABCD', A, A)))
