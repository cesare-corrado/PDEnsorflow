#!/usr/bin/env python
"""
    MooneyRivlin: W = c1 (I1 - 3) + c2 (I2 - 3), invariants of Cbar.

    Copyright 2022-2023 Cesare Corrado (c.corrado@imperial.ac.uk)
"""
import tensorflow as tf
from gpuSolve.matrices.smallContraction import contract
from gpuSolve.physics.mechanics.abstract_material import AbstractMaterial


class MooneyRivlin(AbstractMaterial):
    """
    Class MooneyRivlin
    Isotropic material with two constants; the shear modulus is 2 (c1 + c2).
    """

    def __init__(self, config: dict = None):
        self._c1 : float = 0.5
        self._c2 : float = 0.0
        super().__init__(config)

    def energy(self, Cbar: tf.Tensor, data: dict) -> tf.Tensor:
        I1 = tf.linalg.trace(Cbar)
        I2 = 0.5 * (I1**2 - tf.reduce_sum(Cbar * Cbar, axis=(-2, -1)))
        return(self._c1 * (I1 - 3.0) + self._c2 * (I2 - 3.0))

    def derivatives(self, Cbar: tf.Tensor, data: dict, second: bool) -> tuple:
        eye  = tf.eye(3, dtype=Cbar.dtype)
        I1   = tf.linalg.trace(Cbar)[..., None, None]
        Sbar = 2.0 * (self._c1 + self._c2 * I1) * eye - 2.0 * self._c2 * Cbar
        if not second:
            return(Sbar, None)
        D    = 4.0 * self._c2 * (contract('AB,CD->ABCD', eye, eye)
                                 - 0.5 * (contract('AC,BD->ABCD', eye, eye) + contract('AD,BC->ABCD', eye, eye)))
        return(Sbar, D * tf.ones_like(Cbar)[..., None, None])

    def shear_modulus(self) -> float:
        return(2.0 * (self._c1 + self._c2))
