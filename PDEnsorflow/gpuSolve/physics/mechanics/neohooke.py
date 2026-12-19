#!/usr/bin/env python
"""
    NeoHooke: W = mu/2 (I1 - 3), with I1 the trace of Cbar.

    Copyright 2022-2023 Cesare Corrado (c.corrado@imperial.ac.uk)
"""
import tensorflow as tf
from gpuSolve.physics.mechanics.abstract_material import AbstractMaterial


class NeoHooke(AbstractMaterial):
    """
    Class NeoHooke
    Isotropic material with one constant, the shear modulus mu.
    """

    def __init__(self, config: dict = None):
        self._mu : float = 1.0
        super().__init__(config)

    def energy(self, Cbar: tf.Tensor, data: dict) -> tf.Tensor:
        return(0.5 * self._mu * (tf.linalg.trace(Cbar) - 3.0))

    def derivatives(self, Cbar: tf.Tensor, data: dict, second: bool) -> tuple:
        return(self._mu * tf.eye(3, dtype=Cbar.dtype) * tf.ones_like(Cbar), None)

    def shear_modulus(self) -> float:
        return(self._mu)
