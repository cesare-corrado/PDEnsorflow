#!/usr/bin/env python
"""
    NeoHooke: W = mu/2 (I1 - 3), with I1 the trace of Cbar.
    Copyright 2022-2023 Cesare Corrado (c.corrado@imperial.ac.uk)
"""
import numpy as np
import tensorflow as tf
from gpuSolve.physics.mechanics.abstract_material import AbstractMaterial, per_element


class NeoHooke(AbstractMaterial):
    """
    Class NeoHooke
    Isotropic material with one constant, the shear modulus mu: a number, or one value
    per element (e.g. the valve planes and the rings of the veins of a heart).
    """

    def __init__(self, config: dict = None):
        self._mu : float = 1.0
        super().__init__(config)
        count            = np.size(self._mu)
        self._cells : dict = per_element(self, ('mu',), count, 'NeoHooke') if np.ndim(self._mu) > 0 else {}

    def mu(self):
        """ mu() returns the shear modulus: a number or one value per element """
        return(self._mu)

    def element_data(self) -> dict:
        return({'neohooke_' + name: value for name, value in self._cells.items()})

    def _modulus(self, data: dict):
        if 'mu' not in self._cells:
            return(self._mu)
        return(data['neohooke_mu'][..., None, None])

    def energy(self, Cbar: tf.Tensor, data: dict) -> tf.Tensor:
        mu = self._mu if 'mu' not in self._cells else data['neohooke_mu']
        return(0.5 * mu * (tf.linalg.trace(Cbar) - 3.0))

    def derivatives(self, Cbar: tf.Tensor, data: dict, second: bool) -> tuple:
        return(self._modulus(data) * tf.eye(3, dtype=Cbar.dtype) * tf.ones_like(Cbar), None)

    def shear_modulus(self) -> float:
        return(float(np.min(self._mu)))
