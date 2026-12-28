#!/usr/bin/env python
"""
    PrescribedTension: an active tension known in advance.

    Copyright 2022-2023 Cesare Corrado (c.corrado@imperial.ac.uk)
"""
import numpy as np
import tensorflow as tf
from gpuSolve.physics.mechanics.abstract_tension import AbstractTension


class PrescribedTension(AbstractTension):
    """
    Class PrescribedTension
    PrescribedTension(value,nelem): the same tension (kPa) in nelem elements, or
    one value per element. set_tension changes it between two equilibria, e.g. to
    follow a trace.
    """

    def __init__(self, value: float, nelem: int):
        self._nelem : int          = nelem
        self._tension : np.ndarray = None
        self.set_tension(value)

    def set_tension(self, value: float):
        """ set_tension(value) assigns the tension, one value or one per element """
        self._tension = np.broadcast_to(np.asarray(value, dtype=np.float64).reshape(-1, 1), (self._nelem, 1))

    def state(self) -> tuple:
        """ state() returns the tension: reaction() after a step of the generalized-alpha
            method evaluates the tension of the step, also after a set_tension (a reaction
            4.47 away, a free residual of 1.55) """
        return((self._tension,))

    def set_state(self, state: tuple):
        """ set_state(state) gives back a tension saved with state() """
        if len(state) > 0:
            self._tension = state[0]

    def point_data(self) -> dict:
        return({'active_T': self._tension})

    def tension(self, stretch: tf.Tensor, data: dict, second: bool) -> tuple:
        T = data['active_T'] * tf.ones_like(stretch)
        return(T, tf.zeros_like(stretch) if second else None)
