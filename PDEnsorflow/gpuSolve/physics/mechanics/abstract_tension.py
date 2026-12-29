#!/usr/bin/env python
"""
    AbstractTension: active tension of the fibres, one value per quadrature point.

    Copyright 2022-2023 Cesare Corrado (c.corrado@imperial.ac.uk)
"""
from abc import ABCMeta, abstractmethod
import numpy as np
import tensorflow as tf


class AbstractTension(metaclass=ABCMeta):
    """
    class AbstractTension
    A model of the tension that the fibres develop, in kPa, as a force per unit of
    reference area along the fibre. It is advanced in time between two equilibria
    of the solid, and it gives the solid its tension as a function of the stretch
    during the next equilibrium: a tension frozen at the old stretch makes the
    coupling unstable.
    """

    @abstractmethod
    def point_data(self) -> dict:
        """ point_data() returns what tension() needs at the points: arrays of shape
            (elements,points), or (elements,1) for one value per element """
        pass

    @abstractmethod
    def tension(self, stretch: tf.Tensor, data: dict, second: bool) -> tuple:
        """ tension(stretch,data,second) returns the tension at the stretch of the
            fibre and its derivative (None when second is False) """
        pass

    def start(self, calcium: np.ndarray, stretch: np.ndarray):
        """ start(calcium,stretch) sets the model at rest, shape (elements,points) """
        pass

    def advance(self, dt: float, calcium: np.ndarray):
        """ advance(dt,calcium) advances the model by dt (ms), to the calcium (uM) at
            the end of the step. The stretch at the end is not known yet: tension()
            takes it into account """
        pass

    def settle(self, stretch: np.ndarray):
        """ settle(stretch) receives the stretch of the new equilibrium """
        pass

    def restart(self):
        """ restart() goes back to the beginning of a run (a new mesh): what start() does
            not set again """
        pass

    def state(self) -> tuple:
        """ state() returns what set_state needs to go back to the present time """
        return(())

    def set_state(self, state: tuple):
        """ set_state(state) goes back to a time saved with state() """
        pass
