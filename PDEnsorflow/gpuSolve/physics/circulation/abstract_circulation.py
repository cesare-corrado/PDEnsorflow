#!/usr/bin/env python
"""
    AbstractCirculation: the blood outside the cavities of a solid, as a model of zero
    dimension.

    Copyright 2022-2023 Cesare Corrado (c.corrado@imperial.ac.uk)
"""
from abc import ABCMeta, abstractmethod
import numpy as np


class AbstractCirculation(metaclass=ABCMeta):
    """
    class AbstractCirculation
    The model sees the pressure of each cavity at the end of a step and returns the mean
    flow out of each cavity during the step: in the step the cavity loses dt times that
    flow. The solid and the model then agree when, for each cavity,
        V(u_new) - V(u_old) + dt Q(p_new) = 0.
    Order of use in a step:
        begin_step(time,dt)          time at the beginning of the step
        flow(p)                      as many times as the solver needs
        check(p)                     False if the valves must change: solve again
        finish_step(p)               the step is accepted
    state() and set_state(state) go back to the beginning of a step.
    """

    @abstractmethod
    def ncavities(self) -> int:
        """ ncavities() returns the number of cavities of the solid that the model joins """
        pass

    @abstractmethod
    def begin_step(self, time: float, dt: float):
        """ begin_step(time,dt) starts a step from time, of length dt """
        pass

    @abstractmethod
    def flow(self, pressures: np.ndarray) -> tuple:
        """ flow(pressures) returns the mean flow out of each cavity during the step, shape
            (k,), and its derivative with respect to the pressures at the end of the step,
            shape (k,k) """
        pass

    def set_cavity_volumes(self, volumes: np.ndarray):
        """ set_cavity_volumes(volumes) gives the model the volumes of the cavities at the
            beginning, for a model that needs them """
        pass

    def check(self, pressures: np.ndarray) -> bool:
        """ check(pressures) returns True if the state of the valves agrees with the
            pressures at the end of the step; otherwise it changes that state and returns
            False. A model without valves that open and close always agrees. """
        return(True)

    @abstractmethod
    def finish_step(self, pressures: np.ndarray):
        """ finish_step(pressures) accepts the step with the pressures at its end """
        pass

    @abstractmethod
    def state(self) -> tuple:
        """ state() returns what set_state needs to go back to the present time """
        pass

    @abstractmethod
    def set_state(self, state: tuple):
        """ set_state(state) goes back to a time saved with state() """
        pass

    def history(self) -> dict:
        """ history() returns the quantities of the model at the end of every step, as
            arrays with one row per step """
        return({})
