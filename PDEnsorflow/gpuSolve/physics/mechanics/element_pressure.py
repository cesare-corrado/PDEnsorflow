#!/usr/bin/env python
"""
    ElementPressure: a pressure on the deformed surface of a solid, one value per element.

    Copyright 2022-2023 Cesare Corrado (c.corrado@imperial.ac.uk)
"""
import numpy as np
import tensorflow as tf
from gpuSolve.physics.mechanics.pressure_load import PressureLoad


class ElementPressure(PressureLoad):
    """
    class ElementPressure
    A pressure that follows the surface, as PressureLoad, with the value of the element
    behind each facet: its force on the reference surface is -p_e cof(F) N. The load
    factor does not multiply it (ElasticitySolver does not pass it on): it holds a force
    that the springs had at the end of the loading. ElasticitySolver.reset_supports keeps with it the force of the
    springs of a support when it moves their rest (the reference simulator after the
    loading of a run with a circulation).
    To give to NonlinearAssembler.add_boundary_form. The displacement is field 0.
    """

    def __init__(self, nelem: int):
        super().__init__(1.0)
        self._values : np.ndarray = np.zeros(nelem, dtype=np.float64)

    def values(self) -> np.ndarray:
        """ values() returns the pressure of every element, shape (nelem,) """
        return(self._values)

    def set_values(self, values: np.ndarray):
        """ set_values(values) sets the pressure of every element, shape (nelem,); call
            NonlinearAssembler.update_element_data afterwards """
        values = np.asarray(values, dtype=np.float64)
        if values.shape != self._values.shape:
            raise ValueError('ElementPressure: {} values for {} elements'.format(values.shape, self._values.shape))
        self._values = values

    def element_data(self) -> dict:
        return({'element_pressure': self._values})

    def residual(self, fields: list, old: list, x: tf.Tensor, data: dict, params: dict) -> dict:
        force, _ = self._cofactor_normal(fields[0][1], data['normal'], False)
        return({0: (params['pressure'] * data['element_pressure'][:, None, None] * force, None)})

    def tangent(self, fields: list, old: list, x: tf.Tensor, data: dict, params: dict) -> dict:
        _, deriv = self._cofactor_normal(fields[0][1], data['normal'], True)
        scale    = params['pressure'] * data['element_pressure'][:, None, None, None, None]
        return({(0, 0): (None, scale * deriv, None, None)})
