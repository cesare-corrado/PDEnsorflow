#!/usr/bin/env python
"""
    PressureLoad: a pressure on the deformed surface of a solid.

    Copyright 2022-2023 Cesare Corrado (c.corrado@imperial.ac.uk)
"""
import tensorflow as tf
from gpuSolve.matrices.smallContraction import contract
from gpuSolve.matrices.abstractForm import AbstractForm


class PressureLoad(AbstractForm):
    """
    class PressureLoad
    The pressure pushes against the surface and follows it: its force on the
    reference surface is -pressure cof(F) N, with cof(F) = J F^-T and N the outer
    normal at rest. It depends on the deformation, so it has a tangent, which is
    not symmetric on a surface with an edge.
    To give to NonlinearAssembler.add_boundary_form. The displacement is field 0.
    """

    def __init__(self, pressure: float):
        self._pressure : float = pressure
        self._load : float     = 1.0

    def set_load(self, load: float):
        """ set_load(load) sets the factor that multiplies the pressure """
        self._load = load

    def set_pressure(self, pressure: float):
        """ set_pressure(pressure) sets the value of the pressure """
        self._pressure = pressure

    def pressure(self) -> float:
        """ pressure() returns the value of the pressure """
        return(self._pressure)

    def parameters(self) -> dict:
        return({'pressure': self._load * self._pressure})

    def _cofactor_normal(self, du: tf.Tensor, normal: tf.Tensor, second: bool) -> tuple:
        """ cof(F) N, and its derivative with respect to F """
        dim  = du.shape[-1]
        F    = du + tf.eye(dim, dtype=du.dtype)
        if dim == 2:
            # cof(F)_iJ = e_ik e_JL F_kL
            e2    = tf.constant([[0.0, 1.0], [-1.0, 0.0]], dtype=du.dtype)
            deriv = contract('ik,JL,eJ->eikL', e2, e2, normal)[:, None] * tf.ones_like(du)[..., None]
            return(contract('eqikL,eqkL->eqi', deriv, F), deriv if second else None)
        # cof(F)_iJ = 1/2 e_ikm e_JLM F_kL F_mM
        e3    = tf.constant([[[0, 0, 0], [0, 0, 1], [0, -1, 0]], [[0, 0, -1], [0, 0, 0], [1, 0, 0]],
                             [[0, 1, 0], [-1, 0, 0], [0, 0, 0]]], dtype=du.dtype)
        nLM   = contract('JLM,eJ->eLM', e3, normal)
        deriv = contract('ikm,eLM,eqmM->eqikL', e3, nLM, F, optimize='optimal')
        return(0.5 * contract('eqikL,eqkL->eqi', deriv, F), deriv if second else None)

    def residual(self, fields: list, old: list, x: tf.Tensor, data: dict, params: dict) -> dict:
        force, _ = self._cofactor_normal(fields[0][1], data['normal'], False)
        return({0: (params['pressure'] * force, None)})

    def tangent(self, fields: list, old: list, x: tf.Tensor, data: dict, params: dict) -> dict:
        _, deriv = self._cofactor_normal(fields[0][1], data['normal'], True)
        return({(0, 0): (None, params['pressure'] * deriv, None, None)})
