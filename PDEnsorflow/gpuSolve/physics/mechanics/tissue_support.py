#!/usr/bin/env python
"""
    TissueSupport: a viscoelastic tissue around a solid, as a Robin condition.

    M.R. Pfaller et al., "The importance of the pericardium for cardiac biomechanics: from
    physiology to computational modeling", Biomech. Model. Mechanobiol. 18 (2019).

    Copyright 2022-2023 Cesare Corrado (c.corrado@imperial.ac.uk)
"""
import tensorflow as tf
from gpuSolve.matrices.smallContraction import contract
from gpuSolve.matrices.abstractForm import AbstractForm


class TissueSupport(AbstractForm):
    """
    class TissueSupport
    Springs and dashpots in parallel on the surface (a material of Kelvin and Voigt). The
    force on the solid, per unit of area of the surface at rest, is
        -(stiffness u + damping v) - N (normal_stiffness u . N + normal_damping v . N)
    with u the displacement, v the velocity and N the normal at rest. With the two normal
    values alone the solid slides on the tissue.
    Stiffness in kPa/mm, damping in kPa ms/mm, if the rest is in mm, ms and kPa.
    To give to NonlinearAssembler.add_boundary_form. The displacement is field 0.
    """

    def __init__(self, config: dict = None):
        self._stiffness : float         = 0.0
        self._damping : float           = 0.0
        self._normal_stiffness : float  = 0.0
        self._normal_damping : float    = 0.0
        if config is not None:
            for attribute in self.__dict__.keys():
                if attribute[1:] in config.keys():
                    setattr(self, attribute, config[attribute[1:]])
        # the velocity is rate u + v0, see TimeScheme
        self._rate : float              = 0.0

    def viscous(self) -> bool:
        """ viscous() returns True if there is a dashpot """
        return(self._damping != 0.0 or self._normal_damping != 0.0)

    def normal_stiffness(self) -> float:
        """ normal_stiffness() returns the stiffness of the springs along the normal """
        return(self._normal_stiffness)

    def set_normal_stiffness(self, normal_stiffness: float):
        """ set_normal_stiffness(normal_stiffness) sets the stiffness of the springs along the normal """
        self._normal_stiffness = normal_stiffness

    def set_rate(self, rate: float):
        """ set_rate(rate) sets the factor of the displacement in the velocity """
        self._rate = rate

    def parameters(self) -> dict:
        # the dashpots act on the displacement as springs, and on v0
        return({'spring': self._stiffness + self._rate * self._damping, 'damping': self._damping,
                'nspring': self._normal_stiffness + self._rate * self._normal_damping, 'ndamping': self._normal_damping})

    def residual(self, fields: list, old: list, x: tf.Tensor, data: dict, params: dict) -> dict:
        u     = fields[0][0]
        n     = data['normal'][:, None, :]
        force = params['spring'] * u
        along = params['nspring'] * u
        if len(old) > 0:
            force = force + params['damping'] * old[0][0][0]
            along = along + params['ndamping'] * old[0][0][0]
        return({0: (force + tf.reduce_sum(along * n, axis=-1, keepdims=True) * n, None)})

    def tangent(self, fields: list, old: list, x: tf.Tensor, data: dict, params: dict) -> dict:
        u   = fields[0][0]
        n   = data['normal'][:, None, :] * tf.ones_like(u)
        c00 = params['spring'] * tf.eye(u.shape[-1], dtype=u.dtype) + params['nspring'] * contract('eqi,eqk->eqik', n, n)
        return({(0, 0): (c00, None, None, None)})
