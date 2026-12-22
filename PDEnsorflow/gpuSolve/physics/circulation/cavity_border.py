#!/usr/bin/env python
"""
    CavityBorder: the pressures of the cavities of a solid as unknowns, with the equations
    that join their volumes to a circulation.

    Copyright 2022-2023 Cesare Corrado (c.corrado@imperial.ac.uk)
"""
import numpy as np
import tensorflow as tf
from gpuSolve.physics.circulation.abstract_circulation import AbstractCirculation


class CavityBorder:
    """
    Class CavityBorder
    The border of BorderedNewton for the cavities of an ElasticitySolver: the unknowns are
    their pressures lam, that act where the equations of the solid hold (w, see
    TimeScheme), and the equations are, for each cavity,
        (V(u_new) - V(u_old) + dt Q(p_new)) / V_rest = 0,
    with u_new = (w - af u_old) / (1 - af), p_new = (lam - af p_old) / (1 - af) and Q the
    mean flow out of the cavity that the circulation gives. With both valves closed Q = 0:
    the volume does not change, and the pressure is the multiplier that keeps it so.
    The scale V_rest, the volume at rest, makes the tolerance of BorderedNewton relative.
    """

    def __init__(self, cavities: list, circulation: AbstractCirculation, free: tf.Tensor):
        if len(cavities) != circulation.ncavities():
            raise ValueError('CavityBorder: {} cavities and a circulation for {}'.format(len(cavities), circulation.ncavities()))
        self._cavities : list                 = list(cavities)
        self._Circulation : AbstractCirculation = circulation
        # 1 on the free unknowns, 0 on the imposed ones
        self._free : np.ndarray               = None if free is None else free.numpy()[:, 0]
        self._nfield : int                    = None
        self._rest : np.ndarray               = None
        # the step: dt, af, displacement, volumes and pressures at its beginning
        self._dt : float                      = None
        self._af : float                      = 0.0
        self._old : np.ndarray                = None
        self._volumes : np.ndarray            = None
        self._pressures : np.ndarray          = None

    def setup(self, nfield: int, rest: np.ndarray):
        """ setup(nfield,rest): the number of unknowns of the displacement, and its value at
            rest for the scale of the volumes """
        self._nfield = nfield
        self._rest   = np.array([cavity.volume(rest) for cavity in self._cavities])

    def rest(self) -> np.ndarray:
        """ rest() returns the volumes of the cavities at rest """
        return(self._rest)

    def size(self) -> int:
        return(len(self._cavities))

    def Circulation(self) -> AbstractCirculation:
        """ Circulation() returns the circulation """
        return(self._Circulation)

    def values(self) -> np.ndarray:
        return(np.array([cavity.pressure() for cavity in self._cavities]))

    def set_values(self, values: np.ndarray):
        for cavity, value in zip(self._cavities, values):
            cavity.set_pressure(float(value))

    def begin_step(self, U: tf.Tensor, dt: float, af: float):
        """ begin_step(U,dt,af) starts a step from the solution U """
        self._dt, self._af = dt, af
        self._old          = U.numpy()[:self._nfield, 0]
        self._volumes      = np.array([cavity.volume(self._old) for cavity in self._cavities])
        self._pressures    = self.values()

    def end_pressures(self) -> np.ndarray:
        """ end_pressures() returns the pressures at the end of the step """
        return((self.values() - self._af * self._pressures) / (1.0 - self._af))

    def _new(self, U: tf.Tensor) -> np.ndarray:
        """ the displacement at the end of the step """
        return((U.numpy()[:self._nfield, 0] - self._af * self._old) / (1.0 - self._af))

    def residual(self, U: tf.Tensor) -> np.ndarray:
        new     = self._new(U)
        flow, _ = self._Circulation.flow(self.end_pressures())
        volume  = np.array([cavity.volume(new) for cavity in self._cavities])
        return((volume - self._volumes + self._dt * flow) / self._rest)

    def _masked(self, vectors: list, n: int) -> np.ndarray:
        """ the vectors as columns of length n, zero on the imposed unknowns """
        out = np.zeros((n, len(vectors)))
        for j, vector in enumerate(vectors):
            out[:self._nfield, j] = vector.ravel()
        return(out if self._free is None else out * self._free[:, None])

    def columns(self, U: tf.Tensor) -> np.ndarray:
        """ dF/dlam: minus the force of a unit pressure, at w """
        w = U.numpy()[:self._nfield, 0]
        return(self._masked([-cavity.load() * cavity.gradient(w) for cavity in self._cavities], U.shape[0]))

    def rows(self, U: tf.Tensor) -> np.ndarray:
        new = self._new(U)
        G   = self._masked([cavity.gradient(new) for cavity in self._cavities], U.shape[0]).T
        return(G / ((1.0 - self._af) * self._rest[:, None]))

    def diagonal(self, U: tf.Tensor) -> np.ndarray:
        _, slope = self._Circulation.flow(self.end_pressures())
        return(self._dt * slope / ((1.0 - self._af) * self._rest[:, None]))
