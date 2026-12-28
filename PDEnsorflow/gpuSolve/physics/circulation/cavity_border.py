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
        # the pressures of w (the unknowns) of the last step, those of its equations;
        # None before a step of the solid with the circulation
        self._last_w : np.ndarray             = None
        # the flows of the last pressures, (pressures, flow, slope): residual() and
        # diagonal() of one Newton iteration ask for the same ones, and with CircAdapt
        # each costs an integration per cavity and one more; dropped by begin_step,
        # after which the circulation is at a new step or its valves have changed. On by
        # default: the results are the same to the bit (closed loop of Tests/FEM/Elasticity,
        # 0.1 beats: 70 calls instead of 123, 3.5 s instead of 6.4 s of 35 s)
        self._flows : tuple                   = None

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
        self._flows        = None

    def _flow(self) -> tuple:
        """ the flow and its derivative at end_pressures() """
        pressures = self.end_pressures()
        if self._flows is None or not np.array_equal(self._flows[0], pressures):
            self._flows = (pressures.copy(),) + tuple(self._Circulation.flow(pressures))
        return(self._flows[1], self._flows[2])

    def end_pressures(self) -> np.ndarray:
        """ end_pressures() returns the pressures at the end of the step: the unknowns are
            those of w, (1 - af) p_new + af p_old, exact for a pressure linear in time. An
            error of p_old goes to p_new times -af/(1 - af) = -rho_inf: it decays, except
            with rho_inf = 1 (the mid-point rule), where the pressures oscillated without
            end (1.198 -0.275 1.832 0.336 2.12 0.336 ... where the steady value is 1.186)
            and opened a valve that stays closed, the oscillation of the multipliers of
            the trapezoidal rule. There the pressures are those of w: first order in dt
            while they change (0.300 0.45 0.745 1.04 for 0.30 0.60 0.89 1.19 on a ramp in
            steps of 3; errors 8.6e-2 2.2e-2 4.5e-3 with dt 3 1.5 0.75 at the end of a
            beat), exact when they stay, and they do not oscillate. A line through the pressures of
            w of two steps instead overshot where the ramp stopped (1.257), and its volumes
            were 0.76 away where those of this formula were 1e-6. Near 1 the
            extrapolation stays, and an error decays slowly: 0.99 per step at rho_inf =
            0.99 (1.186 1.185 1.186 1.185 after a ramp); prefer rho_inf <= 0.9 or 1. """
        if self._af >= 0.5:
            return(self.values())
        return((self.values() - self._af * self._pressures) / (1.0 - self._af))

    def _slope_factor(self) -> float:
        """ d p_new / d lam, see end_pressures """
        return(1.0 if self._af >= 0.5 else 1.0 / (1.0 - self._af))

    def commit(self, pressures_of_w: np.ndarray):
        """ commit(pressures_of_w) keeps the pressures of w of the step just taken, those
            of its equations (see ElasticitySolver.reaction) """
        self._last_w = np.array(pressures_of_w, dtype=np.float64)

    def forget(self):
        """ forget() drops the pressures of the last step: the solid moved without the
            circulation (solve, set_U) """
        self._last_w = None

    def last_w(self) -> np.ndarray:
        """ last_w() returns the pressures of w of the last step, None before one """
        return(self._last_w)

    def _new(self, U: tf.Tensor) -> np.ndarray:
        """ the displacement at the end of the step """
        return((U.numpy()[:self._nfield, 0] - self._af * self._old) / (1.0 - self._af))

    def residual(self, U: tf.Tensor) -> np.ndarray:
        new     = self._new(U)
        flow, _ = self._flow()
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
        _, slope = self._flow()
        return(self._dt * slope * self._slope_factor() / self._rest[:, None])
