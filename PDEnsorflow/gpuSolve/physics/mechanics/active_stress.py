#!/usr/bin/env python
"""
    ActiveStress: stress that the tension of the fibres adds to the passive one.

    D. Ambrosi, S. Pezzuto, "Active stress vs. active strain in mechanobiology:
    constitutive issues", J. Elast. 107 (2012).
    P. Pathmanathan, S.J. Chapman, D.J. Gavaghan, J.P. Whiteley, "Cardiac
    electromechanics: the effect of contraction model on the mathematical problem
    and accuracy of the numerical scheme", Q. J. Mech. Appl. Math. 63 (2010).

    Copyright 2022-2023 Cesare Corrado (c.corrado@imperial.ac.uk)
"""
import numpy as np
import tensorflow as tf
from gpuSolve.physics.mechanics.abstract_tension import AbstractTension


class ActiveStress:
    """
    Class ActiveStress
    With f the direction of the fibres, l = |F f| their stretch and T their
    tension, the second Piola-Kirchhoff stress gets

        S = fraction T(l) g(l) f x f

    and scaling chooses g:
      * 'sqrt' (default): 1/l. T is the force per unit of reference area;
      * 'scaled':         1/l^2. T l is that force;
      * 'constant':       1. T is the stress S itself.

    fractions gives the part of T along the fibres, the sheets and their normals,
    each with the stretch of its own direction in g; the last two need sheets.
    fibres and sheets hold one vector per element. A dispersion of the fibres is
    not included.
    """

    _POWER = {'sqrt': 1, 'scaled': 2, 'constant': 0}

    def __init__(self, tension: AbstractTension, config: dict = None):
        self._fibres : np.ndarray = None
        self._sheets : np.ndarray = None
        self._fractions : tuple   = (1.0, 0.0, 0.0)
        self._scaling : str       = 'sqrt'
        if config is not None:
            for attribute in self.__dict__.keys():
                if attribute[1:] in config.keys():
                    setattr(self, attribute, config[attribute[1:]])
        self._Tension : AbstractTension = tension
        if self._scaling not in self._POWER:
            raise ValueError('ActiveStress: scaling is one of {}'.format(', '.join(self._POWER)))
        if self._fibres is None:
            raise ValueError('ActiveStress: one fibre direction per element is required')
        f                = self._unit(self._fibres)
        self._axes : dict = {'f': f}
        if any(self._fractions[1:]):
            if self._sheets is None:
                raise ValueError('ActiveStress: a tension across the fibres needs the sheet directions')
            s          = np.asarray(self._sheets, dtype=np.float64)
            s          = self._unit(s - np.sum(s * f, axis=1, keepdims=True) * f)
            self._axes.update({'s': s, 'n': np.cross(f, s)})

    @staticmethod
    def _unit(v: np.ndarray) -> np.ndarray:
        v      = np.asarray(v, dtype=np.float64)
        length = np.linalg.norm(v, axis=1, keepdims=True)
        if np.any(length == 0.0):
            raise ValueError('ActiveStress: a direction has length zero')
        return(v / length)

    def Tension(self) -> AbstractTension:
        """ Tension() returns the model of the tension """
        return(self._Tension)

    def nelem(self) -> int:
        """ nelem() returns the number of elements """
        return(self._axes['f'].shape[0])

    def element_data(self) -> dict:
        """ element_data() returns the directions and the data of the tension """
        data = {'active_' + name: axis for name, axis in self._axes.items()}
        data.update(self._Tension.point_data())
        return(data)

    @staticmethod
    def stretch(C: tf.Tensor, axis: tf.Tensor) -> tf.Tensor:
        """ stretch(C,axis) returns the stretch of a direction, shape (e,q) """
        return(tf.sqrt(tf.einsum('eA,eqAB,eB->eq', axis, C, axis)))

    def stress(self, C: tf.Tensor, data: dict, second: bool) -> tuple:
        """ stress(C,data,second) returns S and its tangent 2 dS/dC (None when
            second is False). The tangent is not symmetric with a tension across
            the fibres, which depends on the stretch along them. """
        lf      = self.stretch(C, data['active_f'])
        T, dT   = self._Tension.tension(lf, data, second)
        n       = self._POWER[self._scaling]
        Mf      = tf.einsum('eA,eB->eAB', data['active_f'], data['active_f'])
        S, D    = 0.0, 0.0 if second else None
        for name, fraction in zip('fsn', self._fractions):
            if fraction == 0.0:
                continue
            l   = lf if name == 'f' else self.stretch(C, data['active_' + name])
            M   = tf.einsum('eA,eB->eAB', data['active_' + name], data['active_' + name])
            S   = S + tf.einsum('eq,eAB->eqAB', fraction * T * l**(-n), M)
            if second:
                # the derivative of a stretch l along d is 2 dl/dC = d x d / l
                D = D + tf.einsum('eq,eAB,eCD->eqABCD', fraction * dT * l**(-n) / lf, M, Mf)
                D = D - tf.einsum('eq,eAB,eCD->eqABCD', n * fraction * T * l**(-n - 2), M, M)
        return(S, D)
