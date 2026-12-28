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
from gpuSolve.matrices.smallContraction import contract
from gpuSolve.physics.mechanics.abstract_material import unit_vectors
from gpuSolve.physics.mechanics.abstract_tension import AbstractTension


class ActiveStress:
    """
    Class ActiveStress
    With f the direction of the fibres, l = |F f| their stretch and T their
    tension, the second Piola-Kirchhoff stress gets

        S = fraction T(l) g(l) f x f

    and scaling chooses g:
      * 'sqrt' (default): 1/l. T is the force per unit of reference area;
      * 'scaled':         1/l^2. T / l is that force (|F S f| = T g l);
      * 'constant':       1. T is the stress S itself.

    fractions gives the part of T along the fibres, the sheets and their normals,
    each with the stretch of its own direction in g; the last two need sheets.
    fibres and sheets hold one vector per element, or one per quadrature point, shape
    (nelem,nq,3) (see quadrature_points). A dispersion of the fibres is
    not included.

    set_interpolation(alpha,T0,l0) is for a configuration between two times, as in the
    generalized-alpha method (see TimeScheme): the tension there is
        (1 - alpha) T(l_end) + alpha T0,   l_end = (l - alpha l0) / (1 - alpha),
    with T0 and l0 the tension and the stretch at the beginning of the step, and T the
    model at its end. With alpha = 0 it is T(l).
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
        # alpha (nelem,1), tension and stretch (nelem,npoints) at the beginning of the
        # step, see set_interpolation; None for the end of the step
        self._interpolation : tuple     = None
        if self._scaling not in self._POWER:
            raise ValueError('ActiveStress: scaling is one of {}'.format(', '.join(self._POWER)))
        if self._fibres is None:
            raise ValueError('ActiveStress: the fibre directions are required')
        f                = unit_vectors(self._fibres, 'ActiveStress')
        self._axes : dict = {'f': f}
        if any(self._fractions[1:]):
            if self._sheets is None:
                raise ValueError('ActiveStress: a tension across the fibres needs the sheet directions')
            s          = unit_vectors(self._sheets, 'ActiveStress')
            s          = unit_vectors(s - np.sum(s * f, axis=-1, keepdims=True) * f, 'ActiveStress')
            self._axes.update({'s': s, 'n': np.cross(f, s)})

    def Tension(self) -> AbstractTension:
        """ Tension() returns the model of the tension """
        return(self._Tension)

    def nelem(self) -> int:
        """ nelem() returns the number of elements """
        return(self._axes['f'].shape[0])

    def set_interpolation(self, alpha: float, tension: np.ndarray, stretch: np.ndarray):
        """ set_interpolation(alpha,tension,stretch) evaluates the tension at the time
            t_old + (1 - alpha) dt, with the tension and the stretch at t_old, shape
            (nelem,npoints); see the class. The assembler sees it after its
            update_element_data """
        if not 0.0 <= alpha < 1.0:
            raise ValueError('ActiveStress: alpha = {}, expected a value from 0 to 1 (excluded)'.format(alpha))
        tension = np.asarray(tension, dtype=np.float64)
        self._interpolation = (np.full((tension.shape[0], 1), alpha), tension, np.asarray(stretch, dtype=np.float64))

    def interpolation(self) -> tuple:
        """ interpolation() returns what set_interpolation gave (None for the end of the
            step), for set_interpolation_state """
        return(self._interpolation)

    def set_interpolation_state(self, state: tuple):
        """ set_interpolation_state(state) gives back an interpolation() """
        self._interpolation = state

    def element_data(self) -> dict:
        """ element_data() returns the directions and the data of the tension """
        data = {'active_' + name: axis for name, axis in self._axes.items()}
        data.update(self._Tension.point_data())
        if self._interpolation is not None:
            data.update(dict(zip(('active_alpha', 'active_T0', 'active_l0'), self._interpolation)))
        return(data)

    @staticmethod
    def stretch(C: tf.Tensor, axis: tf.Tensor) -> tf.Tensor:
        """ stretch(C,axis) returns the stretch of a direction, shape (e,q) """
        return(tf.sqrt(contract('...A,...AB,...B->...', axis, C, axis)))

    def stress(self, C: tf.Tensor, data: dict, second: bool) -> tuple:
        """ stress(C,data,second) returns S and its tangent 2 dS/dC (None when
            second is False). The tangent is not symmetric with a tension across
            the fibres, which depends on the stretch along them. """
        lf      = self.stretch(C, data['active_f'])
        if 'active_alpha' in data:
            # d/dl of (1 - alpha) T(l_end) is T'(l_end): dT does not change
            alpha   = data['active_alpha']
            T, dT   = self._Tension.tension((lf - alpha * data['active_l0']) / (1.0 - alpha), data, second)
            T       = (1.0 - alpha) * T + alpha * data['active_T0']
        else:
            T, dT   = self._Tension.tension(lf, data, second)
        n       = self._POWER[self._scaling]
        Mf      = contract('eqA,eqB->eqAB', data['active_f'], data['active_f'])
        S, D    = 0.0, 0.0 if second else None
        four    = (..., None, None, None, None)
        for name, fraction in zip('fsn', self._fractions):
            if fraction == 0.0:
                continue
            l   = lf if name == 'f' else self.stretch(C, data['active_' + name])
            M   = contract('eqA,eqB->eqAB', data['active_' + name], data['active_' + name])
            S   = S + (fraction * T * l**(-n))[..., None, None] * M
            if second:
                # the derivative of a stretch l along d is 2 dl/dC = d x d / l
                D = D + (fraction * dT * l**(-n) / lf)[four] * contract('eqAB,eqCD->eqABCD', M, Mf)
                D = D - (n * fraction * T * l**(-n - 2))[four] * contract('eqAB,eqCD->eqABCD', M, M)
        return(S, D)
