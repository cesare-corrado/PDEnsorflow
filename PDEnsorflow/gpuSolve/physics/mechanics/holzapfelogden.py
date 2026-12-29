#!/usr/bin/env python
"""
    HolzapfelOgden: orthotropic exponential material of the myocardium.

    G.A. Holzapfel, R.W. Ogden, "Constitutive modelling of passive myocardium: a structurally
    based framework for material characterization", Phil. Trans. R. Soc. A 367 (2009).
    R. Arostica et al., "A software benchmark for cardiac elastodynamics", CMAME 435 (2025).

    Copyright 2022-2023 Cesare Corrado (c.corrado@imperial.ac.uk)
"""
import numpy as np
import tensorflow as tf
from gpuSolve.matrices.smallContraction import contract
from gpuSolve.physics.mechanics.abstract_material import AbstractMaterial, unit_vectors


class HolzapfelOgden(AbstractMaterial):
    """
    Class HolzapfelOgden
    With f the direction of the fibre, s the one of the sheet and I1 the trace of Cbar,
        W = a/(2b) (exp(b (I1 - 3)) - 1)
            + sum over i = f, s of ai/(2bi) h(Ii) (exp(bi (Ii - 1)^2) - 1),  Ii = i . C i
            + afs/(2bfs) (exp(bfs Ifs^2) - 1),                             Ifs = f . C s
    The terms of the directions depend on C, with its change of volume. A fibre does not
    resist compression: h is a step at Ii = 1 (switch None, the default, which keeps the
    term convex), or h = 1/(1 + exp(-switch (Ii - 1))). The
    smooth h multiplies the energy: its terms h'' e + 2 h' e' are negative just below
    Ii = 1 (-2.96 kPa at Ii = 0.984 with switch 100, where a = 0.059 kPa), so the material
    is not convex there, and a cantilever in fibre compression stopped at 39% of its load
    with switch 100 where the step reached it. The step has a cost too: the stiffness of
    a fibre jumps from 0 to af at I = 1, so from rest Newton needs short first steps of
    the load (the cantilever failed with a first step of 1/16 or more, and took all of its
    load from a first step of 1/32, in 14 steps). The benchmark (Arostica et al. 2025)
    writes the switch of its Eq. 3 as "chi(x) = x if x > 1 and 0 elsewise", gives the
    smooth h, which goes from 0 to 1, as "a suggested approximation" of it, and lists
    k = 100 in its tables of parameters. The step here (1 for Ii > 1) is the limit of
    that approximation for a large k; switch 100 is its
    problem (Tests/FEM/Elasticity/heartbeat.py sets it). On its ventricle the step is 0.98
    mm from the mean of the groups in case 0B, switch 100 0.96 mm (both 0.36 mm in case 0A
    and 0.40 mm in case 1).
    fibres and sheets hold one vector per element, or one per quadrature point, shape
    (nelem,nq,3); the sheets are made orthogonal to the fibres.
    The default values (kPa) are those of the benchmark.
    """

    def __init__(self, config: dict = None):
        self._a : float           = 0.059
        self._b : float           = 8.023
        self._af : float          = 18.472
        self._bf : float          = 16.026
        self._as : float          = 2.481
        self._bs : float          = 11.120
        self._afs : float         = 0.216
        self._bfs : float         = 11.436
        self._switch : float      = None
        self._fibres : np.ndarray = None
        self._sheets : np.ndarray = None
        super().__init__(config)
        if self._fibres is None or self._sheets is None:
            raise ValueError('HolzapfelOgden: the directions of the fibres and of the sheets are required')
        self._fibres = unit_vectors(self._fibres, 'HolzapfelOgden')
        sheets       = unit_vectors(self._sheets, 'HolzapfelOgden')
        self._sheets = unit_vectors(sheets - np.sum(sheets * self._fibres, axis=-1, keepdims=True) * self._fibres, 'HolzapfelOgden')

    def element_data(self) -> dict:
        return({'fibre': self._fibres, 'sheet': self._sheets})

    # ---- the isotropic term, of Cbar -----------------------------------------
    def energy(self, Cbar: tf.Tensor, data: dict) -> tf.Tensor:
        return(0.5 * self._a / self._b * (tf.exp(self._b * (tf.linalg.trace(Cbar) - 3.0)) - 1.0))

    def derivatives(self, Cbar: tf.Tensor, data: dict, second: bool) -> tuple:
        eye   = tf.eye(3, dtype=Cbar.dtype)
        slope = (self._a * tf.exp(self._b * (tf.linalg.trace(Cbar) - 3.0)))[..., None, None]
        if not second:
            return(slope * eye, None)
        return(slope * eye, 2.0 * self._b * slope[..., None, None] * contract('AB,CD->ABCD', eye, eye))

    # ---- the terms of the directions, of C -----------------------------------
    def _along(self, x: tf.Tensor, a: float, b: float) -> tuple:
        """ the term of a direction, with its two derivatives with respect to I, from
            x = I - 1 """
        grow   = tf.exp(b * x * x)
        e      = 0.5 * a / b * (grow - 1.0)
        e1     = a * x * grow
        e2     = a * grow * (1.0 + 2.0 * b * x * x)
        if self._switch is None:
            h  = tf.cast(x > 0.0, x.dtype)
            return(h * e, h * e1, h * e2)
        h      = tf.sigmoid(self._switch * x)
        h1     = self._switch * h * (1.0 - h)
        h2     = self._switch * h1 * (1.0 - 2.0 * h)
        return(h * e, h1 * e + h * e1, h2 * e + 2.0 * h1 * e1 + h * e2)

    def _across(self, I: tf.Tensor) -> tuple:
        """ the term of the shear between fibre and sheet, with its two derivatives """
        grow = tf.exp(self._bfs * I * I)
        return(0.5 * self._afs / self._bfs * (grow - 1.0), self._afs * I * grow,
               self._afs * grow * (1.0 + 2.0 * self._bfs * I * I))

    def _terms(self, C: tf.Tensor, data: dict) -> list:
        """ (energy, first derivative, second derivative, 2 dI/dC) of the three terms """
        f, s = data['fibre'], data['sheet']
        I    = lambda x, y: contract('...A,...AB,...B->...', x, C, y)
        # I - 1 as f . (C - 1) f, zero at rest: f . C f - 1 is |f|^2 - 1 there, +-2e-16 by
        # the rounding of the unit vectors, and the step switch took a fibre as stretched
        # at some points and not at others (the tangent of af, 300 times a), with another
        # choice on the GPU: the stiffness at rest differed by 0.22, and a step with the
        # damping of the stiffness by 1.3e-2
        x    = lambda y: contract('...A,...AB,...B->...', y, C - tf.eye(C.shape[-1], dtype=C.dtype), y)
        M    = lambda x, y: contract('eqA,eqB->eqAB', x, y)
        return([(*self._along(x(f), self._af, self._bf), 2.0 * M(f, f)),
                (*self._along(x(s), self._as, self._bs), 2.0 * M(s, s)),
                (*self._across(I(f, s)), M(f, s) + M(s, f))])

    def energy_of_volume(self, C: tf.Tensor, data: dict) -> tf.Tensor:
        return(sum(term[0] for term in self._terms(C, data)))

    def derivatives_of_volume(self, C: tf.Tensor, data: dict, second: bool) -> tuple:
        S, D = 0.0, 0.0 if second else None
        for _, first, curve, M in self._terms(C, data):
            S     = S + first[..., None, None] * M
            if second:
                D = D + curve[..., None, None, None, None] * contract('eqAB,eqCD->eqABCD', M, M)
        return(S, D)

    def shear_modulus(self) -> float:
        # the scale of the preconditioner of the pressure: the fibres, at rest half of their
        # stiffness with the smooth switch. With the step they have none at rest, and the
        # shear at rest is a + afs; but the stretched fibres of a beating ventricle are
        # stiff: with a + afs the closed loop of Tests/FEM/Elasticity took 14657 GMRES
        # iterations in 255 ms where this value took 7321 (a cantilever in fibre
        # compression gained: 1997 against 2561), so the value stays for both switches
        return(self._a + max(self._af, self._as, self._afs))
