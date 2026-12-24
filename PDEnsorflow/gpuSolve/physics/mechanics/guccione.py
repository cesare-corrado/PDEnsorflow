#!/usr/bin/env python
"""
    Guccione: transversely isotropic exponential material of the myocardium.

    J.M. Guccione, A.D. McCulloch, L.K. Waldman, "Passive material properties of
    intact ventricular myocardium determined from a cylindrical model",
    J. Biomech. Eng. 113 (1991).

    Copyright 2022-2023 Cesare Corrado (c.corrado@imperial.ac.uk)
"""
import numpy as np
import tensorflow as tf
from gpuSolve.matrices.smallContraction import contract, small_matmul
from gpuSolve.physics.mechanics.abstract_material import AbstractMaterial, unit_vectors, per_element


class Guccione(AbstractMaterial):
    """
    Class Guccione
    W = c/2 (exp Q - 1), Ebar = (Cbar - I)/2, f the direction of the fibre:
        Q = bf Eff^2 + bt (Ess^2 + Enn^2 + 2 Esn^2) + 2 bfs (Efs^2 + Efn^2)
    Q = Ebar : A(Ebar), and with M = f x f the operator A needs no sheet direction:
        A(E) = bt E + (bfs - bt) (M E + E M) + (bf - 2 bfs + bt) (E : M) M
    fibres holds one vector per element, e.g. Domain().Fibres(), or one per quadrature
    point, shape (nelem,nq,3) (see quadrature_points): better where they turn fast.
    c, bf, bt and bfs are numbers, or one value per element: the parts of a heart differ
    in stiffness, and one material with values per element costs one evaluation where a
    material per part (RegionMaterial) costs one per part.
    """
    PARAMETERS = ('c', 'bf', 'bt', 'bfs')

    def __init__(self, config: dict = None):
        self._c : float             = 0.876
        self._bf : float            = 18.48
        self._bt : float            = 3.58
        self._bfs : float           = 1.627
        self._fibres : np.ndarray   = None
        super().__init__(config)
        if self._fibres is None:
            raise ValueError('Guccione: the fibre directions are required')
        self._fibres    = unit_vectors(self._fibres, 'Guccione')
        self._cells : dict = per_element(self, self.PARAMETERS, self._fibres.shape[0], 'Guccione')

    def c(self):
        """ c() returns the stiffness c: a number or one value per element """
        return(self._c)

    def element_data(self) -> dict:
        data = {'fibre': self._fibres}
        data.update({'guccione_' + name: value for name, value in self._cells.items()})
        return(data)

    def _value(self, data: dict, name: str, rank: int):
        """ the parameter name: the number, or the values of the elements of the batch
            with rank more axes of length 1 after the axis of the quadrature points """
        if name not in self._cells:
            return(getattr(self, '_' + name))
        return(data['guccione_' + name][(Ellipsis,) + (None,) * rank])

    def _operator(self, E: tf.Tensor, M: tf.Tensor, data: dict) -> tf.Tensor:
        bf, bt, bfs = (self._value(data, name, 2) for name in ('bf', 'bt', 'bfs'))
        ME = small_matmul(M, E)
        EM = tf.reduce_sum(E * M, axis=(-2, -1), keepdims=True)
        return(bt * E + (bfs - bt) * (ME + tf.linalg.matrix_transpose(ME))
               + (bf - 2.0 * bfs + bt) * EM * M)

    def _strain(self, Cbar: tf.Tensor, data: dict) -> tuple:
        eye = tf.eye(3, dtype=Cbar.dtype)
        E   = 0.5 * (Cbar - eye)
        M   = contract('eqA,eqB->eqAB', data['fibre'], data['fibre']) * tf.ones_like(E)
        AE  = self._operator(E, M, data)
        return(M, AE, tf.reduce_sum(E * AE, axis=(-2, -1)))

    def energy(self, Cbar: tf.Tensor, data: dict) -> tf.Tensor:
        _, _, Q = self._strain(Cbar, data)
        return(0.5 * self._value(data, 'c', 0) * (tf.exp(Q) - 1.0))

    def derivatives(self, Cbar: tf.Tensor, data: dict, second: bool) -> tuple:
        # 2 d/dCbar = d/dEbar
        M, AE, Q = self._strain(Cbar, data)
        scale    = (self._value(data, 'c', 0) * tf.exp(Q))[..., None, None]
        if not second:
            return(scale * AE, None)
        bf, bt, bfs = (self._value(data, name, 4) for name in ('bf', 'bt', 'bfs'))
        eye  = tf.eye(3, dtype=Cbar.dtype)
        unit = 0.5 * (contract('AC,BD->ABCD', eye, eye) + contract('AD,BC->ABCD', eye, eye))
        MI   = contract('eqAC,BD->eqABCD', M, eye)
        # symmetric part of M E + E M in both pairs of indices
        MI   = 0.5 * (MI + tf.transpose(MI, (0, 1, 2, 3, 5, 4)))
        MI   = MI + tf.transpose(MI, (0, 1, 3, 2, 4, 5))
        A    = (bt * unit + (bfs - bt) * MI
                + (bf - 2.0 * bfs + bt) * contract('eqAB,eqCD->eqABCD', M, M))
        return(scale * AE, scale[..., None, None] * (A + 2.0 * contract('eqAB,eqCD->eqABCD', AE, AE)))

    def shear_modulus(self) -> float:
        # W is c/2 A for small strains, mu E:E for an isotropic material; with values per
        # element, the softest one, whose pressure block is the worst conditioned
        stiff = np.maximum(np.maximum(self._bt, self._bfs), self._bf)
        return(float(np.min(0.5 * np.asarray(self._c) * stiff)))
