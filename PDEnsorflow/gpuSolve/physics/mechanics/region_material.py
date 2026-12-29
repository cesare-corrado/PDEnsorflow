#!/usr/bin/env python
"""
    RegionMaterial: a different material law in each part of the body, e.g. the
    myocardium of a heart (Guccione) and its valve planes (neo-Hooke).
    Copyright 2022-2023 Cesare Corrado (c.corrado@imperial.ac.uk)
"""
import numpy as np
import tensorflow as tf
from gpuSolve.physics.mechanics.abstract_material import AbstractMaterial


class RegionMaterial(AbstractMaterial):
    """
    Class RegionMaterial
    W = sum_k chi_k W_k, with chi_k = 1 on the elements of material k and 0 elsewhere.
    config:
      * 'materials': the list of the materials, each one with the element data of all
        the elements (e.g. its fibres);
      * 'index': one integer per element, the position in materials of its material.
    Every material is evaluated on every element of a batch and masked out where it does
    not belong: the batches keep one shape, so the assembly does not trace again. The
    cost is one evaluation per material: one law with values per element (Guccione,
    NeoHooke) is cheaper than one material per region with the same law.
    """

    def __init__(self, config: dict = None):
        self._materials : list    = None
        self._index : np.ndarray  = None
        super().__init__(config)
        if not self._materials:
            raise ValueError('RegionMaterial: the materials are required')
        if self._index is None:
            raise ValueError('RegionMaterial: the index of the material of each element is required')
        self._index = np.asarray(self._index).ravel()
        if not np.issubdtype(self._index.dtype, np.integer):
            raise ValueError('RegionMaterial: the index must hold integers')
        if self._index.min() < 0 or self._index.max() >= len(self._materials):
            raise ValueError('RegionMaterial: the index must be between 0 and {}'.format(len(self._materials) - 1))

    def materials(self) -> list:
        """ materials() returns the list of the materials """
        return(self._materials)

    def index(self) -> np.ndarray:
        """ index() returns the position in materials() of the material of each element """
        return(self._index)

    def element_data(self) -> dict:
        # the data of each material under its own prefix: two of them may have fibres
        data = {}
        for k, material in enumerate(self._materials):
            for name, value in material.element_data().items():
                data['m{}_{}'.format(k, name)] = value
            data['m{}_weight'.format(k)] = (self._index == k).astype(np.float64)[:, None]
        return(data)

    def _own(self, data: dict, k: int) -> dict:
        """ the element data of material k, without its prefix """
        prefix = 'm{}_'.format(k)
        return({key[len(prefix):]: value for key, value in data.items() if key.startswith(prefix)})

    def _sum(self, terms: list):
        """ the sum of the terms that are not None, weighted by their mask; None if none
            is left. A term is (weight shape (e,1), tensor shape (e,q,...)) """
        # where, not a product: an overflow of a material outside its region (exp(1024) of
        # the fibres of HolzapfelOgden) gave 0 * inf = NaN in the region that is there
        kept = [tf.where(w[(Ellipsis,) + (None,) * (len(t.shape) - 2)] > 0.0,
                         w[(Ellipsis,) + (None,) * (len(t.shape) - 2)] * t, tf.zeros_like(t)) for w, t in terms if t is not None]
        return(None if len(kept) == 0 else tf.add_n(kept))

    def energy(self, Cbar: tf.Tensor, data: dict) -> tf.Tensor:
        terms = []
        for k, material in enumerate(self._materials):
            own = self._own(data, k)
            terms.append((own['weight'], material.energy(Cbar, own)))
        return(self._sum(terms))

    def derivatives(self, Cbar: tf.Tensor, data: dict, second: bool) -> tuple:
        first, tangent = [], []
        for k, material in enumerate(self._materials):
            own  = self._own(data, k)
            S, D = material.derivatives(Cbar, own, second)
            first.append((own['weight'], S))
            tangent.append((own['weight'], D))
        return(self._sum(first), self._sum(tangent) if second else None)

    def energy_of_volume(self, C: tf.Tensor, data: dict) -> tf.Tensor:
        terms = []
        for k, material in enumerate(self._materials):
            own = self._own(data, k)
            terms.append((own['weight'], material.energy_of_volume(C, own)))
        return(self._sum(terms))

    def derivatives_of_volume(self, C: tf.Tensor, data: dict, second: bool) -> tuple:
        first, tangent = [], []
        for k, material in enumerate(self._materials):
            own  = self._own(data, k)
            S, D = material.derivatives_of_volume(C, own, second)
            first.append((own['weight'], S))
            tangent.append((own['weight'], D))
        return(self._sum(first), self._sum(tangent) if second else None)

    def shear_modulus(self) -> float:
        # of the softest material that has elements: its pressure block is the worst
        # conditioned, and the preconditioner of the mixed formulation is scaled for it
        used = np.unique(self._index)
        return(float(min(self._materials[k].shear_modulus() for k in used)))
