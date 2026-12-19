#!/usr/bin/env python
"""
    AbstractForm: the pointwise terms of a nonlinear problem.

    Copyright 2022-2023 Cesare Corrado (c.corrado@imperial.ac.uk)
"""
from abc import ABCMeta, abstractmethod


class AbstractForm(metaclass=ABCMeta):
    """
    class AbstractForm
    This class is what a physics must provide to the NonlinearAssembler: the
    functions f0 and f1 of the residual, and their derivatives, at the
    quadrature points (see gpuSolve.matrices.localForms). It knows nothing of
    meshes, elements and sparse matrices.

    Both methods receive, for a batch of elements,
        fields: list (one entry per field) of (values (e,q,i), gradients (e,q,i,J))
        old:    list (one entry per vector given to set_old_states) of lists as
                fields, e.g. the solution at the previous time step
        x:      (e,q,J) position of the quadrature points
        data:   dict of the tensors of element_data(), restricted to the batch
        params: dict of the scalar tensors of parameters()
    They are traced: only TensorFlow operations on the arguments.
    """

    @abstractmethod
    def residual(self, fields: list, old: list, x, data: dict, params: dict) -> dict:
        """ residual(...) returns {field: (f0, f1)}; a zero term is None """
        pass

    @abstractmethod
    def tangent(self, fields: list, old: list, x, data: dict, params: dict) -> dict:
        """ tangent(...) returns {(test field, unknown field): (c00, c01, c10, c11)};
            a zero term is None and a zero block is left out. The blocks that are
            present must not depend on the solution. """
        pass

    def element_data(self) -> dict:
        """ element_data() returns the data given per element, {name: array (nelem,...)} """
        return({})

    def parameters(self) -> dict:
        """ parameters() returns the scalars that change during a run (time, time
            step, load), {name: float}: they are read at every assembly """
        return({})
