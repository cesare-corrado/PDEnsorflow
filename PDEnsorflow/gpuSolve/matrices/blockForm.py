#!/usr/bin/env python
"""
    BlockForm: one block of the Jacobian of another form.

    Copyright 2022-2023 Cesare Corrado (c.corrado@imperial.ac.uk)
"""
from gpuSolve.matrices.abstractForm import AbstractForm


class BlockForm(AbstractForm):
    """
    class BlockForm
    This class keeps one block (test field, unknown field) of the tangent of a form,
    e.g. the divergence matrix of a flow. The others are neither computed nor stored.
    """

    def __init__(self, form: AbstractForm, block: tuple):
        self._Form : AbstractForm = form
        self._block : tuple       = block

    def element_data(self) -> dict:
        return(self._Form.element_data())

    def parameters(self) -> dict:
        return(self._Form.parameters())

    def residual(self, fields: list, old: list, x, data: dict, params: dict) -> dict:
        return({self._block[0]: self._Form.residual(fields, old, x, data, params)[self._block[0]]})

    def tangent(self, fields: list, old: list, x, data: dict, params: dict) -> dict:
        return({self._block: self._Form.tangent(fields, old, x, data, params)[self._block]})
