#!/usr/bin/env python
"""
    Local vectors and matrices of a general nonlinear problem, for a batch of
    elements, on the device.

    Every problem of the library, scalar or vectorial, has a residual of the form

        R(v) = int f0(u, grad u) . v + f1(u, grad u) : grad v

    so the only thing that changes from one to the other is the two functions f0
    and f1 at the quadrature points. The local matrix is the derivative of the
    local vector, and needs the four derivatives

        c00 = d f0 / d u,   c01 = d f0 / d grad u,
        c10 = d f1 / d u,   c11 = d f1 / d grad u.

    The test field v and the unknown field u may belong to different spaces and
    have a different number of components: the same two functions build the
    blocks of a mixed problem, e.g. the pressure-velocity coupling.
    (M.G. Knepley, J. Brown, K. Rupp, B.F. Smith, "Achieving high performance
    with unified residual evaluation", arXiv:1309.1204, 2013.)

    Indices: e element, q quadrature point, a,b local nodes, i,k components,
    J,L space directions. A term that is zero is passed as None and costs nothing.

    Copyright 2022-2023 Cesare Corrado (c.corrado@imperial.ac.uk)
"""
import tensorflow as tf
from gpuSolve.matrices.smallContraction import contract


def local_vector(f0: tf.Tensor, f1: tf.Tensor, N: tf.Tensor, G: tf.Tensor, wdx: tf.Tensor) -> tf.Tensor:
    """ local_vector(f0,f1,N,G,wdx) returns the local vectors, shape (e,a,i)
    Input:
        f0:  (e,q,i)   coefficient of the test function, or None
        f1:  (e,q,i,J) coefficient of its gradient, or None
        N:   (q,a)     test functions
        G:   (e,q,a,J) gradients of the test functions
        wdx: (e,q)     quadrature weights times the element measure
    """
    out = None
    if f0 is not None:
        out = contract('eq,eqi,qa->eai', wdx, f0, N)
    if f1 is not None:
        term = contract('eqiJ,eqaJ->eai', f1 * wdx[:, :, tf.newaxis, tf.newaxis], G)
        out  = term if out is None else out + term
    return(out)


def local_matrix(c00: tf.Tensor, c01: tf.Tensor, c10: tf.Tensor, c11: tf.Tensor,
                 N: tf.Tensor, G: tf.Tensor, Nu: tf.Tensor, Gu: tf.Tensor, wdx: tf.Tensor) -> tf.Tensor:
    """ local_matrix(c00,c01,c10,c11,N,G,Nu,Gu,wdx) returns the local matrices,
        shape (e,a,i,b,k): row (a,i), column (b,k)
    Input:
        c00: (e,q,i,k)     c01: (e,q,i,k,L)
        c10: (e,q,i,J,k)   c11: (e,q,i,J,k,L)     each of them may be None
        N,G:   test functions and gradients, as in local_vector
        Nu,Gu: the same for the unknown field
        wdx: (e,q) quadrature weights times the element measure
    """
    # the coefficients are contracted with the unknown field first: what is left
    # is the coefficient of v and the one of grad v, as in local_vector
    val = None
    grd = None
    if c00 is not None:
        val = contract('eqik,qb->eqibk', c00, Nu)
    if c01 is not None:
        term = contract('eqikL,eqbL->eqibk', c01, Gu)
        val  = term if val is None else val + term
    if c10 is not None:
        grd = contract('eqiJk,qb->eqiJbk', c10, Nu)
    if c11 is not None:
        term = contract('eqiJkL,eqbL->eqiJbk', c11, Gu)
        grd  = term if grd is None else grd + term
    out = None
    if val is not None:
        out = contract('eqibk,qa->eaibk', val * wdx[:, :, tf.newaxis, tf.newaxis, tf.newaxis], N)
    if grd is not None:
        term = contract('eqiJbk,eqaJ->eaibk', grd * wdx[:, :, tf.newaxis, tf.newaxis, tf.newaxis, tf.newaxis], G)
        out  = term if out is None else out + term
    return(out)
