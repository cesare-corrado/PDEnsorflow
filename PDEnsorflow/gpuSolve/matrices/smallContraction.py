#!/usr/bin/env python
"""
    Products of the small tensors of the element kernels: einsum and the matrix
    product, written either as the library calls (the default) or as a broadcast
    multiplication followed by a sum.

    The tensors of an element kernel are many and small: one 3x3 matrix, or one
    3x3x3x3 tangent, per quadrature point of each element. tf.einsum and
    tf.linalg.matmul send such products to batched GEMM, which is slow for 3x3
    blocks in float64 (6.2 ms against 0.42 ms for the broadcast form, F^T F of
    17924 elements on an RTX A2000), and which XLA cannot fuse with the
    element-wise operations around it. Written as a broadcast product and a sum,
    a whole kernel compiles into a few fused loops that read each element once:
    the Jacobian of a four-chamber heart (213151 tetrahedra) takes 0.32 s
    instead of 1.68 s.

    The form is chosen when a function is traced, not when it is called:
    NonlinearAssembler traces its batch functions inside broadcast_products(True)
    when its kernels are fused, and the kernels then hold the broadcast form.
    Everything else keeps the library calls, so the default results are the same
    to the last bit.

    Copyright 2022-2023 Cesare Corrado (c.corrado@imperial.ac.uk)
"""
import contextlib
import string

import tensorflow as tf

# the form used by contract() and small_matmul(); changed by broadcast_products()
_BROADCAST : list = [False]


@contextlib.contextmanager
def broadcast_products(on: bool):
    """ broadcast_products(on) is a context in which contract() and small_matmul()
        use the broadcast form when on is True; the previous form comes back on exit """
    previous       = _BROADCAST[0]
    _BROADCAST[0]  = bool(on)
    try:
        yield
    finally:
        _BROADCAST[0] = previous


def broadcasting() -> bool:
    """ broadcasting() returns True when contract() uses the broadcast form """
    return(_BROADCAST[0])


def contract(spec: str, *operands, **kwargs) -> tf.Tensor:
    """ contract(spec,*operands) returns tf.einsum(spec,*operands), computed as a
        broadcast product and a sum inside broadcast_products(True). The keyword
        arguments (e.g. optimize) go to tf.einsum. A specification with no output,
        or a label repeated in one operand, always goes to tf.einsum. """
    if not _BROADCAST[0] or '->' not in spec or len(operands) < 2:
        return(tf.einsum(spec, *operands, **kwargs))
    inputs, output = _labels(spec, operands)
    if any(len(set(labels)) != len(labels) for labels in inputs):
        return(tf.einsum(spec, *operands, **kwargs))
    x, lx = operands[0], inputs[0]
    for k in range(1, len(operands)):
        # a label stays if a later operand or the output has it, and is summed here otherwise
        later = set(''.join(inputs[k + 1:]) + output)
        x, lx = _pair(x, lx, operands[k], inputs[k], later)
    perm = [lx.index(c) for c in output]
    return(x if perm == list(range(len(perm))) else tf.transpose(x, perm))


def small_matmul(a: tf.Tensor, b: tf.Tensor, transpose_a: bool = False, transpose_b: bool = False) -> tf.Tensor:
    """ small_matmul(a,b,transpose_a,transpose_b) returns tf.linalg.matmul of the
        same arguments, computed as a broadcast product inside broadcast_products(True) """
    if not _BROADCAST[0]:
        return(tf.linalg.matmul(a, b, transpose_a=transpose_a, transpose_b=transpose_b))
    left  = '...ji' if transpose_a else '...ij'
    right = '...kj' if transpose_b else '...jk'
    return(contract('{},{}->...ik'.format(left, right), a, b))


def _labels(spec: str, operands: tuple) -> tuple:
    """ the labels of the operands and of the output, with the ellipsis replaced by
        labels of their own (the trailing dimensions of the longest one) """
    inputs, output = spec.replace(' ', '').split('->')
    inputs = inputs.split(',')
    spare  = [c for c in string.ascii_letters if c not in spec]
    counts = [len(op.shape) - len(s.replace('...', '')) if '...' in s else 0 for s, op in zip(inputs, operands)]
    nell   = max(counts)
    ell    = ''.join(spare[:nell])
    inputs = [s.replace('...', ell[nell - n:]) for s, n in zip(inputs, counts)]
    return(inputs, output.replace('...', ell))


def _pair(x: tf.Tensor, lx: str, y: tf.Tensor, ly: str, later: set) -> tuple:
    """ the product of x and y (labels lx, ly), summed on the labels that no later
        operand nor the output has; returns it with its labels """
    kept   = list(dict.fromkeys([c for c in lx + ly if c in later]))
    summed = [c for c in dict.fromkeys(lx + ly) if c not in later]
    full   = kept + summed
    prod   = _place(x, lx, full) * _place(y, ly, full)
    if len(summed) > 0:
        prod = tf.reduce_sum(prod, axis=list(range(len(kept), len(full))))
    return(prod, ''.join(kept))


def _place(x: tf.Tensor, labels: str, full: list) -> tf.Tensor:
    """ x with its axes in the order of full, and an axis of size 1 for each label
        of full that it does not have """
    perm  = sorted(range(len(labels)), key=lambda i: full.index(labels[i]))
    if perm != list(range(len(labels))):
        x = tf.transpose(x, perm)
    have  = [labels[i] for i in perm]
    shape = tf.shape(x)
    new   = []
    for c in full:
        new.append(shape[have.index(c)] if c in have else 1)
    return(tf.reshape(x, tf.stack(new)))
