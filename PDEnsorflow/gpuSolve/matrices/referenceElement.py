#!/usr/bin/env python
"""
    Reference simplices (edge, triangle, tetrahedron): quadrature rules, and
    shape functions of order 1 and 2 with their derivatives.

    Local node order: the vertices, then (order 2) the middle of every edge in
    the order of LOCAL_EDGES. The first vertex is the origin of the reference
    coordinates, as in gpuSolve.entities.triangulation.

    Closed-form rules: A.H. Stroud, "Approximate calculation of multiple
    integrals", Prentice-Hall (1971).

    Copyright 2022-2023 Cesare Corrado (c.corrado@imperial.ac.uk)
"""
import itertools
import numpy as np
from scipy.special import roots_jacobi

ELEMENT_DIM = {'Edges': 1, 'Trias': 2, 'Tetras': 3}

LOCAL_EDGES = {'Edges':  np.array([[0, 1]]),
               'Trias':  np.array([[0, 1], [1, 2], [0, 2]]),
               'Tetras': np.array([[0, 1], [1, 2], [0, 2], [0, 3], [1, 3], [2, 3]])}


def _symmetric_points(dim: int, barycentric: tuple) -> np.ndarray:
    """ all the distinct permutations of a point given by its barycentric coordinates """
    points = sorted(set(itertools.permutations(barycentric)))
    return(np.array(points)[:, 1:dim + 1])


def quadrature(elemtype: str, degree: int) -> tuple:
    """ quadrature(elemtype,degree) returns the points, shape (nq,dim), and the
        weights, shape (nq,), of a rule that integrates exactly the polynomials
        up to degree. The weights sum to 1: they multiply the element measure.
    """
    dim = ELEMENT_DIM[elemtype]
    if dim == 1:
        x, w = np.polynomial.legendre.leggauss(degree // 2 + 1)
        return(0.5 * (x[:, np.newaxis] + 1.0), 0.5 * w)
    if degree <= 1:
        return(np.full((1, dim), 1.0 / (dim + 1)), np.ones(1))
    if degree == 2:
        a = {2: 1.0 / 6.0, 3: (5.0 - np.sqrt(5.0)) / 20.0}[dim]
        x = _symmetric_points(dim, (1.0 - dim * a,) + (a,) * dim)
        return(x, np.full(dim + 1, 1.0 / (dim + 1)))
    if degree <= 5:
        # 7 points on the triangle and 15 on the tetrahedron, all the weights positive
        s = np.sqrt(15.0)
        if dim == 2:
            orbits = [((1 / 3, 1 / 3, 1 / 3), 9.0 / 40.0)]
            for sign in (-1.0, 1.0):
                a = (6.0 + sign * s) / 21.0
                orbits.append(((1.0 - 2.0 * a, a, a), (155.0 + sign * s) / 1200.0))
        else:
            orbits = [((0.25, 0.25, 0.25, 0.25), 16.0 / 135.0)]
            for sign in (-1.0, 1.0):
                a = (7.0 + sign * s) / 34.0
                orbits.append(((1.0 - 3.0 * a, a, a, a), (2665.0 - sign * 14.0 * s) / 37800.0))
            a = (10.0 - 2.0 * s) / 40.0
            orbits.append(((a, a, 0.5 - a, 0.5 - a), 10.0 / 189.0))
        x = [_symmetric_points(dim, point) for point, _ in orbits]
        w = [np.full(p.shape[0], weight) for p, (_, weight) in zip(x, orbits)]
        return(np.concatenate(x), np.concatenate(w))
    # any higher degree: Gauss-Jacobi points collapsed from the square or the cube
    n    = degree // 2 + 1
    axes = []
    for k in range(dim):
        x, w = roots_jacobi(n, dim - 1 - k, 0)
        axes.append((0.5 * (x + 1.0), w / np.sum(w)))
    points  = []
    weights = []
    for index in itertools.product(range(n), repeat=dim):
        left, weight, point = 1.0, 1.0, []
        for k, i in enumerate(index):
            point.append(left * axes[k][0][i])
            left   *= 1.0 - axes[k][0][i]
            weight *= axes[k][1][i]
        points.append(point)
        weights.append(weight)
    return(np.array(points), np.array(weights))


def nodes_per_element(elemtype: str, order: int) -> int:
    """ nodes_per_element(elemtype,order) returns the number of shape functions """
    dim = ELEMENT_DIM[elemtype]
    if order not in (1, 2):
        raise ValueError('shape functions of order {} are not available (1 or 2)'.format(order))
    return(dim + 1 if order == 1 else dim + 1 + LOCAL_EDGES[elemtype].shape[0])


def shape_functions(elemtype: str, order: int, points: np.ndarray) -> tuple:
    """ shape_functions(elemtype,order,points) returns the values, shape
        (nq,nnodes), and the derivatives with respect to the reference
        coordinates, shape (nq,nnodes,dim), of the shape functions at points """
    dim  = ELEMENT_DIM[elemtype]
    nn   = nodes_per_element(elemtype, order)
    nq   = points.shape[0]
    L    = np.hstack([1.0 - np.sum(points, axis=1, keepdims=True), points])
    dL   = np.vstack([-np.ones((1, dim)), np.eye(dim)])
    if order == 1:
        return(L, np.tile(dL, (nq, 1, 1)))
    N    = np.zeros((nq, nn))
    dN   = np.zeros((nq, nn, dim))
    N[:, :dim + 1]  = L * (2.0 * L - 1.0)
    dN[:, :dim + 1] = (4.0 * L - 1.0)[:, :, np.newaxis] * dL
    for k, (a, b) in enumerate(LOCAL_EDGES[elemtype]):
        N[:, dim + 1 + k]  = 4.0 * L[:, a] * L[:, b]
        dN[:, dim + 1 + k] = 4.0 * (L[:, a:a + 1] * dL[b] + L[:, b:b + 1] * dL[a])
    return(N, dN)
