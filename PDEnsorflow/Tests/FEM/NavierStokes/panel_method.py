#!/usr/bin/env python
"""
    Panel method of Hess and Smith: potential flow around a profile in an unbounded
    fluid, the reference for naca.py without viscosity.

    Every side of the polygon carries a source of its own strength and a vortex, the
    same on all of them. The strengths follow from zero normal velocity at the middle
    of every side, and from the Kutta condition: the same speed on the two sides that
    meet at the trailing edge. There is no mesh and no outer boundary.

    J.L. Hess, A.M.O. Smith, "Calculation of potential flow about arbitrary bodies",
    Progress in Aerospace Sciences 8 (1967).

    Copyright 2022-2023 Cesare Corrado (c.corrado@imperial.ac.uk)
"""
import numpy as np


def panel_method(points: np.ndarray, alpha: float) -> dict:
    """ panel_method(points,alpha): points (n,2) go round the profile anticlockwise,
        from the trailing edge; alpha in degrees. Returns the coefficients of lift and
        drag (chord 1) and that of the pressure at the middle of the sides """
    stream  = np.array([np.cos(np.radians(alpha)), np.sin(np.radians(alpha))])
    sides   = np.roll(points, -1, axis=0) - points
    length  = np.linalg.norm(sides, axis=1)
    tangent = sides / length[:, None]
    inward  = np.stack([-tangent[:, 1], tangent[:, 0]], axis=1)
    middle  = points + 0.5 * sides
    n       = points.shape[0]
    # position of every middle in the axes of every side
    ray     = middle[:, None, :] - points[None, :, :]
    along   = np.einsum('ijk,jk->ij', ray, tangent)
    across  = np.einsum('ijk,jk->ij', ray, inward)
    radial  = 0.5 * np.log((along**2 + across**2) / ((along - length)**2 + across**2))
    swept   = np.arctan2(across * length, along**2 + across**2 - along * length)
    # a side on itself, seen from the fluid
    np.fill_diagonal(radial, 0.0)
    np.fill_diagonal(swept, -np.pi)
    source  = (radial[..., None] * tangent + swept[..., None] * inward) / (2.0 * np.pi)
    vortex  = np.stack([source[..., 1], -source[..., 0]], axis=-1).sum(axis=1)
    matrix  = np.zeros((n + 1, n + 1))
    rhs     = np.zeros(n + 1)
    matrix[:n, :n] = np.einsum('ijk,ik->ij', source, inward)
    matrix[:n, n]  = np.einsum('ik,ik->i', vortex, inward)
    rhs[:n]        = -inward @ stream
    # the two tangents at the trailing edge point in opposite directions
    for k in (0, n - 1):
        matrix[n, :n] += source[k] @ tangent[k]
        matrix[n, n]  += vortex[k] @ tangent[k]
        rhs[n]        -= tangent[k] @ stream
    strength = np.linalg.solve(matrix, rhs)
    velocity = stream + np.einsum('ijk,j->ik', source, strength[:n]) + strength[n] * vortex
    pressure = 1.0 - np.sum(velocity**2, axis=1)
    force    = (pressure * length) @ inward
    return({'lift': force[1] * stream[0] - force[0] * stream[1], 'drag': force @ stream, 'pressure': pressure})
