#!/usr/bin/env python
"""
    box_mesh: structured simplicial mesh of a segment, a rectangle or a box.

    Copyright 2022-2023 Cesare Corrado (c.corrado@imperial.ac.uk)
"""
import itertools
import numpy as np
from gpuSolve.entities.triangulation import Triangulation


def box_mesh(cells: tuple, lengths: tuple = None, transform=None) -> Triangulation:
    """ box_mesh(cells,lengths,transform) returns a Triangulation of the box
        [0,lengths[0]] x [0,lengths[1]] x ..., with cells[i] cells along axis i.
        One, two or three entries in cells give edges, triangles (2 per cell) or
        tetrahedra (6 per cell). transform(x) maps the points, shape (npt,dim).
        All the elements have region 1 and a fibre along the first axis.
    """
    dim     = len(cells)
    lengths = (1.0,) * dim if lengths is None else lengths
    grid    = np.arange(np.prod([n + 1 for n in cells])).reshape([n + 1 for n in cells])
    axes    = [np.linspace(0.0, length, n + 1) for n, length in zip(cells, lengths)]
    x       = np.stack(np.meshgrid(*axes, indexing='ij'), axis=-1).reshape(-1, dim)
    origin  = np.stack(np.meshgrid(*[np.arange(n) for n in cells], indexing='ij'), axis=-1).reshape(-1, dim)
    elems   = []
    # Kuhn subdivision: one simplex per order in which the axes are walked; the
    # faces of neighbouring cells match
    for path in itertools.permutations(range(dim)):
        corners = np.vstack([np.zeros((1, dim), dtype=int), np.cumsum(np.eye(dim, dtype=int)[list(path)], axis=0)])
        nodes   = np.stack([grid[tuple((origin + c).T)] for c in corners], axis=1)
        if np.linalg.det(np.eye(dim)[list(path)]) < 0.0:
            # positive orientation for every element
            nodes[:, [-2, -1]] = nodes[:, [-1, -2]]
        elems.append(nodes)
    elems = np.concatenate(elems)
    if transform is not None:
        x = np.asarray(transform(x), dtype=np.float64)
    mesh         = Triangulation()
    mesh._Pts    = np.hstack([x, np.zeros((x.shape[0], 3 - dim))])
    mesh._Elems  = {{1: 'Edges', 2: 'Trias', 3: 'Tetras'}[dim]:
                    np.hstack([elems, np.ones((elems.shape[0], 1), dtype=elems.dtype)])}
    mesh._Fibres = np.tile(np.array([[1.0, 0.0, 0.0]]), (elems.shape[0], 1))
    return(mesh)
