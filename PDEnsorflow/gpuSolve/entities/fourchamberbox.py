#!/usr/bin/env python
"""
    FourChamberBox: a block of tissue with four closed cavities, two ventricles below and
    two atria above, for tests of solids with several cavities.

    Copyright 2022-2023 Cesare Corrado (c.corrado@imperial.ac.uk)
"""
import numpy as np
from gpuSolve.entities.boxmesh import box_mesh
from gpuSolve.entities.triangulation import Triangulation


class FourChamberBox:
    """
    Class FourChamberBox
    A box of tissue with four cavities that are boxes too, as the cavities of a heart:
        z  top wall
           LA | RA          the atria
           valve plates     between each atrium and the ventricle below it
           LV | RV          the ventricles
           bottom wall
    The septum separates LV from RV and LA from RA. The valves are not open holes but a
    wall of tissue, as in meshes of four chambers where the planes of the valves are
    tissue: every cavity is closed, and the pressures of the two cavities act on the two
    sides of the wall between them. The left chambers have x below the septum.

    All the sizes are numbers of cells of side cell (mm): wall for the walls, the septum
    and the plates; ventricle and atrium the cavities along x, y and z. The default values
    give a ventricle of 96 mL and an atrium of 48 mL.

    Regions: 1 LV, 2 RV, 3 LA, 4 RA (the septum belongs to the left chambers), 5 the
    valve plates. The fibres go around the vertical axis of the chamber of their region;
    the sheets point away from it.
    """

    CHAMBERS = ('LV', 'RV', 'LA', 'RA')

    def __init__(self, config: dict = None):
        self._cell : float      = 10.0
        self._wall : int        = 1
        self._ventricle : tuple = (4, 4, 6)
        self._atrium : tuple    = (4, 4, 3)
        if config is not None:
            for attribute in self.__dict__.keys():
                if attribute[1:] in config.keys():
                    setattr(self, attribute, config[attribute[1:]])
        if self._ventricle[:2] != self._atrium[:2]:
            raise ValueError('FourChamberBox: an atrium and its ventricle must have the same section')
        w, (nx, ny, nz), na = self._wall, self._ventricle, self._atrium[2]
        # number of cells of the block
        self._cells : tuple = (3 * w + 2 * nx, 2 * w + ny, 3 * w + nz + na)
        # the cavities, as boxes of cell indices [low, high) along x, y, z
        ventricles  = (w, w + nz)
        atria       = (2 * w + nz, 2 * w + nz + na)
        left, right = (w, w + nx), (2 * w + nx, 2 * w + 2 * nx)
        self._boxes : dict = {'LV': (left, (w, w + ny), ventricles), 'RV': (right, (w, w + ny), ventricles),
                              'LA': (left, (w, w + ny), atria), 'RA': (right, (w, w + ny), atria)}

    def cells(self) -> tuple:
        """ cells() returns the number of cells of the block along x, y and z """
        return(self._cells)

    def lengths(self) -> tuple:
        """ lengths() returns the sides of the block, in mm """
        return(tuple(self._cell * n for n in self._cells))

    def cavity_volume(self, chamber: str) -> float:
        """ cavity_volume(chamber) returns the volume of the cavity of chamber at rest """
        return(float(np.prod([(high - low) * self._cell for low, high in self._boxes[chamber]])))

    def _inside(self, x: np.ndarray, chamber: str, margin: float) -> np.ndarray:
        """ True where the points are in the box of the cavity, made larger by margin """
        inside = np.ones(x.shape[0], dtype=bool)
        for axis, (low, high) in enumerate(self._boxes[chamber]):
            inside &= (x[:, axis] > low * self._cell - margin) & (x[:, axis] < high * self._cell + margin)
        return(inside)

    def regions(self, x: np.ndarray) -> np.ndarray:
        """ regions(x) returns the region of the tissue at the points x (n,3) """
        x      = np.asarray(x, dtype=np.float64)
        w, nz  = self._wall, self._ventricle[2]
        left   = x[:, 0] < (2 * w + self._ventricle[0]) * self._cell
        level  = x[:, 2] / self._cell
        region = np.where(left, 1, 2)
        region = np.where(level >= w + nz, np.where(left, 3, 4), region)
        region = np.where((level >= w + nz) & (level < 2 * w + nz), 5, region)
        return(region)

    def directions(self, x: np.ndarray) -> tuple:
        """ directions(x) returns the fibres and the sheets at the points x (...,3) """
        shape  = np.shape(x)
        x      = np.reshape(np.asarray(x, dtype=np.float64), (-1, 3))
        left   = x[:, 0] < (2 * self._wall + self._ventricle[0]) * self._cell
        axis   = np.zeros((x.shape[0], 2))
        for side, chamber in ((left, 'LV'), (~left, 'RV')):
            (xl, xh), (yl, yh), _ = self._boxes[chamber]
            axis[side] = 0.5 * self._cell * np.array([xl + xh, yl + yh])
        radial = np.hstack([x[:, :2] - axis, np.zeros((x.shape[0], 1))])
        size   = np.linalg.norm(radial, axis=1, keepdims=True)
        # on the vertical axis itself any direction across it will do
        radial = np.where(size > 1.0e-9 * self._cell, radial / np.maximum(size, 1.0e-300), np.array([[1.0, 0.0, 0.0]]))
        fibre  = np.cross(np.array([0.0, 0.0, 1.0]), radial)
        return(fibre.reshape(shape), radial.reshape(shape))

    # ---- parts of the boundary, from the centres of the facets ----------------
    def lining(self, chamber: str):
        """ lining(chamber) returns the function that chooses the facets of the inner
            surface of the cavity of chamber """
        return(lambda x: self._inside(np.asarray(x), chamber, 1.0e-6 * self._cell))

    def epicardium(self, x: np.ndarray) -> np.ndarray:
        """ epicardium(x) is True for the facets of the outer surface """
        x     = np.asarray(x)
        tol   = 1.0e-6 * self._cell
        outer = np.zeros(x.shape[0], dtype=bool)
        for axis, length in enumerate(self.lengths()):
            outer |= (np.abs(x[:, axis]) < tol) | (np.abs(x[:, axis] - length) < tol)
        return(outer)

    def top(self, x: np.ndarray) -> np.ndarray:
        """ top(x) is True for the facets of the top of the block, where the veins come in """
        return(np.abs(np.asarray(x)[:, 2] - self.lengths()[2]) < 1.0e-6 * self._cell)

    # ---- mesh -----------------------------------------------------------------
    def mesh(self) -> Triangulation:
        """ mesh() returns a mesh of tetrahedra, 6 per cell, with the regions and the fibres """
        block   = box_mesh(self._cells, self.lengths())
        x       = block.Pts()
        elems   = block.Elems()['Tetras'][:, :4]
        centres = np.mean(x[elems], axis=1)
        keep    = np.ones(elems.shape[0], dtype=bool)
        for chamber in self.CHAMBERS:
            keep &= ~self._inside(centres, chamber, 0.0)
        elems, centres = elems[keep], centres[keep]
        used    = np.unique(elems)
        number  = np.full(x.shape[0], -1, dtype=elems.dtype)
        number[used] = np.arange(used.shape[0], dtype=elems.dtype)
        mesh         = Triangulation()
        mesh._Pts    = x[used]
        mesh._Elems  = {'Tetras': np.hstack([number[elems], self.regions(centres)[:, None].astype(elems.dtype)])}
        mesh._Fibres = self.directions(centres)[0]
        return(mesh)
