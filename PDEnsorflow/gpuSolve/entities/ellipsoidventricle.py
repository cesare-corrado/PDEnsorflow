#!/usr/bin/env python
"""
    EllipsoidVentricle: a left ventricle between two truncated ellipsoids, with its fibres.

    S. Land et al., "Verification of cardiac mechanics software", Proc. R. Soc. A
    471:20150641 (2015), equations 2.6 to 2.12.

    Copyright 2022-2023 Cesare Corrado (c.corrado@imperial.ac.uk)
"""
import numpy as np
from gpuSolve.entities.triangulation import Triangulation


class EllipsoidVentricle:
    """
    Class EllipsoidVentricle
    The long axis is z, with the apex at the lowest point. With t the depth in the
    wall, 0 at the endocardium and 1 at the epicardium, the wall is
        x = rs(t) sin(a) cos(v),  y = rs(t) sin(a) sin(v),  z = -rl(t) cos(a)
    where a goes from 0 at the apex to its value at the base. The radii, the height of
    the base and the angle of the fibres are linear in t.

    The angle is measured from the direction around the axis towards the one that goes
    from the apex to the base. At the apex the fibres have no limit; no element
    has its centre there.

    endo, epi: (short radius, long radius); base: z of the base at the two surfaces;
    angles: of the fibres, in degrees, at the two surfaces. The default values are those of
    problems 2 and 3 of the paper, in mm.
    """

    def __init__(self, config: dict = None):
        self._endo : tuple   = (7.0, 17.0)
        self._epi : tuple    = (10.0, 20.0)
        self._base : tuple   = (5.0, 5.0)
        self._angles : tuple = (90.0, -90.0)
        if config is not None:
            for attribute in self.__dict__.keys():
                if attribute[1:] in config.keys():
                    setattr(self, attribute, config[attribute[1:]])

    def _radii(self, t: np.ndarray) -> tuple:
        return(self._endo[0] + (self._epi[0] - self._endo[0]) * t, self._endo[1] + (self._epi[1] - self._endo[1]) * t)

    def _base_angle(self, t: np.ndarray) -> np.ndarray:
        """ the value of a at the base """
        return(np.arccos(-(self._base[0] + (self._base[1] - self._base[0]) * t) / self._radii(t)[1]))

    def points(self, t: np.ndarray, height: np.ndarray, v: np.ndarray) -> np.ndarray:
        """ points(t,height,v) returns the points (n,3); height goes from 0 at the apex
            to 1 at the base, in proportion to the angle a """
        rs, rl = self._radii(t)
        a      = height * self._base_angle(t)
        return(np.stack([rs * np.sin(a) * np.cos(v), rs * np.sin(a) * np.sin(v), -rl * np.cos(a)], axis=-1))

    def coordinates(self, x: np.ndarray) -> tuple:
        """ coordinates(x) returns t, height and v of the points (n,3) """
        x = np.asarray(x, dtype=np.float64)
        r = np.hypot(x[:, 0], x[:, 1])
        z = x[:, 2]
        t = np.full(x.shape[0], 0.5)
        # (r/rs)^2 + (z/rl)^2 = 1, a function of t that decreases and is convex
        for _ in range(50):
            rs, rl = self._radii(t)
            value  = (r / rs)**2 + (z / rl)**2 - 1.0
            slope  = -2.0 * (r**2 / rs**3 * (self._epi[0] - self._endo[0]) + z**2 / rl**3 * (self._epi[1] - self._endo[1]))
            step   = value / slope
            t      = t - step
            if np.max(np.abs(step)) < 1.0e-13:
                break
        rs, rl = self._radii(t)
        return(t, np.arctan2(r / rs, -z / rl) / self._base_angle(t), np.arctan2(x[:, 1], x[:, 0]))

    def directions(self, x: np.ndarray, depth: np.ndarray = None) -> tuple:
        """ directions(x,depth) returns the unit vectors at the points (...,3): the fibre,
            the normal to the plane of the two tangents of the wall, and the third one, in
            that plane and at a right angle to the fibre. depth, shape (...), replaces the
            depth in the wall of coordinates, e.g. with the solution of a Laplace problem """
        shape   = np.shape(x)
        x       = np.reshape(np.asarray(x, dtype=np.float64), (-1, 3))
        if depth is None:
            t, height, v = self.coordinates(x)
            rs, rl  = self._radii(t)
            a       = height * self._base_angle(t)
        else:
            t       = np.ravel(depth)
            rs, rl  = self._radii(t)
            a, v    = np.arctan2(np.hypot(x[:, 0], x[:, 1]) / rs, -x[:, 2] / rl), np.arctan2(x[:, 1], x[:, 0])
        long    = np.stack([rs * np.cos(a) * np.cos(v), rs * np.cos(a) * np.sin(v), rl * np.sin(a)], axis=-1)
        long   /= np.linalg.norm(long, axis=1, keepdims=True)
        around  = np.stack([-np.sin(v), np.cos(v), np.zeros_like(v)], axis=-1)
        angle   = np.radians(self._angles[0] + (self._angles[1] - self._angles[0]) * t)[:, None]
        fibre   = np.sin(angle) * long + np.cos(angle) * around
        normal  = np.cross(long, around)
        return(tuple(axis.reshape(shape) for axis in (fibre, normal, np.cross(fibre, normal))))

    # ---- parts of the boundary, from the centres of the facets ----------------
    def _nearest(self, x: np.ndarray) -> np.ndarray:
        """ 0 endocardium, 1 epicardium, 2 base. The centre of a flat facet is out of its
            curved surface, but much closer to it than to the other two """
        t, height, _ = self.coordinates(x)
        # all of them in units of the thickness of the wall
        length       = self._epi[1] * self._base_angle(t) / (self._epi[1] - self._endo[1])
        return(np.argmin(np.abs(np.stack([t, 1.0 - t, length * (1.0 - height)])), axis=0))

    def endocardium(self, x: np.ndarray) -> np.ndarray:
        """ endocardium(x) is True for the facets of the inner surface """
        return(self._nearest(x) == 0)

    def epicardium(self, x: np.ndarray) -> np.ndarray:
        """ epicardium(x) is True for the facets of the outer surface """
        return(self._nearest(x) == 1)

    def base(self, x: np.ndarray) -> np.ndarray:
        """ base(x) is True for the facets of the base """
        return(self._nearest(x) == 2)

    # ---- mesh -----------------------------------------------------------------
    def mesh(self, cells: tuple) -> Triangulation:
        """ mesh(cells) returns a mesh of tetrahedra, with the fibres at their centres.
            cells holds the number of cells
              * on a side of the square that covers the apex (4 times as many around);
              * from that square to the base;
              * across the wall.
        """
        n, rings, layers = cells
        disc, trias      = self._disc(n, rings)
        size   = disc.shape[0]
        t      = np.repeat(np.linspace(0.0, 1.0, layers + 1), size)
        x      = self.points(t, np.tile(np.hypot(*disc.T), layers + 1), np.tile(np.arctan2(disc[:, 1], disc[:, 0]), layers + 1))
        # every prism gives 3 tetrahedra; with its corners in increasing order the
        # diagonals of a face are the same on both sides
        trias  = np.sort(trias, axis=1)
        a, b, c = [(trias[:, i] + size * np.arange(layers)[:, None]).ravel() for i in range(3)]
        elems  = np.concatenate([np.stack(tetra, axis=1) for tetra in
                                 ((a, b, c, c + size), (a, b, b + size, c + size), (a, a + size, b + size, c + size))])
        edges  = x[elems[:, 1:]] - x[elems[:, :1]]
        turned = np.linalg.det(edges) < 0.0
        elems[turned, 2:] = elems[turned, :1:-1]
        mesh         = Triangulation()
        mesh._Pts    = x
        mesh._Elems  = {'Tetras': np.hstack([elems, np.ones((elems.shape[0], 1), dtype=elems.dtype)])}
        mesh._Fibres = self.directions(np.mean(x[elems], axis=1))[0]
        return(mesh)

    @staticmethod
    def _disc(n: int, rings: int) -> tuple:
        """ points and triangles of the unit disc: a square in the middle, whose sides
            open to the circle. No point is shared by many thin triangles. """
        half   = 0.5 * n / (0.5 * n + rings)
        s      = np.linspace(-1.0, 1.0, n + 1)
        grid   = np.stack(np.meshgrid(s, s, indexing='ij'), axis=-1)
        points = [half * 0.85 * grid.reshape(-1, 2)]
        square = np.arange((n + 1)**2).reshape(n + 1, n + 1)
        quads  = [np.stack([square[:-1, :-1], square[1:, :-1], square[1:, 1:], square[:-1, 1:]], axis=-1).reshape(-1, 4)]
        # the points of the square counterclockwise, from the corner (1,-1)
        inner  = np.concatenate([square[-1, :-1], square[:0:-1, -1], square[0, :0:-1], square[:-1, 0]])
        angle  = -0.25 * np.pi + 0.5 * np.pi * np.arange(4 * n) / n
        circle = np.stack([np.cos(angle), np.sin(angle)], axis=1)
        ring   = inner
        for i in range(1, rings + 1):
            points.append((1.0 - i / rings) * points[0][inner] + i / rings * circle)
            new   = (n + 1)**2 + 4 * n * (i - 1) + np.arange(4 * n)
            quads.append(np.stack([ring, new, np.roll(new, -1), np.roll(ring, -1)], axis=-1))
            ring  = new
        quads  = np.concatenate(quads)
        return(np.concatenate(points), np.concatenate([quads[:, [0, 1, 2]], quads[:, [0, 2, 3]]]))
