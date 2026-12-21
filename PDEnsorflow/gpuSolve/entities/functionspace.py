#!/usr/bin/env python
"""
    FunctionSpace: continuous finite elements of order 1 or 2 on a Triangulation,
    for a scalar or a vector field.

    Copyright 2022-2023 Cesare Corrado (c.corrado@imperial.ac.uk)
"""
import numpy as np
from gpuSolve.entities.triangulation import Triangulation
from gpuSolve.matrices.referenceElement import ELEMENT_DIM, LOCAL_EDGES, quadrature, shape_functions


class FunctionSpace:
    """
    Class FunctionSpace
    This class numbers the nodes of a finite element space. The first nodes are
    the mesh points, in the mesh order; the space of order 2 adds one node in
    the middle of every edge. The sides of the elements are straight.
    The unknowns of a vector field are stored node by node: component i of node
    a is the unknown a*ncomp + i.
    """

    def __init__(self, domain: Triangulation, config: dict = None):
        self._order : int             = 1
        self._ncomp : int             = 1
        # element type that carries the space; None takes the one of highest
        # dimension, so that the surface triangles of a tetrahedral mesh are
        # not taken for elements
        self._elemtype : str          = None
        if config is not None:
            for attribute in self.__dict__.keys():
                if attribute[1:] in config.keys():
                    setattr(self, attribute, config[attribute[1:]])

        self._Domain : Triangulation  = domain
        self._vertices : np.ndarray   = None
        self._elem_nodes : np.ndarray = None
        self._coords : np.ndarray     = None
        self._edges : np.ndarray      = None
        self._facets : np.ndarray     = None
        self._facet_owner : np.ndarray = None
        self.__number_nodes()

    def __number_nodes(self):
        elems = self._Domain.Elems()
        if self._elemtype is None:
            known = [name for name in elems.keys() if name in ELEMENT_DIM and elems[name].shape[0] > 0]
            if len(known) == 0:
                raise ValueError('FunctionSpace: the mesh has no edge, triangle or tetrahedron')
            self._elemtype = max(known, key=lambda name: ELEMENT_DIM[name])
        if self._order not in (1, 2):
            raise ValueError('FunctionSpace: order {} is not available (1 or 2)'.format(self._order))
        pts              = np.asarray(self._Domain.Pts(), dtype=np.float64)
        self._vertices   = np.asarray(elems[self._elemtype])[:, :-1].astype(np.int64)
        self._elem_nodes = self._vertices
        self._coords     = pts
        if self._order == 2:
            npt              = pts.shape[0]
            ends             = np.sort(self._vertices[:, LOCAL_EDGES[self._elemtype]], axis=2)
            keys, inverse    = np.unique(ends[:, :, 0] * npt + ends[:, :, 1], return_inverse=True)
            self._edges      = np.stack([keys // npt, keys % npt], axis=1)
            self._elem_nodes = np.hstack([self._vertices, npt + inverse.reshape(ends.shape[:2])])
            self._coords     = np.vstack([pts, 0.5 * (pts[self._edges[:, 0]] + pts[self._edges[:, 1]])])

    # ---- accessors ----------------------------------------------------------
    def Domain(self) -> Triangulation:
        """ Domain() returns the mesh """
        return(self._Domain)

    def order(self) -> int:
        """ order() returns the polynomial order """
        return(self._order)

    def ncomp(self) -> int:
        """ ncomp() returns the number of components of the field """
        return(self._ncomp)

    def elemtype(self) -> str:
        """ elemtype() returns the element type that carries the space """
        return(self._elemtype)

    def vertices(self) -> np.ndarray:
        """ vertices() returns the mesh points of every element """
        return(self._vertices)

    def element_nodes(self) -> np.ndarray:
        """ element_nodes() returns the nodes of every element, in the local order
            of gpuSolve.matrices.referenceElement """
        return(self._elem_nodes)

    def quadrature_points(self, degree: int = None) -> np.ndarray:
        """ quadrature_points(degree) returns the points where NonlinearAssembler evaluates
            the forms, shape (nelements,npoints,3). The degree must be its quad_degree, by
            default twice the highest order of the fields. """
        points, _ = quadrature(self._elemtype, 2 * self._order if degree is None else degree)
        x         = np.asarray(self._Domain.Pts(), dtype=np.float64)[self._vertices]
        return(np.einsum('qa,eaJ->eqJ', shape_functions(self._elemtype, 1, points)[0], x))

    def coordinates(self) -> np.ndarray:
        """ coordinates() returns the position of the nodes, shape (nnodes,3) """
        return(self._coords)

    def nnodes(self) -> int:
        """ nnodes() returns the number of nodes """
        return(self._coords.shape[0])

    def size(self) -> int:
        """ size() returns the number of unknowns """
        return(self._coords.shape[0] * self._ncomp)

    def space_dim(self) -> int:
        """ space_dim() returns the number of coordinates that the gradients need:
            the dimension of the element when the mesh lies on the first axes (a
            plane mesh in x,y), 3 otherwise (a surface in space) """
        dim = ELEMENT_DIM[self._elemtype]
        pts = self._coords[:, dim:]
        return(dim if pts.size == 0 or np.all(np.ptp(pts, axis=0) == 0.0) else 3)

    # ---- boundary -----------------------------------------------------------
    def __find_facets(self):
        dim   = ELEMENT_DIM[self._elemtype]
        local = np.array([[j for j in range(dim + 1) if j != i] for i in range(dim + 1)])
        allf  = self._vertices[:, local].reshape(-1, dim)
        _, first, count = np.unique(np.sort(allf, axis=1), axis=0, return_index=True, return_counts=True)
        first             = np.sort(first[count == 1])
        self._facets      = allf[first]
        self._facet_owner = np.stack([first // (dim + 1), first % (dim + 1)], axis=1)

    def boundary_facets(self) -> np.ndarray:
        """ boundary_facets() returns the mesh points of every facet that belongs
            to one element only """
        if self._facets is None:
            self.__find_facets()
        return(self._facets)

    def facet_owner(self) -> np.ndarray:
        """ facet_owner() returns, for every boundary facet, its element and the
            local number of the vertex opposite to it """
        if self._facets is None:
            self.__find_facets()
        return(self._facet_owner)

    def facet_nodes(self, select=None) -> np.ndarray:
        """ facet_nodes(select) returns the nodes of the boundary facets, vertices
            first. select(x) receives the position of the facet centres, shape
            (nfacets,3), and returns the facets to keep (all of them by default) """
        facets = self.boundary_facets()
        if select is not None:
            facets = facets[np.asarray(select(np.mean(self._coords[facets], axis=1)), dtype=bool)]
        if self._order == 1 or facets.shape[1] == 1:
            return(facets)
        npt   = self._Domain.Pts().shape[0]
        local = LOCAL_EDGES[{2: 'Edges', 3: 'Trias'}[facets.shape[1]]]
        ends  = np.sort(facets[:, local], axis=2)
        keys  = self._edges[:, 0] * npt + self._edges[:, 1]
        return(np.hstack([facets, npt + np.searchsorted(keys, ends[:, :, 0] * npt + ends[:, :, 1])]))

    def boundary_nodes(self, select=None) -> np.ndarray:
        """ boundary_nodes(select) returns the nodes of the boundary facets chosen
            by select, see facet_nodes """
        return(np.unique(self.facet_nodes(select)))

    def dofs(self, nodes: np.ndarray, components=None) -> np.ndarray:
        """ dofs(nodes,components) returns the unknowns of the given nodes, for
            all the components by default """
        components = np.arange(self._ncomp) if components is None else np.atleast_1d(components)
        return((np.asarray(nodes)[:, np.newaxis] * self._ncomp + components).ravel())
