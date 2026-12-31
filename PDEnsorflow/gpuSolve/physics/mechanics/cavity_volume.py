#!/usr/bin/env python
"""
    CavityVolume: the volume enclosed by a surface of a solid, and its derivative.

    J.C. Simo, R.L. Taylor, "Quasi-incompressible finite elasticity in principal stretches.
    Continuum basis and numerical algorithms", CMAME 85 (1991), for V = 1/3 int x.n da.
    C.M. Augustin et al., "A computationally efficient physiologically comprehensive 3D-0D
    closed-loop model of the heart and circulation", CMAME 386 (2021), for the volume of a
    cavity open at its valves.

    Copyright 2022-2023 Cesare Corrado (c.corrado@imperial.ac.uk)
"""
import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components
from gpuSolve.entities.functionspace import FunctionSpace
from gpuSolve.matrices.referenceElement import quadrature, shape_functions
from gpuSolve.physics.mechanics.pressure_load import PressureLoad


class CavityVolume:
    """
    Class CavityVolume
    The volume of the region that a lining, a part of the boundary of the solid such as an
    endocardium, encloses: in 3D V = 1/3 int x.n da, in 2D the area 1/2 int x.n ds, on
    the deformed lining, with its curved facets of order 2. The facets take the normal
    that points out of the solid, and the volume the sign that makes it positive at rest.

    A lining with openings (the valves of a ventricle, the veins of an atrium) is closed by
    one cap for each opening: in 3D the cone from the edges of the opening to the mean of
    its vertices, in 2D the segment between the two ends of the curve. The cap moves with
    the opening. Since the closed surface is made of facets whose nodes are those of the
    mesh or means of them, the derivative of the volume is exact:
        dV/dx_a = int N_a n da
    on the closed surface, with the share of the mean nodes given to the nodes they come
    from. One cap for all the openings, as with one apex for all of them, would add the
    volume of cones that cross the cavity.

    A cavity pressure p does the work p dV: its force on the solid is p dV/du, on the
    lining (the PressureLoad of lining_load) and on the nodes of the openings
    (cap_residual, with its derivative cap_jacobian: it joins all the nodes of an opening,
    since its apex is their mean, and is not in the pattern of the Jacobian).

    The openings are found from the border of the lining. config 'lids' (opt-in, default
    None) gives them instead, as the reference simulator does (surfVols[].lid_vtx_file):
    a list with, for each opening, its rim vertices in order around it (mesh node ids).
    Each lid is the cone from its rim to the mean of the rim vertices. Use it when two
    openings share an edge (two valves in one hole, with no tissue between them): each
    rim then has a chord across the hole, which the two lids run in opposite directions,
    and the search would find one ring. The lids must close the lining: every edge of
    the closed surface is run as often one way as the other.

    Example: the volume of the left ventricle of EllipsoidVentricle
        cavity = solver.add_cavity(shape.endocardium, 1.0)
        solver.solve()
        volume = cavity.volume(solver.displacement())
    """

    def __init__(self, select, config: dict = None):
        # close the openings with caps; False requires a closed lining
        self._caps : bool             = True
        # the cavity pressure, which the load factor multiplies
        self._pressure : float        = 0.0
        # the rim vertices of each opening, in order (opt-in): None finds the openings
        # from the border of the lining
        self._lids : list             = None
        if config is not None:
            for attribute in self.__dict__.keys():
                if attribute[1:] in config.keys():
                    setattr(self, attribute, config[attribute[1:]])
        self._select                  = select
        self._dim : int               = None
        self._nreal : int             = None
        # nodes of the lining facets, then of the cap facets, in the numbering of the
        # space followed by the mean nodes; normals out of the solid
        self._lining : np.ndarray     = None
        self._cap : np.ndarray        = None
        # the mean nodes as combinations of the nodes of the space
        self._means : sp.csr_matrix   = None
        self._openings : int          = 0
        # values and derivatives of the shape functions, weights at the facet points
        self._N : np.ndarray          = None
        self._dN : np.ndarray         = None
        self._w : np.ndarray          = None
        self._orientation : float     = 1.0
        self._coords : np.ndarray     = None
        self._load : float            = 1.0
        self._Lining : PressureLoad   = PressureLoad(0.0)
        # (displacement, positions, loads of the lining, loads of the caps) of the last
        # displacement: an iteration of the Newton method asks for the volume and twice
        # for its gradient at the same one (a third of the time of a heart step)
        self._last : tuple            = None

    def setup(self, space: FunctionSpace):
        """ setup(space) finds the facets, their orientation and the openings in the space
            of the displacement """
        try:
            self._last   = None
            self._dim    = space.ncomp()
            self._coords = space.coordinates()[:, :self._dim]
            self._nreal  = self._coords.shape[0]
            dim, order   = self._dim, space.order()
            if dim not in (2, 3):
                raise ValueError('CavityVolume: the solid must be in 2D or 3D')
            chosen       = np.asarray(self._select(np.mean(space.coordinates()[space.boundary_facets()], axis=1)), dtype=bool)
            facets       = space.facet_nodes(self._select)
            if facets.shape[0] == 0:
                raise ValueError('CavityVolume: the lining has no facet')
            owner        = space.facet_owner()[chosen]
            far          = self._coords[space.vertices()[owner[:, 0], owner[:, 1]]]
            nv           = dim
            out          = self._normal(self._coords[facets[:, :nv]])
            flip         = np.sum(out * (np.mean(self._coords[facets[:, :nv]], axis=1) - far), axis=1) < 0.0
            facets[flip] = facets[flip][:, self._FLIP[(dim, order)]]
            self._lining = facets
            if self._lids is None:
                self._cap, self._means, self._openings = self._close(facets, dim, order)
            else:
                self._cap, self._means, self._openings = self._close_lids(facets, order, space.coordinates().shape[0] if order == 1 else int(space.vertices().max()) + 1)
            if self._openings > 0 and not self._caps:
                raise ValueError('CavityVolume: the lining has {} openings and caps is False'.format(self._openings))
            etype        = {2: 'Edges', 3: 'Trias'}[dim]
            points, w    = quadrature(etype, 2 * order if dim == 3 else 2 * order - 1)
            self._N, self._dN = shape_functions(etype, order, points)
            # the weights sum to 1: the measure of the reference facet
            self._w      = w * (0.5 if dim == 3 else 1.0)
            signed       = self._signed_volume(np.zeros_like(self._coords))
            if not signed != 0.0:
                raise ValueError('CavityVolume: the lining encloses no volume at rest')
            self._orientation = float(np.sign(signed))
            self.set_pressure(self._pressure)
        except Exception as err:
            # half set up (the lining of the new mesh, the caps of the old one) it gave a
            # volume of a surface that the caps do not close: none now, until a set-up
            self._lining, self._cap, self._means, self._openings = None, None, None, 0
            print(f"Unexpected {err=}, {type(err)=}")
            raise

    # nodes in the reverse order: vertices, then the midpoints of 01, 12, 02
    _FLIP = {(2, 1): [1, 0], (2, 2): [1, 0, 2], (3, 1): [0, 2, 1], (3, 2): [0, 2, 1, 5, 4, 3]}

    def _normal(self, vertices: np.ndarray) -> np.ndarray:
        """ the normal of straight facets, of length their measure times 2 in 3D """
        if self._dim == 3:
            return(np.cross(vertices[:, 1] - vertices[:, 0], vertices[:, 2] - vertices[:, 0]))
        t = vertices[:, 1] - vertices[:, 0]
        return(np.stack([t[:, 1], -t[:, 0]], axis=1))

    def _close(self, facets: np.ndarray, dim: int, order: int) -> tuple:
        """ the cap facets, the mean nodes and the number of openings """
        n = self._nreal
        if dim == 2:
            # each open curve goes from a start, a vertex that ends no facet, to an end
            starts = np.setdiff1d(facets[:, 0], facets[:, 1])
            ends   = np.setdiff1d(facets[:, 1], facets[:, 0])
            if starts.shape[0] != ends.shape[0] or np.unique(facets[:, 0]).shape[0] != facets.shape[0]:
                raise ValueError('CavityVolume: the lining is not made of curves with one direction')
            if starts.shape[0] == 0:
                # a closed curve: no cap (the mean nodes of no opening raised)
                return(np.zeros((0, order + 1), dtype=int), sp.csr_matrix((0, n)), 0)
            graph  = sp.coo_matrix((np.ones(facets.shape[0]), (facets[:, 0], facets[:, 1])), shape=(n, n))
            _, label = connected_components(graph, directed=False)
            cap, rows = [], []
            for k, start in enumerate(starts):
                end = ends[label[ends] == label[start]]
                if end.shape[0] != 1:
                    raise ValueError('CavityVolume: an open curve of the lining has no single end')
                # the segment from the end back to the start, with its midpoint
                cap.append([end[0], start, n + k][:order + 1])
                rows.append(((end[0], start), (0.5, 0.5)))
            return(self._mean_nodes(np.array(cap, dtype=int).reshape(-1, order + 1), rows, n, starts.shape[0]))
        local  = np.array([[0, 1, 3], [1, 2, 4], [2, 0, 5]]) if order == 2 else np.array([[0, 1], [1, 2], [2, 0]])
        edges  = facets[:, local].reshape(-1, local.shape[1])
        # each edge is run by as many facets one way as the other where the lining is
        # closed, by one more one way on the border of an opening (that way is the
        # border): a difference of 2 or more is a flipped facet. Counts, not one facet
        # each way: two sheets of a real mesh may touch along an edge (4 facets)
        code   = edges[:, 0] * n + edges[:, 1]
        back   = edges[:, 1] * n + edges[:, 0]
        keys, first, count = np.unique(code, return_index=True, return_counts=True)
        where  = np.searchsorted(keys, back)
        found  = (where < keys.shape[0]) & (keys[np.minimum(where, keys.shape[0] - 1)] == back)
        excess = count[np.searchsorted(keys, code)] - np.where(found, count[np.minimum(where, keys.shape[0] - 1)], 0)
        if np.any(excess > 1):
            raise ValueError('CavityVolume: the facets of the lining do not have one orientation')
        # one border edge for each edge run once more one way
        border = np.zeros(code.shape[0], dtype=bool)
        border[first[excess[first] == 1]] = True
        open_  = edges[border]
        if open_.shape[0] == 0:
            return(np.zeros((0, facets.shape[1]), dtype=int), sp.csr_matrix((0, n)), 0)
        ring, degree = np.unique(open_[:, :2], return_counts=True)
        if np.any(degree > 2):
            # two openings that share a vertex were one, with one cap whose apex is the mean
            # of both rings: the cones crossed the cavity (a volume 2.2% away, with no word).
            # Their rings are told apart by the facets around the shared vertex
            return(self._close_touching(facets, open_, order))
        graph  = sp.coo_matrix((np.ones(open_.shape[0]), (open_[:, 0], open_[:, 1])), shape=(n, n))
        _, label = connected_components(graph, directed=False)
        loops, label = np.unique(label[ring], return_inverse=True)
        where  = {node: i for i, node in enumerate(ring)}
        rows   = []
        for k in range(loops.shape[0]):
            vertices = ring[label == k]
            rows.append((vertices, np.full(vertices.shape[0], 1.0 / vertices.shape[0])))
        apex   = n + label[[where[a] for a in open_[:, 0]]]
        cap    = [open_[:, 1], open_[:, 0], apex]
        if order == 2:
            # the midpoints of the straight edges of the cone, one for each ring vertex
            for i, node in enumerate(ring):
                vertices, weights = rows[label[i]]
                rows.append((np.append(vertices, node), np.append(0.5 * weights, 0.5)))
            middle = n + loops.shape[0] + np.array([where[a] for a in open_[:, 0]])
            cap   += [open_[:, 2], middle, n + loops.shape[0] + np.array([where[b] for b in open_[:, 1]])]
        return(self._mean_nodes(np.stack(cap, axis=1), rows, n, loops.shape[0]))

    def _close_touching(self, facets: np.ndarray, open_: np.ndarray, order: int) -> tuple:
        """ the caps of two openings whose rings share vertices: each ring is walked along
            its border edges. At a shared vertex two border edges leave; turning through the
            facets of the lining around the vertex from the edge that arrives leads to the
            edge of the other opening (the lining lies between the two openings), so the
            ring goes on along the other edge. Three openings at one vertex are refused:
            their order around it is not known from the facets alone """
        n      = self._nreal
        tri    = facets[:, :3]
        local  = np.array([[0, 1], [1, 2], [2, 0]])
        # the vertex that follows each directed edge in its facet
        code   = (tri[:, local[:, 0]] * n + tri[:, local[:, 1]]).ravel()
        third  = tri[:, [2, 0, 1]].ravel()
        keys, count = np.unique(code, return_counts=True)
        follow = dict(zip(code.tolist(), third.tolist()))
        border = {int(a) * n + int(b): i for i, (a, b) in enumerate(open_[:, :2])}
        leaving = {}
        for i, a in enumerate(open_[:, 0]):
            leaving.setdefault(int(a), []).append(i)
        if max(len(edges) for edges in leaving.values()) > 2:
            raise ValueError('CavityVolume: three or more openings meet at a vertex')
        label  = np.full(open_.shape[0], -1, dtype=np.int64)
        loops  = []
        for first in range(open_.shape[0]):
            if label[first] >= 0:
                continue
            k, edge = len(loops), first
            loops.append([])
            while label[edge] < 0:
                label[edge] = k
                loops[k].append(edge)
                u, v = int(open_[edge, 0]), int(open_[edge, 1])
                out  = leaving.get(v, [])
                if len(out) == 1:
                    edge = out[0]
                    continue
                if len(out) == 0:
                    raise ValueError('CavityVolume: a ring of an opening does not close')
                # turn through the lining from u -> v to the border edge of the other opening
                w = follow[u * n + v]
                for _ in range(facets.shape[0]):
                    if v * n + w in border:
                        break
                    if count[np.searchsorted(keys, w * n + v)] != 1:
                        # two sheets of the lining meet along v -> w: no single way round
                        raise ValueError('CavityVolume: openings touch where two sheets of the lining meet')
                    w = follow[w * n + v]
                else:
                    raise ValueError('CavityVolume: a ring of an opening does not close')
                other = border[v * n + w]
                edge  = out[1] if out[0] == other else out[0]
            if edge != loops[k][0]:
                raise ValueError('CavityVolume: a ring of an opening does not close')
        rows   = []
        for edges in loops:
            vertices = np.unique(open_[edges, :2])
            rows.append((vertices, np.full(vertices.shape[0], 1.0 / vertices.shape[0])))
        apex   = n + label
        cap    = [open_[:, 1], open_[:, 0], apex]
        if order == 2:
            # the midpoints of the straight edges of each cone, one for each vertex of its ring
            middle = {}
            for k, (vertices, weights) in enumerate(list(rows)):
                for node in vertices:
                    middle[(k, int(node))] = n + len(loops) + len(middle)
                    rows.append((np.append(vertices, node), np.append(0.5 * weights, 0.5)))
            cap   += [open_[:, 2], np.array([middle[(k, int(a))] for k, a in zip(label, open_[:, 0])]),
                      np.array([middle[(k, int(b))] for k, b in zip(label, open_[:, 1])])]
        return(self._mean_nodes(np.stack(cap, axis=1), rows, n, len(loops)))

    def _close_lids(self, facets: np.ndarray, order: int, nvertices: int) -> tuple:
        """ the caps of the lids given in config: one cone for each rim, from its edges
            to the mean of its vertices, as the lids of the reference simulator """
        n      = self._nreal
        if self._dim != 3:
            raise ValueError('CavityVolume: lids are for a solid in 3D')
        local  = np.array([[0, 1, 3], [1, 2, 4], [2, 0, 5]]) if order == 2 else np.array([[0, 1], [1, 2], [2, 0]])
        edges  = facets[:, local].reshape(-1, local.shape[1])
        # the directed edges of the lining, with their midpoint at order 2
        lining = dict(zip((edges[:, 0] * n + edges[:, 1]).tolist(), edges[:, -1].tolist()))
        rims, rows = [], []
        for k, lid in enumerate(self._lids):
            rim = np.asarray(lid, dtype=np.int64).ravel()
            if rim.shape[0] < 3 or np.unique(rim).shape[0] != rim.shape[0]:
                raise ValueError('CavityVolume: lid {} needs 3 or more different vertices'.format(k))
            if rim.min() < 0 or rim.max() >= nvertices:
                raise ValueError('CavityVolume: lid {} has a node that is not a vertex of the mesh'.format(k))
            a, b    = rim, np.roll(rim, -1)
            forward = sum(int(i) * n + int(j) in lining for i, j in zip(a, b))
            back    = sum(int(j) * n + int(i) in lining for i, j in zip(a, b))
            if forward + back == 0:
                raise ValueError('CavityVolume: lid {} has no edge on the lining'.format(k))
            if forward > 0 and back > 0:
                raise ValueError('CavityVolume: the rim of lid {} is not in order around the opening'.format(k))
            # the rim in the direction of the border of the lining (a .vtx gives either)
            rims.append(rim if forward > 0 else rim[::-1].copy())
            rows.append((rims[-1], np.full(rim.shape[0], 1.0 / rim.shape[0])))
        cap, chords = [], {}
        for k, rim in enumerate(rims):
            for i, j in zip(rim, np.roll(rim, -1)):
                facet = [int(j), int(i), n + k]
                if order == 2:
                    key = int(i) * n + int(j)
                    if key in lining:
                        middle = lining[key]
                    else:
                        # a chord across the hole: one midpoint for the two lids that run it
                        pair = (min(i, j), max(i, j))
                        if pair not in chords:
                            chords[pair] = n + len(rows)
                            rows.append((np.array(pair), np.array([0.5, 0.5])))
                        middle = chords[pair]
                    for node in (i, j):
                        rows.append((np.append(rims[k], node), np.append(rows[k][1] * 0.5, 0.5)))
                    facet += [middle, n + len(rows) - 2, n + len(rows) - 1]
                cap.append(facet)
        cap    = np.array(cap, dtype=np.int64)
        # closed: each directed edge of the vertices as often as its reverse
        tri    = np.vstack([facets[:, :3], cap[:, :3]])
        code   = tri[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2)
        m      = n + len(rows)
        keys, count = np.unique(code[:, 0] * m + code[:, 1], return_counts=True)
        rkeys, rcount = np.unique(code[:, 1] * m + code[:, 0], return_counts=True)
        if not (np.array_equal(keys, rkeys) and np.array_equal(count, rcount)):
            raise ValueError('CavityVolume: the lids do not close the lining')
        return(self._mean_nodes(cap, rows, n, len(rims)))

    @staticmethod
    def _mean_nodes(cap: np.ndarray, rows: list, n: int, openings: int) -> tuple:
        """ the cap facets, the matrix of the mean nodes, the number of openings """
        I = np.concatenate([np.full(len(nodes), i) for i, (nodes, _) in enumerate(rows)])
        J = np.concatenate([np.asarray(nodes) for nodes, _ in rows])
        V = np.concatenate([np.asarray(weights) for _, weights in rows])
        return(cap, sp.csr_matrix((V, (I, J)), shape=(len(rows), n)), openings)

    def _loads(self, x: np.ndarray, facets: np.ndarray) -> np.ndarray:
        """ int N_a n da on the facets, summed at the nodes of x """
        X      = x[facets]                                                 # (f, a, i)
        T      = np.einsum('qak,fai->fqki', self._dN, X)
        if self._dim == 3:
            n  = np.cross(T[..., 0, :], T[..., 1, :])
        else:
            n  = np.stack([T[..., 0, 1], -T[..., 0, 0]], axis=-1)
        local  = np.einsum('q,qa,fqi->fai', self._w, self._N, n)
        # one sum per component: np.add.at took 4.7 times as long, the same values (both
        # add in the order of the facets)
        index  = facets.ravel()
        L      = np.stack([np.bincount(index, local[..., i].ravel(), minlength=x.shape[0])
                           for i in range(x.shape[1])], axis=1)
        return(L)

    def _positions(self, displacement: np.ndarray) -> np.ndarray:
        """ the deformed nodes, then the mean nodes """
        x = self._coords + np.asarray(displacement, dtype=np.float64).reshape(self._nreal, self._dim)
        return(np.vstack([x, self._means @ x]))

    def _surface_loads(self, displacement: np.ndarray) -> tuple:
        """ the positions and the loads of the lining and of the caps, for the
            displacement; the same arrays as the last time for the same displacement """
        # one shape: the callers give (n,1), (n,) and (nnodes,3), and the arrays of
        # different shapes were never equal (22 of 34 recomputations were the same)
        u = np.asarray(displacement, dtype=np.float64).reshape(-1)
        if self._last is None or not np.array_equal(self._last[0], u):
            x          = self._positions(u)
            self._last = (u.copy(), x, self._loads(x, self._lining), self._loads(x, self._cap))
        return(self._last[1:])

    def _signed_volume(self, displacement: np.ndarray) -> float:
        x, lining, cap = self._surface_loads(displacement)
        return(float(np.sum(x * (lining + cap))) / self._dim)

    # ---- the cavity pressure ------------------------------------------------
    def select(self):
        """ select() returns the function that chooses the facets of the lining """
        return(self._select)

    def set_pressure(self, pressure: float):
        """ set_pressure(pressure) sets the cavity pressure """
        self._pressure = pressure
        # the normals out of the solid point into the cavity when the orientation is -1
        self._Lining.set_pressure(-self._orientation * pressure)

    def pressure(self) -> float:
        """ pressure() returns the cavity pressure """
        return(self._pressure)

    def set_load(self, load: float):
        """ set_load(load) sets the factor that multiplies the pressure """
        self._load = load
        self._Lining.set_load(load)

    def load(self) -> float:
        """ load() returns the factor that multiplies the pressure """
        return(self._load)

    def lining_load(self) -> PressureLoad:
        """ lining_load() returns the PressureLoad of the cavity pressure on the lining """
        return(self._Lining)

    def cap_residual(self, U) -> np.ndarray:
        """ cap_residual(U) returns the force of the cavity pressure on the nodes of the
            openings, as a term of the residual of the displacement (the first unknowns of
            U), shape (nnodes*dim,1) """
        # after a failed set-up the openings are 0: zeros of the new mesh with no word
        self._require_setup()
        if self._openings == 0 or self._pressure == 0.0:
            return(np.zeros((self._nreal * self._dim, 1)))
        u = np.asarray(U)[:self._nreal * self._dim]
        return(-self._load * self._pressure * self.cap_gradient(u).reshape(-1, 1))

    def cap_jacobian(self, U) -> sp.csr_matrix:
        """ cap_jacobian(U) returns the derivative of cap_residual, shape
            (nnodes*dim,nnodes*dim), or None when it is zero """
        self._require_setup()
        if self._openings == 0 or self._pressure == 0.0:
            return(None)
        u    = np.asarray(U)[:self._nreal * self._dim]
        dim  = self._dim
        # d^2 V / dx dx on the closed surface is d/dx of int N_a n da: on the cap facets
        x    = self._positions(u)
        X    = x[self._cap]
        T    = np.einsum('qak,fai->fqki', self._dN, X)
        if dim == 3:
            eps  = np.zeros((3, 3, 3))
            eps[0, 1, 2] = eps[1, 2, 0] = eps[2, 0, 1] = 1.0
            eps[0, 2, 1] = eps[2, 1, 0] = eps[1, 0, 2] = -1.0
            # d(x_1 x x_2)_i / dx_bj = eps_ijl (dN_b/d1 x_2 - dN_b/d2 x_1)_l
            y    = (np.einsum('qb,fql->fqbl', self._dN[..., 0], T[..., 1, :])
                    - np.einsum('qb,fql->fqbl', self._dN[..., 1], T[..., 0, :]))
            K    = np.einsum('q,qa,ijl,fqbl->faibj', self._w, self._N, eps, y)
        else:
            R    = np.array([[0.0, 1.0], [-1.0, 0.0]])
            K    = np.einsum('q,qa,ij,qb->aibj', self._w, self._N, R, self._dN[..., 0])
            K    = np.broadcast_to(K, (self._cap.shape[0],) + K.shape)
        nn   = self._cap.shape[1]
        dofs = (self._cap[:, :, None] * dim + np.arange(dim)).reshape(-1, nn * dim)
        rows = np.broadcast_to(dofs[:, :, None], (dofs.shape[0], nn * dim, nn * dim)).ravel()
        cols = np.broadcast_to(dofs[:, None, :], (dofs.shape[0], nn * dim, nn * dim)).ravel()
        size = x.shape[0] * dim
        K    = sp.csr_matrix((np.ascontiguousarray(K).reshape(-1), (rows, cols)), shape=(size, size))
        Q    = sp.kron(sp.vstack([sp.identity(self._nreal), self._means]), sp.identity(dim)).tocsr()
        return(sp.csr_matrix(-self._load * self._pressure * self._orientation * (Q.T @ K @ Q)))

    # ---- geometry -----------------------------------------------------------
    def openings(self) -> int:
        """ openings() returns the number of openings closed by a cap """
        return(self._openings)

    def selection(self) -> object:
        """ selection() returns the selection of the facets of the lining """
        return(self._select)

    def _require_setup(self):
        """ refuses a cavity that is not set up (none yet, or the last set-up failed) """
        if self._lining is None:
            raise RuntimeError('CavityVolume: not set up (the last set-up failed, or none was made)')

    def volume(self, displacement: np.ndarray) -> float:
        """ volume(displacement) returns the volume for the displacement of the nodes of the
            space, shape (nnodes,dim) """
        self._require_setup()
        return(self._orientation * self._signed_volume(displacement))

    def gradient(self, displacement: np.ndarray) -> np.ndarray:
        """ gradient(displacement) returns dV/du at the nodes of the space, shape (nnodes,dim) """
        self._require_setup()
        return(self.lining_gradient(displacement) + self.cap_gradient(displacement))

    def lining_gradient(self, displacement: np.ndarray) -> np.ndarray:
        """ lining_gradient(displacement) returns the part of dV/du from the lining: the force
            of a unit cavity pressure on it """
        self._require_setup()
        return(self._orientation * self._surface_loads(displacement)[1][:self._nreal])

    def cap_gradient(self, displacement: np.ndarray) -> np.ndarray:
        """ cap_gradient(displacement) returns the part of dV/du from the caps, at the nodes
            of the openings: zero for a closed lining """
        self._require_setup()
        L = self._surface_loads(displacement)[2]
        return(self._orientation * (L[:self._nreal] + self._means.T @ L[self._nreal:]))

    def lining_sign(self) -> float:
        """ lining_sign() returns the pressure of a PressureLoad on the lining for a unit
            cavity pressure: 1 when the normals out of the solid point into the cavity """
        self._require_setup()
        return(-self._orientation)
