#!/usr/bin/env python
"""
    AMGPrecond: algebraic multigrid preconditioner by smoothed aggregation.

    The hierarchy is built on the host from the matrix alone (no mesh), and one
    V-cycle, made of sparse products only, is applied on the device. With it the
    number of iterations of CG or GMRES grows very little with the size of the
    mesh, while it doubles at every mesh halving with the Jacobi preconditioner.

    P. Vanek, J. Mandel, M. Brezina, "Algebraic multigrid by smoothed
    aggregation for second and fourth order elliptic problems", Computing 56
    (1996). Parallel aggregation: N. Bell, S. Dalton, L.N. Olson, "Exposing
    fine-grained parallelism in algebraic multigrid methods", SIAM J. Sci.
    Comput. 34 (2012). Chebyshev smoother: M. Adams, M. Brezina, J. Hu, R.
    Tuminaro, "Parallel multigrid smoothing: polynomial versus Gauss-Seidel",
    J. Comput. Phys. 188 (2003).

    Copyright 2022-2023 Cesare Corrado (c.corrado@imperial.ac.uk)
"""
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
import tensorflow as tf
from tensorflow.python.ops.linalg.sparse.sparse_csr_matrix_ops import CSRSparseMatrix
from gpuSolve.linearsolvers.abstract_precond import AbstractPrecond


class AMGPrecond(AbstractPrecond):
    """
    Class AMGPrecond
    This class implements one V-cycle of smoothed-aggregation multigrid.
    The V-cycle is a symmetric operator for a symmetric matrix, so it can
    precondition ConjGrad as well as GMRES.

    smoother: 'chebyshev' (default), 'jacobi' or 'auto'. The Chebyshev polynomial damps
    the eigenvalues of D^-1 A in a real interval: on a matrix where convection dominates
    they are complex, and it amplifies the error (2.2 times per step on a convection-
    diffusion matrix at a cell Peclet number of 2.4), so GMRES stalls. 'jacobi' is one
    sweep x += D^-1 (b - A x) / rho(D^-1 A): it converged at every cell Peclet number
    tried (0 to 20) of a convection-diffusion matrix, and in the velocity block of a
    channel flow where the default stalled, but it is weaker on a symmetric matrix (19
    GMRES iterations instead of 10 on the Laplacian). It is not enough everywhere: in a
    channel at a Reynolds number of 200 (48 x 12 cells, mu 0.005) GMRES stalled with
    it as well; there the preconditioner 'lu' is the one that works.
    'auto' chooses from the matrix: 'jacobi' when ||S - S^T|| > asymmetry ||S + S^T||
    (Frobenius norms), 'chebyshev' otherwise, with S = D^-1/2 A D^-1/2 on the unknowns
    that are coupled to others: the measure does not depend on the units, and the unit
    rows of the fixed unknowns do not dilute it (with A itself, a matrix scaled by 1e-4
    looked symmetric and took the Chebyshev smoother, which stalled). With asymmetry
    0.05 it kept the Chebyshev smoother in a steady cavity (at most 0.03: 41
    iterations instead of 68) and took the Jacobi one in two channels (0.25 and 0.36:
    39 to 43 iterations instead of 48 to 53, and of a failure). On convection-
    diffusion matrices (32^2 to 128^2 nodes) the Chebyshev smoother takes fewer
    iterations up to 0.11 (18 against 26 at 0.11 on 64^2 nodes) but fails from 0.16,
    while the Jacobi one costs at most 1.8 times its iterations: the threshold keeps a
    margin below the failure.
    """

    def __init__(self, config: dict = None):
        # precision of the V-cycle, which may be lower than the one of the system
        self._dtype : tf.DType           = tf.float32
        # unknowns per node: the matrix is ordered node by node, with the
        # components of one node next to each other (3 for a 3D displacement)
        self._block_size : int           = 1
        # vectors that the operator maps (almost) to zero, one per column: the
        # coarse spaces reproduce them exactly. None means one constant per
        # component, which is right for diffusion; elasticity needs the rigid
        # body rotations too.
        self._near_nullspace : np.ndarray = None
        # strength of connection: nodes i,j may be aggregated when
        # |A_ij| > theta sqrt(|A_ii| |A_jj|); halved at every level because the
        # coarse matrices have more and weaker connections (Vanek et al.)
        self._theta : float              = 0.08
        self._max_levels : int           = 20
        # size below which the matrix is inverted exactly (dense)
        self._coarse_size : int          = 500
        # number of sparse products of one smoothing step, and ratio between the
        # largest and the smallest eigenvalue that the smoother damps
        self._degree : int               = 2
        self._eig_ratio : float          = 10.0
        # 'chebyshev' (degree products, see _smooth), 'jacobi' (one product) or 'auto'
        self._smoother : str             = 'chebyshev'
        # with smoother 'auto', the ratio ||S - S^T|| / ||S + S^T|| above which the levels
        # take the Jacobi smoother (see the class docstring)
        self._asymmetry : float          = 0.05
        # host threads of the sparse products of the set-up
        self._nthreads : int             = 8

        if config is not None:
            for attribute in self.__dict__.keys():
                if attribute[1:] in config.keys():
                    setattr(self, attribute, config[attribute[1:]])

        if self._smoother not in ('chebyshev', 'jacobi', 'auto'):
            raise ValueError("AMGPrecond: smoother = {}: expected 'chebyshev', 'jacobi' or 'auto'".format(self._smoother))
        # the smoother of the levels of the present matrix (see _choose_smoother)
        self._jacobi : bool              = self._smoother == 'jacobi'
        self._levels : list              = []
        self._coarse_inverse : tf.Tensor = None
        self._sizes : list               = []
        self._nnz : list                 = []

    # ---- accessors ----------------------------------------------------------
    def set_near_nullspace(self, near_nullspace: np.ndarray):
        """ set_near_nullspace(near_nullspace) assigns the near-kernel vectors, one per column """
        self._near_nullspace = near_nullspace

    def sizes(self) -> list:
        """ sizes() returns the number of unknowns of every level """
        return(self._sizes)

    def operator_complexity(self) -> float:
        """ operator_complexity() returns the stored entries of all the levels
            divided by those of the matrix: the memory and the cost of a cycle """
        self._require_hierarchy()
        return(float(sum(self._nnz)) / self._nnz[0])

    def ready(self) -> bool:
        """ ready() returns False with no hierarchy (none yet, or the last set-up failed) """
        return(len(self._sizes) > 0)

    def _require_hierarchy(self):
        """ raises when no hierarchy is built (none yet, or the last set-up failed): an
            IndexError of an empty list before """
        if len(self._sizes) == 0:
            raise RuntimeError('AMGPrecond: no hierarchy (the last set-up failed, or none was made)')

    # ---- set-up (host) ------------------------------------------------------
    @staticmethod
    def _strength(A: sp.bsr_matrix, theta: float) -> sp.csr_matrix:
        """ symmetric graph of the strong connections between nodes, no diagonal """
        nnode = A.shape[0] // A.blocksize[0]
        norms = np.sqrt(np.sum(A.data**2, axis=(1, 2)))
        N     = sp.csr_matrix((norms, A.indices, A.indptr), shape=(nnode, nnode)).tocoo()
        diag  = np.zeros(nnode)
        on    = N.row == N.col
        diag[N.row[on]] = N.data[on]
        keep  = np.logical_and(~on, N.data > theta * np.sqrt(diag[N.row] * diag[N.col]))
        C     = sp.csr_matrix((np.ones(np.count_nonzero(keep), dtype=np.int8),
                               (N.row[keep], N.col[keep])), shape=N.shape)
        return((C + C.T).tocsr())

    @staticmethod
    def _aggregate(C: sp.csr_matrix) -> tuple:
        """ partitions the nodes of the graph C into aggregates; returns the
            aggregate of every node (-1: none) and the number of aggregates.
            The roots are a maximal set of nodes at distance > 2 of each other.
            Every step is a whole-array operation; the sequential algorithm
            would be a Python loop over the nodes.
        """
        aggregate = np.full(C.shape[0], -1, dtype=np.int64)
        # a node with no strong connection (a Dirichlet row, a node dominated by
        # its diagonal) is solved by the smoother and needs no coarse unknown
        active    = np.flatnonzero(np.diff(C.indptr) > 0)
        n         = active.shape[0]
        if n == 0:
            return(aggregate, 0)
        C         = C[active][:, active].tocsr()
        start     = C.indptr[:-1]

        def spread(values):
            return(np.maximum(values, np.maximum.reduceat(values[C.indices], start)))

        # key = random rank, + n while undecided, + 2n for a root, -1 when out;
        # fixed seed: the same matrix must give the same preconditioner
        rank      = np.random.default_rng(0).permutation(n).astype(np.int64)
        key       = rank + n
        undecided = np.ones(n, dtype=bool)
        while np.any(undecided):
            reach          = spread(spread(key))
            root           = np.logical_and(undecided, reach == key)
            out            = np.logical_and(undecided, reach >= 2 * n)
            key[root]      = rank[root] + 2 * n
            key[out]       = -1
            undecided      = np.logical_and(undecided, ~np.logical_or(root, out))
        roots       = np.flatnonzero(key >= 2 * n)
        local       = np.full(n, -1, dtype=np.int64)
        local[roots] = np.arange(roots.shape[0])
        # neighbours of a root first (no node has two of them), then the rest
        near        = spread(local)
        local       = np.where(near >= 0, near, spread(near))
        aggregate[active] = local
        return(aggregate, roots.shape[0])

    @staticmethod
    def _tentative(aggregate: np.ndarray, nagg: int, B: np.ndarray, block_size: int) -> tuple:
        """ piecewise prolongator that reproduces B: B is orthonormalised inside
            every aggregate (Gram-Schmidt on all the aggregates at once).
            Returns the prolongator and the coarse near-kernel.
        """
        nvec    = B.shape[1]
        dof_agg = np.repeat(aggregate, block_size)
        inside  = dof_agg >= 0
        agg     = dof_agg[inside]
        Q       = B[inside, :].copy()
        R       = np.zeros((nagg, nvec, nvec))
        for j in range(nvec):
            norm0 = np.sqrt(np.bincount(agg, Q[:, j]**2, minlength=nagg))
            for i in range(j):
                r          = np.bincount(agg, Q[:, i] * Q[:, j], minlength=nagg)
                Q[:, j]   -= r[agg] * Q[:, i]
                R[:, i, j] = r
            norm = np.sqrt(np.bincount(agg, Q[:, j]**2, minlength=nagg))
            # an aggregate too small for all the vectors (two nodes cannot carry
            # six rigid modes) gets a zero column, see build_preconditioner
            good          = norm > 1.0e-8 * np.maximum(norm0, 1.0e-300)
            scale         = np.where(good, 1.0 / np.where(good, norm, 1.0), 0.0)
            Q[:, j]      *= scale[agg]
            R[:, j, j]    = np.where(good, norm, 0.0)
        # one dense block per aggregated node
        start = np.concatenate([[0], np.cumsum(aggregate >= 0)])
        T     = sp.bsr_matrix((Q.reshape(-1, block_size, nvec), aggregate[aggregate >= 0], start),
                              shape=(B.shape[0], nagg * nvec))
        return(T, R.reshape(nagg * nvec, nvec))

    @staticmethod
    def _spectral_radius(A: sp.csr_matrix, dinv: np.ndarray, nsteps: int = 15) -> float:
        """ largest eigenvalue (modulus) of D^-1 A, from a short Arnoldi run """
        nsteps = min(nsteps, A.shape[0])
        V      = np.zeros((nsteps + 1, A.shape[0]))
        H      = np.zeros((nsteps + 1, nsteps))
        v      = np.random.default_rng(0).standard_normal(A.shape[0])
        V[0]   = v / np.linalg.norm(v)
        k      = 0
        for k in range(nsteps):
            w             = dinv * (A @ V[k])
            H[:k + 1, k]  = V[:k + 1] @ w
            w            -= V[:k + 1].T @ H[:k + 1, k]
            H[k + 1, k]   = np.linalg.norm(w)
            if H[k + 1, k] < 1.0e-12 * np.abs(H).max():
                break
            V[k + 1]      = w / H[k + 1, k]
        return(float(np.abs(np.linalg.eigvals(H[:k + 1, :k + 1])).max()))

    @staticmethod
    def _scale_rows(d: np.ndarray, M: sp.bsr_matrix) -> sp.bsr_matrix:
        """ diag(d) M, in block format """
        rows = np.repeat(np.arange(M.indptr.shape[0] - 1), np.diff(M.indptr))
        data = d.reshape(-1, M.blocksize[0])[rows][:, :, np.newaxis] * M.data
        return(sp.bsr_matrix((data, M.indices, M.indptr), shape=M.shape))

    def _product(self, X: sp.bsr_matrix, Y: sp.bsr_matrix) -> sp.bsr_matrix:
        """ X Y on the host, the rows of X shared among threads.
            The matrices of a vector problem are made of small dense blocks: in
            block format the product works on the graph of the nodes. On 108k
            unknowns of 3D elasticity the coarse matrix takes 110 ms, against
            921 ms with scalar rows on one thread. The sparse product of the
            device is not an option: on the same matrix it asks for a 8.8 GB
            work space.
        """
        nrow = X.shape[0] // X.blocksize[0]
        nthr = min(self._nthreads, max(nrow // 1000, 1))
        if nthr <= 1:
            return(sp.bsr_matrix(X @ Y))
        cuts  = np.linspace(0, nrow, nthr + 1).astype(np.int64)
        parts = []
        for first, last in zip(cuts[:-1], cuts[1:]):
            lo, hi = X.indptr[first], X.indptr[last]
            parts.append(sp.bsr_matrix((X.data[lo:hi], X.indices[lo:hi], X.indptr[first:last + 1] - lo),
                                       shape=((last - first) * X.blocksize[0], X.shape[1])))
        with ThreadPoolExecutor(nthr) as pool:
            done = list(pool.map(lambda part: sp.bsr_matrix(part @ Y), parts))
        shift = np.cumsum([0] + [part.indptr[-1] for part in done])
        start = np.concatenate([[0]] + [part.indptr[1:] + off for part, off in zip(done, shift)])
        return(sp.bsr_matrix((np.concatenate([part.data for part in done]),
                              np.concatenate([part.indices for part in done]), start),
                             shape=(X.shape[0], Y.shape[1])))

    def _to_device(self, M: sp.spmatrix) -> tf.Tensor:
        """ CSR variant tensor of a SciPy matrix """
        M = sp.csr_matrix(M)
        M.eliminate_zeros()
        M.sort_indices()
        M = M.tocoo()
        return(CSRSparseMatrix(tf.sparse.SparseTensor(
            np.stack([M.row, M.col], axis=1).astype(np.int64),
            tf.constant(M.data, dtype=self._dtype), M.shape))._matrix)

    def _set_operator(self, lvl: dict, A: sp.bsr_matrix):
        """ stores the matrix of a level and what its smoother needs """
        diag = A.diagonal()
        if np.any(diag == 0.0):
            raise ValueError('AMGPrecond: zero on the diagonal; a saddle-point matrix needs a '
                             'block preconditioner')
        lvl['dinv_host'] = 1.0 / diag
        lvl['rho']       = self._spectral_radius(A, lvl['dinv_host'])
        lvl['dinv']      = tf.constant(lvl['dinv_host'][:, np.newaxis], dtype=self._dtype)
        lvl['A']         = self._to_device(A)
        lvl['jacobi']    = self._jacobi

    def _coarse_matrix(self, A: sp.bsr_matrix, P: sp.bsr_matrix, R: sp.bsr_matrix) -> sp.bsr_matrix:
        """ Galerkin matrix R A P of the next level """
        Ac    = self._product(R, self._product(A, P))
        # the coarse unknowns of a zero column are never excited; a unit
        # diagonal keeps the coarse matrix invertible
        empty = Ac.diagonal() == 0.0
        if np.any(empty):
            Ac = (Ac + sp.diags(empty.astype(np.float64)).tobsr(Ac.blocksize)).tobsr(Ac.blocksize)
        return(Ac)

    def _set_coarse_inverse(self, A: sp.bsr_matrix):
        """ dense inverse of the coarsest matrix; a pseudo-inverse, because the
            matrix of a pure Neumann problem is singular """
        self._coarse_inverse = tf.constant(np.linalg.pinv(A.toarray(), rcond=1.0e-12), dtype=self._dtype)

    def _fine_matrix(self, I: np.ndarray, J: np.ndarray, V: np.ndarray, msize: int) -> sp.bsr_matrix:
        if msize % self._block_size != 0:
            raise ValueError('AMGPrecond: {} unknowns are not a multiple of the block size {}'.format(
                msize, self._block_size))
        A = sp.csr_matrix((np.asarray(V, dtype=np.float64), (I, J)), shape=(msize, msize))
        return(A.tobsr((self._block_size, self._block_size)))

    def _choose_smoother(self, A: sp.bsr_matrix):
        """ with smoother 'auto', the one of all the levels from the asymmetry of the
            matrix. The coarse matrices are less symmetric (their cell Peclet number is
            larger): chosen level by level, the Jacobi smoother on the coarse levels of a
            convection-diffusion matrix of asymmetry 0.03 took 15 GMRES iterations
            instead of 11 """
        if self._smoother == 'auto':
            self._jacobi = bool(self.asymmetry_of(A) > self._asymmetry)

    @staticmethod
    def asymmetry_of(A: sp.spmatrix) -> float:
        """ asymmetry_of(A) returns ||S - S^T|| / ||S + S^T||, S = D^-1/2 A D^-1/2 on the
            unknowns with a coupling to others (a fixed unknown keeps only its unit
            diagonal): it does not change with the units of A, nor with a scaling of its
            rows and columns by the same factors. It does change with rows scaled alone
            (equations in different units): a symmetric matrix with rows from 1 to 100
            gave 0.02 """
        # a copy: eliminate_zeros would change the caller's matrix
        C = sp.csr_matrix(A, copy=True)
        C.eliminate_zeros()
        d = np.abs(C.diagonal())
        s = np.ones_like(d)
        s[d > 0.0] = 1.0 / np.sqrt(d[d > 0.0])
        coupled = np.diff(C.indptr) > 1
        S = (sp.diags(s) @ C @ sp.diags(s)).tocsr()[coupled][:, coupled]
        total = spla.norm(S + S.T)
        return(0.0 if total == 0.0 else float(spla.norm(S - S.T) / total))

    def build_preconditioner(self, I: np.ndarray, J: np.ndarray, V: np.ndarray, msize: int):
        """ build_preconditioner(I,J,V,msize): builds the multigrid hierarchy
            from the matrix in sparse coo form """
        self._count_setup()
        try:
            self._build(I, J, V, msize)
        except BaseException as err:
            # a hierarchy half built (a zero on the diagonal) kept the size of the matrix:
            # the next update took the fine matrix for the coarsest one and inverted it,
            # dense (80 GB at 100k unknowns), instead of the same error
            self._levels, self._sizes, self._nnz, self._coarse_inverse = [], [], [], None
            print(f"Unexpected {err=}, {type(err)=}")
            raise

    def _build(self, I: np.ndarray, J: np.ndarray, V: np.ndarray, msize: int):
        """ the hierarchy of build_preconditioner """
        A = self._fine_matrix(I, J, V, msize)
        self._choose_smoother(A)
        if self._near_nullspace is None:
            B = np.tile(np.eye(self._block_size), (msize // self._block_size, 1))
        else:
            B = np.asarray(self._near_nullspace, dtype=np.float64)
        theta                = self._theta
        self._levels         = []
        self._coarse_inverse = None
        self._sizes          = [msize]
        self._nnz            = [A.nnz]
        while A.shape[0] > self._coarse_size:
            lvl = {'P': None}
            self._set_operator(lvl, A)
            self._levels.append(lvl)
            if len(self._levels) >= self._max_levels:
                return
            aggregate, nagg = self._aggregate(self._strength(A, theta))
            if nagg == 0 or nagg * B.shape[1] > 0.8 * A.shape[0]:
                # nothing left to coarsen: the smoother solves this level alone
                return
            T, B  = self._tentative(aggregate, nagg, B, A.blocksize[0])
            # 4/3 is the damping that minimises the energy of the smoothed basis
            omega = 4.0 / 3.0 / lvl['rho']
            P     = (T - self._scale_rows(omega * lvl['dinv_host'], self._product(A, T))).tobsr(T.blocksize)
            lvl['P_host'] = P
            lvl['R_host'] = P.T.tobsr(P.blocksize[::-1])
            lvl['P']      = self._to_device(P)
            A             = self._coarse_matrix(A, P, lvl['R_host'])
            theta        *= 0.5
            self._sizes.append(A.shape[0])
            self._nnz.append(A.nnz)
        self._set_coarse_inverse(A)

    def update_preconditioner(self, I: np.ndarray, J: np.ndarray, V: np.ndarray, msize: int):
        """ update_preconditioner(I,J,V,msize): adapts the hierarchy to new
            values of the matrix. The aggregates and the prolongators are kept,
            the matrices of all the levels are recomputed: the coarse spaces
            change little between two Newton iterations, the operators do not.
        """
        if len(self._sizes) == 0 or self._sizes[0] != msize:
            # build_preconditioner counts it: counted here too, one set-up gave 2
            self.build_preconditioner(I, J, V, msize)
            return
        self._count_setup()
        try:
            self._update(I, J, V, msize)
        except BaseException as err:
            # levels of the new matrix above the error and of the old one below it gave a
            # V-cycle of neither (0.18 away from the old one): none is left
            self._levels, self._sizes, self._nnz, self._coarse_inverse = [], [], [], None
            print(f"Unexpected {err=}, {type(err)=}")
            raise

    def _update(self, I: np.ndarray, J: np.ndarray, V: np.ndarray, msize: int):
        """ the new operators of update_preconditioner """
        A = self._fine_matrix(I, J, V, msize)
        self._choose_smoother(A)
        for lvl in self._levels:
            self._set_operator(lvl, A)
            if lvl['P'] is None:
                return
            A = self._coarse_matrix(A, lvl['P_host'], lvl['R_host'])
        self._set_coarse_inverse(A)

    # ---- V-cycle (device) ---------------------------------------------------
    def _smooth(self, lvl: dict, b: tf.Tensor, x: tf.Tensor = None) -> tf.Tensor:
        """ Chebyshev iteration for A x = b from x (None: from zero). It is a
            polynomial of D^-1 A: products only, unlike Gauss-Seidel, and a
            symmetric operator, which CG requires. On a level of the Jacobi smoother
            (see smoother), one damped Jacobi sweep instead.
        """
        if lvl['jacobi']:
            r = b if x is None else b - tf.raw_ops.SparseMatrixMatMul(a=lvl['A'], b=x)
            d = lvl['dinv'] * r / lvl['rho']
            return(d if x is None else x + d)
        upper  = 1.1 * lvl['rho']
        lower  = upper / self._eig_ratio
        centre = 0.5 * (upper + lower)
        half   = 0.5 * (upper - lower)
        r      = b if x is None else b - tf.raw_ops.SparseMatrixMatMul(a=lvl['A'], b=x)
        d      = lvl['dinv'] * r / centre
        x      = d if x is None else x + d
        old    = half / centre
        for _ in range(self._degree - 1):
            r   = r - tf.raw_ops.SparseMatrixMatMul(a=lvl['A'], b=d)
            new = 1.0 / (2.0 * centre / half - old)
            d   = (new * old) * d + (2.0 * new / half) * (lvl['dinv'] * r)
            x   = x + d
            old = new
        return(x)

    def solve_precond_system(self, residual: tf.constant) -> tf.constant:
        """ solve_precond_system(residual) applies one V-cycle to the residual.
            The cycle may run in a lower precision than the system: the residual
            is converted on the way in and the result on the way out. """
        if residual.dtype != self._dtype:
            return(tf.cast(self.solve_precond_system(tf.cast(residual, self._dtype)), residual.dtype))
        self._require_hierarchy()
        rhs = []
        sol = []
        b   = residual
        for lvl in self._levels:
            x = self._smooth(lvl, b)
            rhs.append(b)
            sol.append(x)
            if lvl['P'] is None:
                break
            r = b - tf.raw_ops.SparseMatrixMatMul(a=lvl['A'], b=x)
            b = tf.raw_ops.SparseMatrixMatMul(a=lvl['P'], b=r, transpose_a=True)
        if self._coarse_inverse is not None:
            e = tf.linalg.matmul(self._coarse_inverse, b)
        else:
            e = self._smooth(self._levels[-1], rhs.pop(), sol.pop())
        for lvl, b, x in zip(reversed(self._levels[:len(rhs)]), reversed(rhs), reversed(sol)):
            x = x + tf.raw_ops.SparseMatrixMatMul(a=lvl['P'], b=e)
            e = self._smooth(lvl, b, x)
        return(e)
