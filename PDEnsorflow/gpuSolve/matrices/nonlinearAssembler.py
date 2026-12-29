#!/usr/bin/env python
"""
    NonlinearAssembler: residual and Jacobian of a nonlinear problem, assembled
    on the device at every iteration.

    Copyright 2022-2023 Cesare Corrado (c.corrado@imperial.ac.uk)
"""
import functools
import numpy as np
import scipy.sparse as sp
import tensorflow as tf
from tensorflow.python.ops.linalg.sparse.sparse_csr_matrix_ops import CSRSparseMatrix
from gpuSolve.matrices.abstractForm import AbstractForm
from gpuSolve.matrices.globalMatrices import _batch_contrabasis_dispatch
from gpuSolve.matrices.localForms import local_matrix, local_vector
from gpuSolve.matrices.smallContraction import broadcast_products, contract
from gpuSolve.matrices.referenceElement import ELEMENT_DIM, quadrature, shape_functions


class NonlinearAssembler:
    """
    Class NonlinearAssembler
    This class assembles the problem described by an AbstractForm on one or more
    FunctionSpace (the fields) defined on the same mesh. The unknowns of the
    fields follow each other in one global vector of shape (size,1).

    The sparsity pattern never changes during a run: everything that depends on
    it only (which entry of the matrix every element entry goes to, the order of
    the CSR format) is computed once, on the host. An assembly computes values.

    Memory of the device: it holds the entries of the matrix, never those of all
    the elements, which are 3 to 16 times more. The arrays with a row per element
    stay on the host; each batch is sent, integrated, and added in place to the
    global entries. The peak of an assembly is twice the entries of the matrix
    plus one batch (batch_mb).

    device_arrays (default False) keeps those arrays on the device, cut into the
    batches once: they are small next to the local matrices (76 MiB for the 213,151
    tetrahedra of a four-chamber heart), and sending them again at every assembly
    costs more than the kernels of a small batch. The element data changed by
    update_element_data are sent again, and only those. The places of the local
    matrices in the entries of the matrix stay on the device as well.

    add_boundary_form adds the integral of another AbstractForm on a part of the
    boundary, such as a pressure on the deformed surface.

    fused_kernels (default False) compiles the kernel of a batch with XLA, with the
    small products of the forms written as broadcast sums (see smallContraction),
    so that each kernel becomes a few fused loops. It is 4 to 5 times faster on a
    large mesh, the same to rounding; each batch shape is compiled once, which
    takes seconds to a minute.
    """

    def __init__(self, spaces: list, form: AbstractForm, config: dict = None):
        # degree of the polynomials that the quadrature integrates exactly; None
        # takes twice the highest order of the spaces
        self._quad_degree : int      = None
        # float64: in float32 the residual of a Newton iteration stops at about
        # 1e-6 of its terms, before the quadratic convergence can be seen
        self._dtype : tf.DType       = tf.float64
        # elements assembled in one batch; None takes as many as fit in batch_mb.
        # The local matrices of a whole mesh do not fit the device: 9 GB for 1M
        # P2-P1 tetrahedra in float64, before any index
        self._batch : int            = None
        # device memory, in MiB, that the local matrices of a batch may take
        self._batch_mb : float       = 256.0
        # XLA kernels with broadcast products: opt-in, as the compilation of every
        # batch shape costs more than it saves on a small mesh or a short run
        self._fused_kernels : bool   = False
        # the arrays with a row per element on the device, cut into batches once:
        # opt-in, as it takes device memory for the whole run (see the class note)
        self._device_arrays : bool   = False
        # the indices of the pattern on the device, made at the first matrix(): from the
        # numpy array each call copied them from the host (0.05 s of 0.13 s for a Jacobian
        # of 5.9 million entries on the GPU). On by default: the matrix is the same to the bit
        self._device_indices : tf.Tensor = None
        if config is not None:
            for attribute in self.__dict__.keys():
                if attribute[1:] in config.keys():
                    setattr(self, attribute, config[attribute[1:]])

        self._spaces : list          = list(spaces)
        self._Form : AbstractForm    = form
        self._offsets : np.ndarray   = None
        self._old : list             = []
        self._fixed : np.ndarray     = None
        self._free_mask : tf.Tensor  = None
        # the free unknowns on the host, for extra_jacobian
        self._free_host : np.ndarray = None
        # the entries of the rows and columns of the fixed unknowns, and their values
        self._fixed_entries : tf.Tensor = None
        self._fixed_values : tf.Tensor  = None
        # with device_arrays: for each group number, the (arrays of the batch, slice)
        # on the device, made at the first assembly
        self._device_batches : dict  = {}
        # with device_arrays: for each (group, block, first element of the batch), the
        # places of the local matrices in the entries of the block, on the device
        self._device_slots : dict    = {}
        # evaluate(traced=True): for each (function, fused_kernels), its traced graph
        self._traced_functions : dict = {}
        # for each ('residual' or 'jacobian', fused_kernels, group number), the traced
        # function of a batch of the group
        self._batch_functions : dict = {}
        self._rows : np.ndarray      = None
        self._cols : np.ndarray      = None
        self._pattern : dict         = None
        # the place of every element entry in the CSR values, made with the pattern
        self._order : tf.Tensor      = None
        self._degree : int           = None
        # the integrals to add: the form on all the elements, then the boundary
        # forms, whose facets are grouped by their place in the element
        self._groups : list          = []
        # functions of U added to the residual, and their derivatives, see add_global_term
        self._global_terms : list    = []
        # entries added to the Jacobian, see set_jacobian_addition; None adds nothing
        self._addition : tf.Tensor   = None
        # the number of patterns built, and that of the pattern of the addition: a new
        # pattern changes the order, and the addition went to other entries with no word
        self._npatterns : int        = 0
        self._addition_pattern : int = 0
        self.__setup_geometry()

    # ---- set-up (host) ------------------------------------------------------
    def __setup_geometry(self):
        first = self._spaces[0]
        for space in self._spaces:
            if space.Domain() is not first.Domain() or space.elemtype() != first.elemtype():
                raise ValueError('NonlinearAssembler: the fields must share the mesh and the element type')
        elemtype = first.elemtype()
        degree   = self._quad_degree
        if degree is None:
            degree = 2 * max(space.order() for space in self._spaces)
        self._degree  = degree
        pts           = np.asarray(first.Domain().Pts(), dtype=np.float64)
        basis         = _batch_contrabasis_dispatch[elemtype](pts, first.vertices())
        dim           = ELEMENT_DIM[elemtype]
        sdim          = first.space_dim()
        self._contra  = np.stack([basis[name] for name in ('v1', 'v2', 'v3')[:dim]], axis=1)[:, :, :sdim]
        self._meas    = basis['meas'].reshape(-1, 1)
        self._xvert   = pts[first.vertices()][:, :, :sdim]
        self._nelem   = first.vertices().shape[0]
        self._offsets = np.concatenate([[0], np.cumsum([space.size() for space in self._spaces])])
        points, weights = quadrature(elemtype, degree)
        self._groups.append(self.__new_group(self._Form, np.arange(self._nelem), points, self._meas * weights))

    def __new_group(self, form: AbstractForm, elements: np.ndarray, points: np.ndarray,
                    wdx: np.ndarray, extra: dict = None) -> dict:
        """ everything needed to integrate form on the given elements, all of them
            with the same quadrature points """
        elemtype = self._spaces[0].elemtype()
        data     = self.__element_data(form, elements)
        # the names of the data of the form, before those of the facets join them (a
        # second call of element_data gave them)
        keys     = list(data.keys())
        data.update({} if extra is None else extra)
        shapes = [shape_functions(elemtype, space.order(), points) for space in self._spaces]
        real   = lambda value: tf.constant(value, dtype=self._dtype)
        # one row per element: on the host, see the memory note of the class
        host   = lambda value: np.asarray(value, dtype=self._dtype.as_numpy_dtype)
        return({'form':     form,
                'elements': elements,
                # the names of the data of the form (data also holds those of the facets)
                'form_keys': keys,
                'shapes':   [(real(N), real(dN)) for N, dN in shapes],
                'Nvert':    real(shape_functions(elemtype, 1, points)[0]),
                'slots':    {},
                'batch':    self.__batch_size(points.shape[0]),
                'arrays':   {'contra': host(self._contra[elements]), 'wdx': host(wdx), 'xvert': host(self._xvert[elements]),
                             'nodes':  [space.element_nodes()[elements].astype(np.int32) for space in self._spaces],
                             'data':   data}})

    def __element_data(self, form: AbstractForm, elements: np.ndarray) -> dict:
        data = {}
        for name, value in form.element_data().items():
            value = np.asarray(value)
            if value.shape[0] != self._nelem:
                raise ValueError('NonlinearAssembler: element data {} has {} rows for {} elements'.format(
                    name, value.shape[0], self._nelem))
            value      = value[elements]
            data[name] = value.astype(self._dtype.as_numpy_dtype) if np.issubdtype(value.dtype, np.floating) else value
        return(data)

    def update_element_data(self):
        """ update_element_data() reads the element data of the forms again: to call when
            they have changed, e.g. an active tension at a new time """
        # the data of all the groups first: a group that failed left the groups before it
        # with the new data and those after it with the old (the facets of one form are
        # in several groups)
        updates = []
        for g, group in enumerate(self._groups):
            data    = group['arrays']['data']
            new     = self.__element_data(group['form'], group['elements'])
            changed = [name for name, value in new.items()
                       if name not in data or not np.array_equal(data[name], value)]
            # data that the form no longer gives (the interpolation of the tension of a
            # step that was given back) stayed, and was still used
            gone    = [name for name in group['form_keys'] if name not in new]
            updates.append((g, group, new, changed, gone))
        for g, group, new, changed, gone in updates:
            data = group['arrays']['data']
            for name in gone:
                data.pop(name, None)
            group['form_keys'] = list(new.keys())
            data.update(new)
        try:
            for g, group, new, changed, gone in updates:
                data = group['arrays']['data']
                for part, piece in self._device_batches.get(g, []):
                    for name in gone:
                        part['data'].pop(name, None)
                    for name in changed:
                        part['data'][name] = tf.constant(data[name][piece])
        except BaseException:
            # half updated (no memory, an interruption), the copies on the device were
            # never repaired: the host had the new values, and nothing changed again (a
            # residual 25% away). The next assembly cuts the groups again
            self._device_batches = {}
            raise

    def __batch_size(self, nq: int) -> int:
        """ elements per batch, from the memory of the local matrices and of the
            tangent at the nq quadrature points """
        if self._batch is not None:
            return(self._batch)
        dim    = ELEMENT_DIM[self._spaces[0].elemtype()]
        ndofs  = sum(space.element_nodes().shape[1] * space.ncomp() for space in self._spaces)
        ngrad  = dim * sum(space.ncomp() for space in self._spaces)
        # each is held a few times at once: the factors and the partial sums
        nbytes = 4 * self._dtype.size * (ndofs**2 + nq * ngrad**2)
        return(max(1, int(self._batch_mb * 2**20 / nbytes)))

    def add_boundary_form(self, form: AbstractForm, select=None):
        """ add_boundary_form(form,select) adds to the residual and to the Jacobian
            the integral of form on the boundary facets chosen by select (all of
            them by default, see FunctionSpace.facet_nodes). The fields and their
            full gradients are those of the element behind the facet; data also
            holds `normal`, shape (e,J): the outer unit normal of the mesh. """
        space   = self._spaces[0]
        dim     = ELEMENT_DIM[space.elemtype()]
        facets  = space.boundary_facets()
        owner   = space.facet_owner()
        if select is not None:
            owner = owner[np.asarray(select(np.mean(space.coordinates()[facets], axis=1)), dtype=bool)]
        if owner.shape[0] == 0:
            raise ValueError('NonlinearAssembler: no boundary facet selected')
        if dim == 1:
            points, weights = np.zeros((1, 0)), np.ones(1)
        else:
            points, weights = quadrature({2: 'Edges', 3: 'Trias'}[dim], self._degree)
        onfacet = np.hstack([1.0 - np.sum(points, axis=1, keepdims=True), points])
        # the groups of all the facets first: one that failed left the groups before it,
        # with no slots in the pattern (a residual of half the boundary, and twice some
        # facets when it was added again)
        groups  = []
        for opposite in np.unique(owner[:, 1]):
            elements = owner[owner[:, 1] == opposite, 0]
            # barycentric coordinates of the points in the element
            bary     = np.insert(onfacet, opposite, 0.0, axis=1)
            # the gradient of the shape function of the opposite vertex points
            # inwards, with length facet measure / (dim * element measure)
            contra   = self._contra[elements]
            grad     = -np.sum(contra, axis=1) if opposite == 0 else contra[:, opposite - 1]
            length   = np.linalg.norm(grad, axis=1, keepdims=True)
            groups.append(self.__new_group(form, elements, bary[:, 1:],
                                           dim * self._meas[elements] * length * weights,
                                           {'normal': -grad / length}))
        self._groups.extend(groups)
        # the pattern may gain a block
        self._pattern = None

    def add_global_term(self, term, jacobian=None):
        """ add_global_term(term,jacobian) adds term(U), an array of shape (n,1) with n up
            to size(), to the first n rows of the residual: a force that joins the unknowns
            of many elements, e.g. a cavity pressure on the cap of an opening. jacobian(U),
            a scipy sparse matrix (n,n) or None, is its derivative: it is not in the
            pattern of the Jacobian but in extra_jacobian. """
        self._global_terms.append((term, jacobian))

    def extra_jacobian(self, U: tf.Tensor) -> tf.sparse.SparseTensor:
        """ extra_jacobian(U) returns the derivative of the global terms, shape (size,size),
            with the rows and the columns of the fixed unknowns empty; None without one """
        parts = [jacobian(U) for _, jacobian in self._global_terms if jacobian is not None]
        parts = [part for part in parts if part is not None]
        if len(parts) == 0:
            return(None)
        total = sp.csr_matrix((self.size(), self.size()))
        for part in parts:
            part = sp.csr_matrix(part)
            part.resize((self.size(), self.size()))
            total = total + part
        total = total.tocoo()
        if self._fixed is not None:
            # the entries of free rows and columns alone: the product with two diagonal
            # matrices of the size of the problem took 31 times as long, the same values
            keep  = self._free_host[total.row] & self._free_host[total.col]
            total = sp.coo_matrix((total.data[keep], (total.row[keep], total.col[keep])), shape=total.shape)
        total.eliminate_zeros()
        return(tf.sparse.reorder(tf.sparse.SparseTensor(np.stack([total.row, total.col], axis=1).astype(np.int64),
                                                        tf.constant(total.data, dtype=self._dtype), (self.size(), self.size()))))

    def __setup_pattern(self, blocks: list):
        """ for every block: the node pairs, and the one of every element entry;
            then the place of all the entries in one global CSR matrix """
        try:
            self.__build_pattern(blocks)
        except BaseException as err:
            # a pattern half built (an out-of-memory, an interruption) was never built
            # again: the next assembly failed on what it lacked
            self._pattern = None
            print(f"Unexpected {err=}, {type(err)=}")
            raise

    def __build_pattern(self, blocks: list):
        """ the pattern of __setup_pattern """
        self._npatterns += 1
        self._pattern = {}
        rows, cols    = [], []
        start         = 0
        for r, c in self.__missing_diagonals(blocks):
            # zero in the problem; the fixed unknowns of the field need a 1 there
            rows.append(np.arange(self._offsets[r], self._offsets[r + 1]))
            cols.append(rows[-1])
            start += rows[-1].shape[0]
        self._nzeros = start
        for r, c in blocks:
            ar, ac        = self._spaces[r].element_nodes(), self._spaces[c].element_nodes()
            nc            = self._spaces[c].nnodes()
            keys          = (ar[:, :, np.newaxis] * nc + ac[:, np.newaxis, :]).ravel()
            pairs, slot   = np.unique(keys, return_inverse=True)
            cr, cc        = self._spaces[r].ncomp(), self._spaces[c].ncomp()
            I, J          = pairs // nc, pairs % nc
            shape         = (pairs.shape[0], cr, cc)
            rows.append(np.broadcast_to(self._offsets[r] + (I * cr)[:, None, None] + np.arange(cr)[None, :, None], shape).ravel())
            cols.append(np.broadcast_to(self._offsets[c] + (J * cc)[:, None, None] + np.arange(cc)[None, None, :], shape).ravel())
            self._pattern[(r, c)] = {'npairs': pairs.shape[0]}
            slot                  = slot.reshape(ar.shape[0], -1)
            for group in self._groups:
                group['slots'][(r, c)] = slot[group['elements']].astype(np.int32)
        self._device_slots = {}
        rows, cols = np.concatenate(rows), np.concatenate(cols)
        order      = np.argsort(rows * self.size() + cols, kind='stable')
        self._rows, self._cols = rows[order], cols[order]
        self._order   = tf.constant(order, dtype=tf.int32 if order.shape[0] < 2**31 else tf.int64)
        self._indices = np.stack([self._rows, self._cols], axis=1).astype(np.int64)
        self._device_indices = None
        self.__setup_fixed_entries()
        if self._pattern is None:
            # a fixed unknown with no diagonal entry even after __missing_diagonals: a node
            # in no element (the assembly failed later on the missing pattern)
            fixed = np.zeros(self.size(), dtype=bool)
            fixed[self._fixed] = True
            fixed[self._rows[self._rows == self._cols]] = False
            raise ValueError('NonlinearAssembler: the fixed unknowns {} are in no element'.format(np.flatnonzero(fixed)[:10].tolist()))

    def __missing_diagonals(self, blocks: list) -> list:
        """ the fields with a fixed unknown and no block on the diagonal, such as
            the pressure of an incompressible flow """
        out = []
        for f in range(len(self._spaces)):
            inside = np.logical_and(self.fixed_dofs() >= self._offsets[f], self.fixed_dofs() < self._offsets[f + 1])
            if (f, f) not in blocks and np.any(inside):
                out.append((f, f))
        return(out)

    def __setup_fixed_entries(self):
        """ the entries in the row or the column of a fixed unknown are replaced
            by those of the identity """
        if self._rows is None or self._fixed is None:
            return
        fixed   = np.zeros(self.size(), dtype=bool)
        fixed[self._fixed] = True
        keep    = ~np.logical_or(fixed[self._rows], fixed[self._cols])
        unit    = np.logical_and(self._rows == self._cols, fixed[self._rows])
        if np.count_nonzero(unit) != np.count_nonzero(fixed):
            # fixed for the first time in a field without a diagonal block
            self._pattern = None
            return
        # only the replaced entries: two masks of the size of the matrix would
        # take twice its memory for the whole run
        changed             = np.flatnonzero(~keep)
        self._fixed_entries = tf.constant(changed[:, np.newaxis], dtype=self._order.dtype)
        self._fixed_values  = tf.constant(unit[changed], dtype=self._dtype)

    # ---- setters and accessors ----------------------------------------------
    def set_fixed_dofs(self, dofs: np.ndarray):
        """ set_fixed_dofs(dofs) declares the unknowns with an imposed value
            (Dirichlet). Their value is the one already in the vector given to the
            assembler: their residual is 0 and their row and column those of the
            identity, so that a Newton correction leaves them unchanged and a
            symmetric matrix stays symmetric. """
        fixed           = NonlinearAssembler.indices(dofs, self.size(), 'NonlinearAssembler')
        mask            = np.ones((self.size(), 1))
        mask[fixed]     = 0.0
        # the mask before the set: one that failed on the device left the new set with the
        # old mask
        free            = tf.constant(mask, dtype=self._dtype)
        before          = (self._fixed, self._free_mask, self._free_host, self._fixed_entries, self._fixed_values,
                           self._pattern)
        self._fixed     = fixed
        self._free_mask = free
        self._free_host = mask[:, 0] > 0.0
        try:
            self.__setup_fixed_entries()
        except BaseException:
            # the new set with the identity rows of the old one: a Newton correction moved
            # an imposed unknown, with no word
            (self._fixed, self._free_mask, self._free_host, self._fixed_entries, self._fixed_values,
             self._pattern) = before
            raise

    @staticmethod
    def indices(dofs: np.ndarray, size: int, owner: str) -> np.ndarray:
        """ indices(dofs,size,owner) returns the sorted unknowns of dofs, int64, after
            checking that they are indices from 0 to size-1: a mask became the unknowns 0
            and 1, 2.7 became 2, and -1 the last unknown, with no word """
        dofs  = np.atleast_1d(np.asarray(dofs))
        if dofs.size > 0 and not np.issubdtype(dofs.dtype, np.integer):
            raise ValueError('{}: fixed unknowns of type {}; give their indices'.format(owner, dofs.dtype))
        fixed = np.unique(dofs.astype(np.int64))
        if fixed.shape[0] > 0 and (fixed[0] < 0 or fixed[-1] >= size):
            raise ValueError('{}: fixed unknowns from {} to {} for {} unknowns'.format(owner, fixed[0], fixed[-1], size))
        return(fixed)

    def old_states(self) -> list:
        """ old_states() returns the vectors given to set_old_states """
        return(list(self._old))

    def set_old_states(self, states: list):
        """ set_old_states(states) assigns the global vectors that the form
            receives as `old`, e.g. the solution at the previous time step """
        self._old = [tf.cast(tf.convert_to_tensor(state), self._dtype) for state in states]

    def fixed_dofs(self) -> np.ndarray:
        """ fixed_dofs() returns the unknowns with an imposed value """
        return(np.zeros(0, dtype=np.int64) if self._fixed is None else self._fixed)

    def free_mask(self) -> tf.Tensor:
        """ free_mask() returns 1 on the free unknowns and 0 on the imposed ones """
        return(tf.ones((self.size(), 1), dtype=self._dtype) if self._free_mask is None else self._free_mask)

    def Form(self) -> AbstractForm:
        """ Form() returns the pointwise description of the problem """
        return(self._Form)

    def spaces(self) -> list:
        """ spaces() returns the spaces of the fields """
        return(self._spaces)

    def offsets(self) -> np.ndarray:
        """ offsets() returns the first unknown of every field, and the total """
        return(self._offsets)

    def size(self) -> int:
        """ size() returns the number of unknowns of all the fields """
        return(int(self._offsets[-1]))

    def dtype(self) -> tf.DType:
        """ dtype() returns the precision of the assembly """
        return(self._dtype)

    def fused_kernels(self) -> bool:
        """ fused_kernels() returns True when the kernels are compiled by XLA """
        return(self._fused_kernels)

    def set_fused_kernels(self, fused: bool):
        """ set_fused_kernels(fused) chooses XLA kernels with broadcast products (True)
            or traced graphs with the library products (False); each is traced with
            its own form, so the choice can change between two assemblies """
        self._fused_kernels = bool(fused)

    def device_arrays(self) -> bool:
        """ device_arrays() returns True when the element arrays stay on the device """
        return(self._device_arrays)

    def set_device_arrays(self, keep: bool):
        """ set_device_arrays(keep) keeps the element arrays on the device, cut into
            batches at the next assembly (True), or sends each batch when it is
            integrated (False, which frees them) """
        self._device_arrays  = bool(keep)
        self._device_batches = {}
        self._device_slots   = {}

    def pattern(self) -> tuple:
        """ pattern() returns the row and the column of every entry, in CSR order """
        return(self._rows, self._cols)

    # ---- assembly (device) --------------------------------------------------
    def _evaluate(self, U: tf.Tensor, group: dict, nodes: list, grads: list) -> list:
        """ values and gradients of every field of U at the quadrature points """
        fields = []
        for f, space in enumerate(self._spaces):
            local = tf.reshape(U[self._offsets[f]:self._offsets[f + 1]], (-1, space.ncomp()))
            local = tf.gather(local, nodes[f])
            fields.append((contract('qa,eai->eqi', group['shapes'][f][0], local),
                           contract('eqaJ,eai->eqiJ', grads[f], local)))
        return(fields)

    def _batch_terms(self, what: str, group: dict, part: dict, U: tf.Tensor, old: list, params: dict) -> dict:
        """ local vectors or local matrices of a batch of elements """
        shapes = group['shapes']
        wdx    = part['wdx']
        grads  = [contract('qad,edJ->eqaJ', dN, part['contra']) for _, dN in shapes]
        fields = self._evaluate(U, group, part['nodes'], grads)
        before = [self._evaluate(V, group, part['nodes'], grads) for V in old]
        x      = contract('qa,eaJ->eqJ', group['Nvert'], part['xvert'])
        if what == 'residual':
            terms = group['form'].residual(fields, before, x, part['data'], params)
            return({f: local_vector(f0, f1, shapes[f][0], grads[f], wdx) for f, (f0, f1) in terms.items()})
        terms = group['form'].tangent(fields, before, x, part['data'], params)
        return({(r, c): local_matrix(*coef, shapes[r][0], grads[r], shapes[c][0], grads[c], wdx)
                for (r, c), coef in terms.items()})

    def _residual_terms(self, g: int, part: dict, U: tf.Tensor, old: list, params: dict, sums: list) -> list:
        """ sums plus the local vectors of a batch, added at their nodes """
        out = list(sums)
        # run when the function is traced: the kernel holds the form chosen here
        with broadcast_products(self._fused_kernels):
            terms = self._batch_terms('residual', self._groups[g], part, U, old, params)
        for f, local in terms.items():
            out[f] = out[f] + tf.math.unsorted_segment_sum(
                tf.reshape(local, (-1, self._spaces[f].ncomp())), tf.reshape(part['nodes'][f], (-1,)),
                self._spaces[f].nnodes())
        return(out)

    def _jacobian_terms(self, g: int, part: dict, U: tf.Tensor, old: list, params: dict) -> dict:
        """ local matrices of a batch: (e,a,i,b,k) -> one row of values per pair of nodes """
        with broadcast_products(self._fused_kernels):
            terms = self._batch_terms('tangent', self._groups[g], part, U, old, params)
        return({block: tf.reshape(tf.transpose(local, (0, 1, 3, 2, 4)), (-1, local.shape[2] * local.shape[4]))
                for block, local in terms.items()})

    def _batch_function(self, what: str, g: int):
        """ the traced function of a batch of group g: the residual or the local matrices,
            compiled by XLA when the kernels are fused. One function per group: the
            groups differ in their form and their arrays, so one function for all would
            be traced again for each group (and TensorFlow warns of the retracing); a
            group is traced once per batch shape, at its first assembly """
        key = (what, self._fused_kernels, g)
        if key not in self._batch_functions:
            # a partial, not a closure: TensorFlow counts the traces of all the functions
            # with the same code together (the closures of every group would share
            # theirs), and a partial is counted on its own
            terms = self._residual_terms if what == 'residual' else self._jacobian_terms
            self._batch_functions[key] = tf.function(functools.partial(terms, g), reduce_retracing=True,
                                                     jit_compile=self._fused_kernels)
        return(self._batch_functions[key])

    def _residual_batch(self, g: int, part: dict, U: tf.Tensor, old: list, params: dict, sums: list) -> list:
        """ the traced residual of a batch, compiled by XLA when the kernels are fused """
        return(self._batch_function('residual', g)(part, U, old, params, sums))

    def _jacobian_batch(self, g: int, part: dict, U: tf.Tensor, old: list, params: dict) -> dict:
        """ the traced local matrices of a batch, compiled by XLA when the kernels are fused """
        return(self._batch_function('jacobian', g)(part, U, old, params))

    def _batch_slots(self, g: int, block: tuple, piece: slice) -> tf.Tensor:
        """ the places of the local matrices of a batch in the entries of block """
        if not self._device_arrays:
            return(tf.constant(self._groups[g]['slots'][block][piece].ravel()))
        key = (g, block, piece.start)
        if key not in self._device_slots:
            self._device_slots[key] = tf.constant(self._groups[g]['slots'][block][piece].ravel())
        return(self._device_slots[key])

    def _parameters(self) -> list:
        # tensors, so that a new value (a time, a load) does not trace again
        return([{name: tf.constant(value, dtype=self._dtype) for name, value in group['form'].parameters().items()}
                for group in self._groups])

    def _batches(self, groups: list = None):
        """ (group number, arrays of the batch, slice of the group), of the groups given
            (all by default): the arrays of the others are not sent to the device (79% of
            the time of the reactions of a boundary form alone) """
        for g, group in enumerate(self._groups):
            if groups is not None and g not in groups:
                continue
            if self._device_arrays:
                if g not in self._device_batches:
                    self._device_batches[g] = list(self.__cut(group))
                for part, piece in self._device_batches[g]:
                    yield(g, part, piece)
            else:
                for part, piece in self.__cut(group):
                    yield(g, part, piece)

    def __cut(self, group: dict):
        """ (arrays of the batch on the device, slice of the group), for every batch of group """
        count = group['elements'].shape[0]
        for first in range(0, count, group['batch']):
            piece = slice(first, min(first + group['batch'], count))
            yield(tf.nest.map_structure(lambda value: tf.constant(value[piece]), group['arrays']), piece)

    def residual(self, U: tf.Tensor) -> tf.Tensor:
        """ residual(U) returns the residual, shape (size,1), 0 on the fixed unknowns """
        R = self.reactions(U)
        return(R if self._free_mask is None else R * self._free_mask)

    def reactions(self, U: tf.Tensor, forms: list = None) -> tf.Tensor:
        """ reactions(U,forms) returns the residual without the imposed values. At a
            solution it is 0 on the free unknowns, and on the fixed ones it is the force
            that holds them: the sum on a wall is the total force on the body, more
            accurate than the integral of the stress. With forms (boundary forms of
            add_boundary_form), only their part: no domain form and no global term """
        # in the precision of the assembler (float64 values in one of float32 raised)
        U    = tf.cast(tf.convert_to_tensor(U), self._dtype)
        sums = [tf.zeros((space.nnodes(), space.ncomp()), dtype=self._dtype) for space in self._spaces]
        prm  = self._parameters()
        groups = None if forms is None else [g for g, group in enumerate(self._groups) if any(group['form'] is form for form in forms)]
        for g, part, _ in self._batches(groups):
            sums = self._residual_batch(g, part, U, self._old, prm[g], sums)
        R    = tf.concat([tf.reshape(s, (-1, 1)) for s in sums], axis=0)
        if forms is not None:
            return(R)
        for term, _ in self._global_terms:
            extra = tf.reshape(tf.cast(term(U), self._dtype), (-1, 1))
            R     = R + tf.pad(extra, [[0, R.shape[0] - extra.shape[0]], [0, 0]])
        return(R)

    def integrate(self, function, U: tf.Tensor) -> float:
        """ integrate(function,U) returns the integral on the mesh of function(fields),
            shape (e,q), with fields as in AbstractForm """
        U     = tf.cast(tf.convert_to_tensor(U), self._dtype)
        total = 0.0
        for g, part, _ in self._batches([0]):
            group  = self._groups[g]
            grads  = [tf.einsum('qad,edJ->eqaJ', dN, part['contra']) for _, dN in group['shapes']]
            total += float(tf.reduce_sum(part['wdx'] * function(self._evaluate(U, group, part['nodes'], grads))))
        return(total)

    def evaluate(self, function, U: tf.Tensor, traced: bool = False) -> np.ndarray:
        """ evaluate(function,U,traced) returns function(fields,data) at the quadrature
            points of the elements, shape (nelements,npoints,...), with fields and data
            as in AbstractForm. traced (default False) runs function in a traced graph,
            compiled by XLA when the kernels are fused: function must then be made of
            TensorFlow operations, and be the same object at every call, as each new
            object is traced again """
        U   = tf.cast(tf.convert_to_tensor(U), self._dtype)
        out = []
        for g, part, _ in self._batches([0]):
            if traced:
                out.append(self.__traced(function)(part, U).numpy())
                continue
            group = self._groups[g]
            grads = [tf.einsum('qad,edJ->eqaJ', dN, part['contra']) for _, dN in group['shapes']]
            out.append(function(self._evaluate(U, group, part['nodes'], grads), part['data']).numpy())
        return(np.concatenate(out))

    def __traced(self, function):
        """ the traced graph of function on a batch of the elements, see evaluate """
        fused = self._fused_kernels
        if (function, fused) not in self._traced_functions:
            def run(part: dict, U: tf.Tensor) -> tf.Tensor:
                # the eager small products of float64 are slow: 15 times slower than
                # the fused kernel for the fibre stretch of a ventricle
                with broadcast_products(fused):
                    group = self._groups[0]
                    grads = [contract('qad,edJ->eqaJ', dN, part['contra']) for _, dN in group['shapes']]
                    return(function(self._evaluate(U, group, part['nodes'], grads), part['data']))
            self._traced_functions[(function, fused)] = tf.function(run, reduce_retracing=True, jit_compile=fused)
        return(self._traced_functions[(function, fused)])

    def interpolate(self, values: np.ndarray) -> np.ndarray:
        """ interpolate(values) returns a quantity given at the points of the mesh at the
            quadrature points of the elements, shape (nelements,npoints) """
        values = np.asarray(values, dtype=np.float64).reshape(-1)
        return(values[self._spaces[0].vertices()] @ self._groups[0]['Nvert'].numpy().T)

    def _find_blocks(self, U: tf.Tensor) -> list:
        """ the blocks that the forms fill, found on one element of each group """
        blocks = set()
        for group, params in zip(self._groups, self._parameters()):
            part  = tf.nest.map_structure(lambda value: tf.constant(value[:1]), group['arrays'])
            local = self._batch_terms('tangent', group, part, U, self._old, params)
            blocks.update(block for block, value in local.items() if value is not None)
        return(sorted(blocks))

    def jacobian_values(self, U: tf.Tensor) -> tf.Tensor:
        """ jacobian_values(U) returns the entries of the Jacobian in the order of pattern() """
        U = tf.cast(tf.convert_to_tensor(U), self._dtype)
        if self._pattern is None:
            self.__setup_pattern(self._find_blocks(U))
        # variables, to add every batch in place: a sum of tensors needs three
        # times the matrix at each batch
        sums = {(r, c): tf.Variable(tf.zeros((p['npairs'], self._spaces[r].ncomp() * self._spaces[c].ncomp()), dtype=self._dtype))
                for (r, c), p in self._pattern.items()}
        prm  = self._parameters()
        for g, part, piece in self._batches():
            for block, local in self._jacobian_batch(g, part, U, self._old, prm[g]).items():
                sums[block].scatter_add(tf.IndexedSlices(local, self._batch_slots(g, block, piece)))
                del local
        values = tf.concat([tf.zeros((self._nzeros,), dtype=self._dtype)] + [tf.reshape(s, (-1,)) for s in sums.values()], axis=0)
        del sums
        values = tf.gather(values, self._order)
        if self._addition is not None:
            if self._addition_pattern != self._npatterns:
                raise ValueError('NonlinearAssembler: the Jacobian addition was given for another pattern; give it again')
            if self._addition.shape[0] != values.shape[0]:
                raise ValueError('NonlinearAssembler: a Jacobian addition of {} values for {} entries'.format(
                    self._addition.shape[0], values.shape[0]))
            values = values + self._addition
        if self._fixed is not None:
            values = tf.tensor_scatter_nd_update(values, self._fixed_entries, self._fixed_values)
        return(values)

    def stiffness_values(self, U: tf.Tensor) -> tf.Tensor:
        """ stiffness_values(U) returns, in the order of pattern(), the entries of the
            derivative of the residual of the form of the volume alone, at rest (no old
            states: no inertia, no viscous term), in the block of the first field and 0
            elsewhere; the rows and the columns of the fixed unknowns are kept. It is the
            stiffness K(U) of a damping of Rayleigh """
        U = tf.cast(tf.convert_to_tensor(U), self._dtype)
        if self._pattern is None:
            self.__setup_pattern(self._find_blocks(U))
        block = (0, 0)
        sums  = {b: tf.Variable(tf.zeros((p['npairs'], self._spaces[b[0]].ncomp() * self._spaces[b[1]].ncomp()), dtype=self._dtype))
                 for b, p in self._pattern.items()}
        prm   = self._parameters()
        for g, part, piece in self._batches([0]):
            local = self._jacobian_batch(g, part, U, [], prm[g])[block]
            sums[block].scatter_add(tf.IndexedSlices(local, self._batch_slots(g, block, piece)))
            del local
        values = tf.concat([tf.zeros((self._nzeros,), dtype=self._dtype)] + [tf.reshape(s, (-1,)) for s in sums.values()], axis=0)
        del sums
        return(tf.gather(values, self._order))

    def set_jacobian_addition(self, values: tf.Tensor):
        """ set_jacobian_addition(values) adds values, in the order of pattern(), to the
            entries of the Jacobian before the rows and the columns of the fixed unknowns
            are replaced; None (default) adds nothing """
        # one value per entry: a column (n,1) broadcast against the entries to (n,n)
        self._addition = None if values is None else tf.reshape(tf.convert_to_tensor(values, dtype=self._dtype), (-1,))
        self._addition_pattern = self._npatterns

    def matrix(self, values: tf.Tensor) -> CSRSparseMatrix:
        """ matrix(values) returns the sparse matrix with the given entries, in the
            order of pattern() """
        if self._device_indices is None:
            self._device_indices = tf.constant(self._indices)
        return(CSRSparseMatrix(tf.sparse.SparseTensor(self._device_indices, values, (self.size(), self.size()))))

    def jacobian(self, U: tf.Tensor) -> CSRSparseMatrix:
        """ jacobian(U) returns the derivative of the residual as a sparse matrix """
        return(self.matrix(self.jacobian_values(U)))
