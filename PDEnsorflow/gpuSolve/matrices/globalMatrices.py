import numpy as np
from time import time
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import reverse_cuthill_mckee
from gpuSolve.matrices.localMass import localMass
from gpuSolve.matrices.localStiffness import localStiffness


####################################################################################
#############                                                          #############
#############         functions that DO NOT require TensorFlow         #############
#############                                                          #############
####################################################################################

def compute_coo_pattern(connectivity: dict) -> dict:
    """ function compute_coo_pattern(connectivity)
    computes the patterns of a COO matrix from
    the mesh connectivity.
    Input:
        connectivity: the mesh connectivity
    Output (dictionary):
        I: an array of shape nnzero with the row IDs
        J: an array of shape nnzero with the column IDs
        StartIndex: an array of shape npt+1 with the index on
                    I and J that corresponds to the begin of
                    each row. E.g., entries of row k are in
                    the range StartIndex[k]:(StartIndex[k+1]-1)
    Note: this function also provides the CSR pattern, as StartIndex provides
          the starting/ending indices of each row
    """
    npt     = len(connectivity)
    print('Computing sparsity pattern for coo type matrices',flush=True)
    t0 = time()
    # the rows are laid end to end with whole-array operations; the per-entry
    # Python loop this replaces took about 12 s on 3.3 M nodes
    lengths       = np.array([connectivity[jpt].shape[0] for jpt in range(npt)], dtype=np.int64)
    StartIndex    = np.zeros(shape=(npt+1),dtype=np.int64)
    StartIndex[1:] = np.cumsum(lengths)
    I             = np.repeat(np.arange(npt, dtype=np.int64), lengths)
    J             = np.concatenate([connectivity[jpt] for jpt in range(npt)]) if npt > 0 else np.zeros(shape=(0,), dtype=np.int64)
    elapsed = time() - t0
    print('done in {:3.2f} s'.format(elapsed),flush=True)

    return({'I': I.astype(np.int32), 'J': J.astype(np.int32), 'StartIndex':StartIndex.astype(np.int32)})

def compute_reverse_cuthill_mckee_indexing(matrix_pattern : dict, sym_mat : bool=True) -> dict:
    """ function compute_reverse_cuthill_mckee_indexing(matrix_pattern, sym_mat = True)
    computes the reverse_cuthill_mckee indexing to concentrate the entries aroud the diagonal.
    This function evaluates the permutaion and the inverse permutation to map back to the original indexing.
    Permutations are numpy arrays of integers.
    Input:
        matrix_pattern:         the sparsity pattern of the matrix
        sym_mat (default True): a boolean flag that tells if the original matrix is symmetric or not
    Output:
        indexmap:  a dict with direct ('perm') and inverse ('iperm') permutations
    """
    indptr    = matrix_pattern['StartIndex']
    indices   = matrix_pattern['J']
    data      = np.ones(shape = indices.shape,dtype=np.float32)
    npt       = indptr.shape[0] - 1
    A0        = csr_matrix((data, indices, indptr), shape=(npt, npt))
    perm_rcm  = reverse_cuthill_mckee(A0,symmetric_mode=sym_mat).astype(np.int32)
    # one scatter: the loop took 0.53 s on 3M nodes (0.02 s), the same integers
    iperm_rcm = np.zeros(shape=npt,dtype=np.int32)
    iperm_rcm[perm_rcm] = np.arange(npt, dtype=np.int32)
    return({'perm': perm_rcm, 'iperm': iperm_rcm })


# Vectorized contravariant basis computation for all elements
# of a given type at once. Replaces per-element calls to
# element_contravariant_basis with batch numpy operations.
# Returns arrays of shape (nElems, 3) for basis vectors and (nElems,1) for measures.

def _batch_contravariant_basis_Edges(Pts, Elems_noids):
    """Vectorized contravariant basis for all edge elements."""
    V0 = Pts[Elems_noids[:, 0], :]  # (nElems, 3)
    V1 = Pts[Elems_noids[:, 1], :]  # (nElems, 3)
    v10 = V1 - V0                    # (nElems, 3)
    E_len = np.linalg.norm(v10, axis=1, keepdims=True)  # (nElems, 1)
    # Build covariant basis and invert for each element
    nElems = Elems_noids.shape[0]
    v1c = np.zeros((nElems, 3), dtype=np.float64)
    v2c = np.zeros((nElems, 3), dtype=np.float64)
    v3c = np.zeros((nElems, 3), dtype=np.float64)
    for e in range(nElems):
        u, s, v = np.linalg.svd(v10[e, :, np.newaxis])
        v20 = u[:, 1]
        v30 = u[:, 2]
        covbT = np.zeros((3, 3), dtype=np.float64)
        covbT[0, :] = v10[e, :]
        covbT[1, :] = v20
        covbT[2, :] = v30
        contrb = np.linalg.inv(covbT)
        v1c[e, :] = contrb[:, 0]
        v2c[e, :] = contrb[:, 1]
        v3c[e, :] = contrb[:, 2]
    return {'v1': v1c, 'v2': v2c, 'v3': v3c, 'meas': E_len}


def _batch_contravariant_basis_Trias(Pts, Elems_noids):
    """Vectorized contravariant basis for all triangular elements."""
    V0 = Pts[Elems_noids[:, 0], :]  # (nElems, 3)
    V1 = Pts[Elems_noids[:, 1], :]  # (nElems, 3)
    V2 = Pts[Elems_noids[:, 2], :]  # (nElems, 3)
    v10 = V1 - V0                    # (nElems, 3)
    v20 = V2 - V0                    # (nElems, 3)
    # Normal vector
    N12 = np.cross(v10, v20)         # (nElems, 3)
    area = np.linalg.norm(N12, axis=1, keepdims=True)  # (nElems, 1)
    v12 = N12 / area                 # (nElems, 3)
    # Covariant basis: rows are v10, v20, v12 for each element
    covbT = np.stack([v10, v20, v12], axis=1)  # (nElems, 3, 3)
    # Contravariant basis: batch matrix inverse
    contrb = np.linalg.inv(covbT)    # (nElems, 3, 3)
    v1c = contrb[:, :, 0]            # (nElems, 3)
    v2c = contrb[:, :, 1]            # (nElems, 3)
    v3c = contrb[:, :, 2]            # (nElems, 3)
    T_area = 0.5 * area              # (nElems, 1)
    return {'v1': v1c, 'v2': v2c, 'v3': v3c, 'meas': T_area}


def _batch_contravariant_basis_Tetras(Pts, Elems_noids):
    """Vectorized contravariant basis for all tetrahedral elements."""
    V0 = Pts[Elems_noids[:, 0], :]  # (nElems, 3)
    V1 = Pts[Elems_noids[:, 1], :]  # (nElems, 3)
    V2 = Pts[Elems_noids[:, 2], :]  # (nElems, 3)
    V3 = Pts[Elems_noids[:, 3], :]  # (nElems, 3)
    v10 = V1 - V0
    v20 = V2 - V0
    v30 = V3 - V0
    vprod = np.cross(v10, v20)
    # Volume = |det(v10, v20, v30)| / 6
    T_vol = np.abs(np.sum(vprod * v30, axis=1, keepdims=True)) / 6.0  # (nElems, 1)
    covbT = np.stack([v10, v20, v30], axis=1)  # (nElems, 3, 3)
    contrb = np.linalg.inv(covbT)              # (nElems, 3, 3)
    v1c = contrb[:, :, 0]
    v2c = contrb[:, :, 1]
    v3c = contrb[:, :, 2]
    return {'v1': v1c, 'v2': v2c, 'v3': v3c, 'meas': T_vol}


# Dispatch table for vectorized contravariant basis functions.
# Element types not listed here will fall back to per-element computation.
_batch_contrabasis_dispatch = {
    'Edges': _batch_contravariant_basis_Edges,
    'Trias': _batch_contravariant_basis_Trias,
    'Tetras': _batch_contravariant_basis_Tetras,
}


# Vectorized local mass matrix computation for all elements of one type.
# Produces (nElems, nV, nV) mass matrices from element measures.
# Template matrices match the original localMass functions exactly.
_mass_templates = {
    'Edges': {
        'nV': 2,
        'scale': 1.0,
        'template': np.array([[1.0/3.0, 1.0/6.0],
                              [1.0/6.0, 1.0/3.0]])
    },
    'Trias': {
        'nV': 3,
        'scale': 2.0,
        'template': np.array([[1.0/12.0, 1.0/24.0, 1.0/24.0],
                              [1.0/24.0, 1.0/12.0, 1.0/24.0],
                              [1.0/24.0, 1.0/24.0, 1.0/12.0]])
    },
    'Tetras': {
        'nV': 4,
        'scale': 6.0,
        'template': np.array([[1.0/60.0, 1.0/120.0, 1.0/120.0, 1.0/120.0],
                              [1.0/120.0, 1.0/60.0, 1.0/120.0, 1.0/120.0],
                              [1.0/120.0, 1.0/120.0, 1.0/60.0, 1.0/120.0],
                              [1.0/120.0, 1.0/120.0, 1.0/120.0, 1.0/60.0]])
    },
}

# Local gradient templates for stiffness computation.
# These match the localgrad arrays in localStiffness.py.
_stiffness_localgrad = {
    'Edges': np.array([[-1.0, 1.0]]),                                         # (1, 2)
    'Trias': np.array([[-1.0, 1.0, 0.0], [-1.0, 0.0, 1.0]]),                # (2, 3)
    'Tetras': np.array([[-1.0, 1.0, 0.0, 0.0],
                        [-1.0, 0.0, 1.0, 0.0],
                        [-1.0, 0.0, 0.0, 1.0]]),                              # (3, 4)
}

# Number of contravariant basis vectors used for stiffness per element type
_stiffness_nbasis = {
    'Edges': 1,
    'Trias': 2,
    'Tetras': 3,
}


def _batch_local_mass_vectorized(elemtype, measures, weights = None):
    """Vectorized local mass matrix computation.
    Input:
        elemtype: element type string
        measures: (nElems, 1) array of element measures
        weights:  (nElems,) coefficients of the mass integral, or None for 1.0
    Output:
        (nElems, nV, nV) array of local mass matrices
    """
    tpl   = _mass_templates[elemtype]
    lmass = tpl['scale'] * measures[:, :, np.newaxis] * tpl['template'][np.newaxis, :, :]
    if weights is None:
        return lmass
    # a coefficient that is constant on the element is a factor on its local
    # matrix, so it scales the batch; the measures already carry the geometry
    return weights[:, np.newaxis, np.newaxis] * lmass


# Vectorized coefficient of the mass integral for all elements.
# The monodomain case is beta/beta_ref (see physics.diffusion_tensor), which is
# region-based like the conductivities, so it is gathered the same way.
def _mass_weight_of_each_element(function, elemtype, nElems, domain, matprops):
    """ _mass_weight_of_each_element(function, elemtype, nElems, domain, matprops) returns
        (weights, success): the coefficients the function gives, None meaning 1.0 (None
        for all when it gives none), or success False when one is not a scalar """
    weights = np.ones(nElems, dtype=np.float64)
    given   = False
    for iElem in range(nElems):
        value = function(elemtype, iElem, domain, matprops)
        if value is None:
            continue
        if np.ndim(value) != 0:
            return None, False
        weights[iElem] = float(value)
        given          = True
    return (weights if given else None), True


def _gathers(matprops, pname: str, elemtype: str, Elements: np.ndarray, strict: bool = False) -> bool:
    """ True when MaterialProperties.element_array gives the values of the property
        pname that the per-element functions compute with: a property per region, and a
        uniform or per-element one of float64 or integer values. Those of float32 the
        per-element functions use in float32 (2e-7 away from the float64 of the array).
        strict applies the check of the values to a property per region too: with the
        others in the batch it was computed in float64 (2e-8 away) where it ran per
        element before """
    ptype = matprops.element_property_type(pname)
    if ptype == 'region' and not strict:
        return(True)
    if ptype not in ('region', 'uniform', 'elem') or Elements.shape[0] == 0:
        return(False)

    def plain(value) -> bool:
        return(isinstance(value, (float, int, np.integer)) and not isinstance(value, bool))
    if ptype == 'region':
        # every region of the elements: the first alone let a float32 value of another
        # region through (5.8e-8 away)
        return(all(plain(matprops.ElementProperty(pname, elemtype, 0, int(tag))) for tag in np.unique(Elements[:, -1])))
    if not plain(matprops.ElementProperty(pname, elemtype, 0, Elements[0, -1])):
        return(False)
    if ptype == 'elem':
        # a map of the elements that is not an array (a dictionary) ElementProperty reads
        # and element_array does not (it raised)
        try:
            matprops.element_array(pname, elemtype, Elements[:, -1])
        except (TypeError, ValueError):
            return(False)
        values = matprops.element_property_map(pname)[elemtype]
        if isinstance(values, np.ndarray):
            return(values.dtype == np.float64 or np.issubdtype(values.dtype, np.integer))
        return(all(plain(value) for value in values))
    return(True)


def _try_batch_mass_weight(matr_name, elemtype, Elements, domain, matprops):
    """Try to vectorize the mass coefficient. Returns (weights, success).
    Input:
        matr_name: the name of the matrix, used to find its ud_function
        elemtype:  element type string
        Elements:  numpy array of element connectivity (nElems x (nV+1))
        domain:    the domain object
        matprops:  MaterialProperties object
    Output:
        weights: (nElems,) array of coefficients, or None when there is none
        success: True when this path may build the mass matrix, False when the
                 per-element function must be called instead
    """
    # the laws are in gpuSolve.physics, which imports this module
    from gpuSolve.physics.diffusion_tensor import mass_beta_weight, no_mass_property
    # The REGISTERED FUNCTION decides the coefficient, as it does for the stiffness:
    # this path gathers the law of mass_beta_weight, so it stands in for that function
    # alone (and for no_mass_property, and for no function, which give none). Any other
    # function gives the coefficient of every element (asked on the first element only,
    # a function with 7 in a region where beta/beta_ref is 3 got 3, and one with no
    # coefficient in its first region left the whole mass unweighted); the local
    # matrices stay vectorised, as the coefficient is a factor on them (localMass).
    function = matprops.ud_function(matr_name)
    if function is None or function is no_mass_property:
        return None, True
    if Elements.shape[0] == 0:
        return None, True
    if function is not mass_beta_weight:
        return _mass_weight_of_each_element(function, elemtype, Elements.shape[0], domain, matprops)
    if matprops.element_property_type('beta_ref') is None:
        # mass_beta_weight gives no coefficient without the reference
        return None, True
    if matprops.element_property_type('beta') is None:
        # the function says what is missing
        return None, False
    # a property of another type is left to the per-element function, so that both
    # paths apply the coefficient identically rather than this one quietly ignoring it
    if not _gathers(matprops, 'beta', elemtype, Elements):
        return None, False
    if matprops.element_property_type('beta_ref') != 'uniform':
        return None, False
    if matprops.element_property_type('beta') != 'region' and not _gathers(matprops, 'beta_ref', elemtype, Elements):
        # mass_beta_weight divides by a float32 beta_ref in float32 (4e-9 away)
        return None, False
    beta_ref  = float(matprops.ElementProperty('beta_ref', elemtype, 0, None))
    if beta_ref <= 0.0:
        raise ValueError('beta_ref must be positive, got {}'.format(beta_ref))
    weights   = matprops.element_array('beta', elemtype, Elements[:, -1]) / beta_ref
    if np.any(weights <= 0.0):
        raise ValueError('beta must be positive, got {} in the region map'.format(
            float(np.min(weights)) * beta_ref))
    return weights, True


def _batch_local_stiffness_vectorized(elemtype, contrabasis, measures, Sigma_batch):
    """Vectorized local stiffness matrix computation.
    Input:
        elemtype:     element type string
        contrabasis:  dict with 'v1', 'v2', 'v3' arrays of shape (nElems, 3)
        measures:     (nElems, 1) array of element measures
        Sigma_batch:  (nElems, 3, 3) array of diffusion tensors
    Output:
        (nElems, nV, nV) array of local stiffness matrices
    """
    nbas     = _stiffness_nbasis[elemtype]
    localgrad = _stiffness_localgrad[elemtype]     # (nbas, nV)
    # Build contravariant basis matrix: (nElems, 3, nbas)
    basis_keys = ['v1', 'v2', 'v3'][:nbas]
    contra_bas = np.stack([contrabasis[k] for k in basis_keys], axis=2)  # (nElems, 3, nbas)
    # grad = contra_bas @ localgrad  → (nElems, 3, nV)
    grad = np.einsum('eij,jk->eik', contra_bas, localgrad)
    # flux = Sigma_batch @ grad  → (nElems, 3, nV)
    flux = np.einsum('eij,ejk->eik', Sigma_batch, grad)
    # lstiff = measures * grad^T @ flux → (nElems, nV, nV)
    lstiff = measures[:, :, np.newaxis] * np.einsum('eji,ejk->eik', grad, flux)
    return lstiff


# Vectorized Sigma (diffusion tensor) pre-computation for all elements.
# Bypasses the per-element execute_ud_func call when material properties follow
# the standard region-based pattern with sigma_l, sigma_t and fibre directions:
#   Sigma = sigma_t * I + (sigma_l - sigma_t) * fib ⊗ fib
# when the registered function is conductivity_tensor, the law it computes.
# Falls back to per-element computation when this pattern does not apply.
def _try_batch_sigma(matr_name, elemtype, Elements, domain, matprops):
    """Try to vectorize Sigma computation. Returns (Sigma_batch, success).
    Input:
        matr_name:  the name of the matrix (used to find the ud_function)
        elemtype:   element type string
        Elements:   numpy array of element connectivity (nElems x (nV+1))
        domain:     the domain object
        matprops:   MaterialProperties object
    Output:
        Sigma_batch: (nElems, 3, 3) array of diffusion tensors, or None
        success:     True if vectorized, False if fallback needed
    """
    # the tensor is a law of the monodomain: it lives with the per-element one, and is
    # imported here, at assembly, because gpuSolve.physics imports this module
    from gpuSolve.physics.diffusion_tensor import conductivity_tensor, conductivity_tensors
    # The REGISTERED FUNCTION decides the tensor: the properties sigma_l and sigma_t do
    # not say that it is the transversely isotropic law. This path computes the law of
    # conductivity_tensor, so it stands in for that function alone; any other one is
    # called on every element. An orthotropic function was replaced without a word (a
    # stiffness 0.235 away, relative to its largest entry), and so was, after a check
    # on three elements, a function different only in a region they were not in (0.95)
    if matprops.ud_function(matr_name) is not conductivity_tensor:
        return None, False
    nElems = Elements.shape[0]
    if nElems == 0:
        return np.zeros((0, 3, 3), dtype=np.float64), True
    # Check if the standard sigma_l, sigma_t properties exist
    prop_names = matprops.element_property_names()
    if prop_names is None or 'sigma_l' not in prop_names or 'sigma_t' not in prop_names:
        return None, False
    # Check if fibre data is available
    fibs = domain.Fibres()
    if fibs is None:
        return None, False
    # element_array gives the values of ElementProperty, element by element, for the
    # three types: a uniform or per-element conductivity called the function on every
    # element (1.73 s against 0.49 s on 162k tetrahedra, the same matrix to the bit)
    mixed = any(matprops.element_property_type(name) not in (None, 'region') for name in ('sigma_l', 'sigma_t', 'beta'))
    if not _gathers(matprops, 'sigma_l', elemtype, Elements, mixed) or not _gathers(matprops, 'sigma_t', elemtype, Elements, mixed):
        return None, False
    # The membrane surface-to-volume ratio beta divides the conductivity (see
    # gpuSolve.physics.diffusion_tensor for the derivation). It is optional, so
    # a caller that never registers it gets the bare conductivity and the same
    # numbers as before. A beta of another type is left to the per-element
    # function, so that both paths apply it identically rather than this one
    # quietly ignoring it.
    with_beta = False
    beta_ref  = None
    if 'beta' in prop_names:
        if not _gathers(matprops, 'beta', elemtype, Elements, mixed):
            return None, False
        with_beta = True
        # beta_ref, when it is registered, is the ONLY thing the conductivity is
        # divided by: the rest of beta weights the mass integral instead (see
        # _try_batch_mass_weight). Dividing by the element's own beta here as
        # well would count beta twice, on both sides of the equation.
        if 'beta_ref' in prop_names:
            if matprops.element_property_type('beta_ref') != 'uniform':
                return None, False
            if not _gathers(matprops, 'beta_ref', elemtype, Elements) and any(
                    matprops.element_property_type(name) != 'region' for name in ('sigma_l', 'sigma_t', 'beta')):
                # the per-element function divides by a float32 beta_ref in float32
                return None, False
            beta_ref = float(matprops.ElementProperty('beta_ref', elemtype, 0, None))
            if beta_ref <= 0.0:
                raise ValueError('beta_ref must be positive, got {}'.format(beta_ref))

    # Vectorized: gather region IDs and fibre directions for all elements
    regionIDs = Elements[:, -1]                                # (nElems,)
    fib_batch = fibs[:nElems, :]                               # (nElems, 3)
    sigma_l_arr = matprops.element_array('sigma_l', elemtype, regionIDs)   # (nElems,)
    sigma_t_arr = matprops.element_array('sigma_t', elemtype, regionIDs)   # (nElems,)
    if with_beta:
        if beta_ref is not None:
            divisor = beta_ref
        else:
            divisor = matprops.element_array('beta', elemtype, regionIDs)
            if np.any(divisor <= 0.0):
                raise ValueError('beta must be positive, got {} in the region map'.format(
                    float(np.min(divisor))))
        sigma_l_arr = sigma_l_arr / divisor
        sigma_t_arr = sigma_t_arr / divisor
    if all(matprops.element_property_type(name) == 'region' for name in prop_names if name in ('sigma_l', 'sigma_t', 'beta')):
        return conductivity_tensors(sigma_l_arr, sigma_t_arr, fib_batch), True
    # a uniform or per-element property came to the batch from the per-element function:
    # its tensor in the order of operations of conductivity_tensor gives the same
    # matrices to the bit (that of conductivity_tensors is 3e-14 away)
    fib_batch = np.asarray(fib_batch, dtype=np.float64)[:, :3]
    Sigma     = sigma_t_arr[:, np.newaxis, np.newaxis] * np.eye(3, dtype=np.float64)[np.newaxis, :, :]
    return Sigma + ((sigma_l_arr - sigma_t_arr)[:, np.newaxis, np.newaxis] * fib_batch[:, :, np.newaxis]) * fib_batch[:, np.newaxis, :], True


# Batched local matrix computation for all elements of one type.
# Uses vectorized numpy operations for known element types (Edges, Trias, Tetras)
# with the standard localMass/localStiffness functions.
# Falls back to per-element computation for unknown types or custom local functions,
# allowing future support for non-linear elements.
def _batch_local_matrices(elemtype, Elements, domain, local_matrices_dict, matprops):
    """Compute all local matrices for all elements of a given type.
    Input:
        elemtype:            the element type string (e.g. 'Trias', 'Tetras', 'Edges')
        Elements:            numpy array of element connectivity (nElems x (nV+1))
        domain:              the domain object
        local_matrices_dict: dict of {name: local_matrix_function}
        matprops:            MaterialProperties object
    Output:
        batch_lmat: dict of {name: numpy array of shape (nElems, nV, nV)}
        Elems_noids: numpy array of shape (nElems, nV) with node IDs (no region ID)
    """
    nElems = Elements.shape[0]
    nV     = Elements.shape[1] - 1   # last column is region ID
    Elems_noids = Elements[:, :-1]   # (nElems, nV)

    batch_lmat = {}
    remaining  = dict(local_matrices_dict)

    # Try vectorized path for known element types and standard local functions.
    if elemtype in _batch_contrabasis_dispatch:
        contrabasis = _batch_contrabasis_dispatch[elemtype](domain.Pts(), Elems_noids)
        measures    = contrabasis['meas']  # (nElems, 1) or (nElems,)
        if measures.ndim == 1:
            measures = measures[:, np.newaxis]

        # Vectorized mass matrix
        for matr_name in list(remaining.keys()):
            if remaining[matr_name] is localMass and elemtype in _mass_templates:
                weights, weights_ok = _try_batch_mass_weight(
                    matr_name, elemtype, Elements, domain, matprops)
                if weights_ok:
                    batch_lmat[matr_name] = _batch_local_mass_vectorized(
                        elemtype, measures, weights)
                    del remaining[matr_name]

        # Vectorized stiffness matrix
        for matr_name in list(remaining.keys()):
            if remaining[matr_name] is localStiffness and elemtype in _stiffness_localgrad:
                # Try fully vectorized Sigma computation first.
                # Falls back to per-element loop if properties are not region-based.
                Sigma_batch, sigma_ok = _try_batch_sigma(
                    matr_name, elemtype, Elements, domain, matprops)
                if not sigma_ok:
                    # Pre-compute all Sigma tensors per-element (fallback)
                    Sigma_batch = np.zeros((nElems, 3, 3), dtype=np.float64)
                    for iElem in range(nElems):
                        local_props = matprops.execute_ud_func(matr_name, elemtype, iElem, domain, matprops)
                        if local_props is None:
                            Sigma_batch[iElem, :, :] = np.identity(3)
                        else:
                            Sigma_batch[iElem, :, :] = local_props
                batch_lmat[matr_name] = _batch_local_stiffness_vectorized(
                    elemtype, contrabasis, measures, Sigma_batch)
                del remaining[matr_name]

    # Fallback: per-element computation for remaining (custom) local matrix functions.
    # This path supports future non-linear elements and user-defined local matrices.
    if remaining:
        for matr_name in remaining.keys():
            batch_lmat[matr_name] = np.zeros(shape=(nElems, nV, nV), dtype=np.float64)
        for iElem in range(nElems):
            elemData = domain.element_contravariant_basis(elemtype, iElem)
            for matr_name, lmateval in remaining.items():
                local_props = matprops.execute_ud_func(matr_name, elemtype, iElem, domain, matprops)
                batch_lmat[matr_name][iElem, :, :] = lmateval(elemtype, elemData, local_props)

    return batch_lmat, Elems_noids


def _scatter_positions(connectivity: dict, k0: np.ndarray, elements: np.ndarray) -> np.ndarray:
    """ _scatter_positions(connectivity,k0,elements) returns the position in the COO
        entries of each pair of nodes of each element, shape (nV,nV,nElems): k0[i] plus
        the place of j in the sorted connectivity of i. One search over the keys
        i*npt + j of all the rows gives the same integers as a search in each row: a
        loop over the elements, one search per entry, took 1.6 s of 1.7 s of the
        assembly of 48k tetrahedra. The sums that follow are unchanged, so the matrices
        are the same to the bit. """
    npt     = len(connectivity)
    lengths = np.array([connectivity[jpt].shape[0] for jpt in range(npt)], dtype=np.int64)
    start   = np.concatenate([[0], np.cumsum(lengths)]).astype(np.int64)
    rows    = np.repeat(np.arange(npt, dtype=np.int64), lengths)
    cols    = np.concatenate([np.asarray(connectivity[jpt], dtype=np.int64) for jpt in range(npt)]) if npt > 0 else np.zeros(0, dtype=np.int64)
    keys    = rows * npt + cols
    E       = np.asarray(elements, dtype=np.int64).T
    k0      = np.asarray(k0, dtype=np.int64)
    out     = np.empty((E.shape[0], E.shape[0], E.shape[1]), dtype=np.int64)
    # one row of the element matrix at a time: all of them at once held 3.5 times the
    # output in temporaries. The place in the row of i is the one the search in that
    # row gave
    # The search goes through the keys in order: with the needles in the order of the
    # elements it took 8.0 s on 1.3M tetrahedra, sorted 3.8 s, the same integers
    for i in range(E.shape[0]):
        needles        = (E[i] * npt + E).reshape(-1)
        order          = np.argsort(needles, kind='stable')
        found          = np.empty_like(needles)
        found[order]   = np.searchsorted(keys, needles[order])
        out[i]         = k0[E[i]] + found.reshape(E.shape) - start[E[i]]
    return(out)


def assemble_vectmat_dict(local_matrices_dict,matrix_pattern,domain,matprops,connectivity: dict = None) -> dict[np.ndarray]:
    """ function assemble_vectmat_dict(local_matrices_dict,matrix_pattern,domain,matprops,connectivity=None)
    Given a python dict of functions to compute local matrices, this function computes all the
    vectors of the entries of the global sparse matrices using the domain connectivity and the matrix pattern.
    Input:
        local_matrices_dict: a python dict of functions to compute the local matrices
        matrix_pattern:      the sparsity pattern of the matrix
        domain:              the domain object
        matprops:            a MaterialProperties object that implements functions to provide local properties
        connectivity:        the domain connectivity (if None, it is computed and kept in memory)
    Output:
        VM:  a python dict with the numpy tensors of entries.
    """
    npt = domain.Pts().shape[0]
    k0  = matrix_pattern['StartIndex']
    VM  = {}
    print('Assembly the following sparse matrices:'.format(len(local_matrices_dict.keys())),flush=True)
    for matr_name in local_matrices_dict.keys():
        print('{}'.format(matr_name),flush=True)
        VM[matr_name]  = np.zeros(shape=matrix_pattern['I'].shape)
    if connectivity is None:
        connectivity = domain.mesh_connectivity(True)
    t0 = time()
    for elemtype, Elements in domain.Elems().items():
        batch_lmat, Elems_noids = _batch_local_matrices(
            elemtype, Elements, domain, local_matrices_dict, matprops)
        nElems = Elems_noids.shape[0]
        nV     = Elems_noids.shape[1]
        scatter_indices = _scatter_positions(connectivity, k0, Elems_noids)

        for matr_name in local_matrices_dict.keys():
            lmat_batch = batch_lmat[matr_name]   # (nElems, nV, nV)
            for iEntry in range(nV):
                for jEntry in range(nV):
                    idx = scatter_indices[iEntry, jEntry, :]   # (nElems,)
                    vals = lmat_batch[:, iEntry, jEntry]        # (nElems,)
                    np.add.at(VM[matr_name], idx, vals)

    elapsed = time() - t0
    print('done in {:3.2f} s'.format(elapsed),flush=True)
    return(VM)


####################################################################################
#############                                                          #############
#############            functions that REQUIRE TensorFlow             #############
#############                                                          #############
####################################################################################
import tensorflow as tf
# global matrices are now returned as CSRSparseMatrix wrappers
# (cuSPARSE-backed). Per-iteration SpMV inside the solvers goes through
# tf.raw_ops.SparseMatrixMatMul, which is ~1.6x/2.2x faster than
# tf.sparse.sparse_dense_matmul on the coarse/fine meshes in
# Tests/DEVTESTS/ConjugateGradients. csr_axpby is the CSR-native replacement
# for `tf.sparse.add(a, tf.sparse.map_values(tf.multiply, b, scalar))`.
from tensorflow.python.ops.linalg.sparse.sparse_csr_matrix_ops import CSRSparseMatrix


def _wrap_sparse_tensor_as_csr(sp: tf.sparse.SparseTensor) -> CSRSparseMatrix:
    """Reorder (required: unordered COO produces a broken CSR on GPU) and wrap
    a SparseTensor as a CSRSparseMatrix whose handle_data is set so the
    variant tensor survives @tf.function boundaries."""
    sp = tf.sparse.reorder(sp)
    return CSRSparseMatrix(sp)


# tf.raw_ops.SparseMatrixAdd is registered for GPU only; on a CPU-only
# TensorFlow build the op has no kernel and raises NotFoundError. csr_axpby
# therefore probes the op once and, when it is unavailable, falls back to an
# equivalent COO add (same result). The probe outcome is cached (tri-state:
# None = not yet probed) so the per-call dispatch stays a boolean lookup even
# when csr_axpby runs in a hot loop -- e.g. re-assembling the system matrix
# once per Newton iteration in a nonlinear solve.
_CSR_NATIVE_ADD = None


def _csr_native_add_available() -> bool:
    """True if tf.raw_ops.SparseMatrixAdd has a usable kernel on this build /
    device (GPU-only op; absent on CPU-only TensorFlow). Probed once and cached
    so the dispatch does not repeat a device query or exception per call."""
    global _CSR_NATIVE_ADD
    if _CSR_NATIVE_ADD is None:
        probe = CSRSparseMatrix(tf.sparse.SparseTensor([[0, 0]], tf.constant([1.0]), [1, 1]))._matrix
        try:
            tf.raw_ops.SparseMatrixAdd(a=probe, b=probe, alpha=tf.constant(1.0), beta=tf.constant(1.0))
            _CSR_NATIVE_ADD = True
        except tf.errors.NotFoundError:
            _CSR_NATIVE_ADD = False
    return _CSR_NATIVE_ADD


def csr_axpby(A: CSRSparseMatrix, alpha, B: CSRSparseMatrix = None, beta=None) -> CSRSparseMatrix:
    """Compute alpha*A + beta*B (or alpha*A if B is None) as a CSRSparseMatrix.
    Replaces `tf.sparse.add(a, tf.sparse.map_values(tf.multiply, b, s))` for
    CSR matrices. The two-matrix case uses the native (cuSPARSE-backed)
    tf.raw_ops.SparseMatrixAdd on GPU; on CPU-only builds, where that op has no
    kernel, it falls back to an equivalent COO add (see
    _csr_native_add_available). The fast GPU path is unchanged.
    """
    dtype = A.dtype
    a_alpha = tf.constant(alpha, dtype=dtype)
    if B is None:
        # alpha*A via SparseMatrixAdd with a zero matrix is overkill; instead
        # rebuild via SparseTensor scaling (one-time cost at assembly).
        sp = A.to_sparse_tensor()
        sp = tf.sparse.SparseTensor(sp.indices, sp.values * a_alpha, sp.dense_shape)
        return _wrap_sparse_tensor_as_csr(sp)
    b_beta  = tf.constant(beta,  dtype=dtype)
    if _csr_native_add_available():
        result_variant = tf.raw_ops.SparseMatrixAdd(
            a=A._matrix, b=B._matrix, alpha=a_alpha, beta=b_beta)
        return A._from_matrix(result_variant, handle_data=A._matrix._handle_data)
    # CPU fallback: alpha*A + beta*B via COO. Scale each operand's values, then
    # sum; _wrap_sparse_tensor_as_csr reorders and rewraps the result as CSR.
    sp_a = A.to_sparse_tensor()
    sp_b = B.to_sparse_tensor()
    sp_a = tf.sparse.SparseTensor(sp_a.indices, sp_a.values * a_alpha, sp_a.dense_shape)
    sp_b = tf.sparse.SparseTensor(sp_b.indices, sp_b.values * b_beta,  sp_b.dense_shape)
    return _wrap_sparse_tensor_as_csr(tf.sparse.add(sp_a, sp_b))


def csr_to_sparse_tensor(A: CSRSparseMatrix) -> tf.sparse.SparseTensor:
    """Extract COO indices/values/shape from a CSRSparseMatrix (for callers
    such as JacobiPrecond.build_preconditioner that need the COO form)."""
    return A.to_sparse_tensor()

def assemble_mass_matrix(matrix_pattern : dict,domain,connectivity: dict = None, renumbering: dict = None) -> tf.sparse.SparseTensor:
    """ function assemble_mass_matrix(matrix_pattern,domain,connectivity=None)
    computes the sparse mass matrix using the domain connectivity and the matrix pattern.
    It returs a TensorFlow sparse tensor.
    Input:
        matrix_pattern: the sparsity pattern of the matrix
        domain:         the domain object
        connectivity:   the domain connectivity (if None, it is computed and kept in memory)
        renumbering:    the node renumbering to reduce breadwidth (default = None)
    Output:
        MASS:  a TensorFlow sparse tensor storing the mass matrix.
    """
    npt = domain.Pts().shape[0]
    I   = matrix_pattern['I']
    J   = matrix_pattern['J']
    VM  = np.zeros(shape=I.shape)
    k0  = matrix_pattern['StartIndex']
    print('Assembly sparse mass matrix',flush=True)
    if connectivity is None:
        connectivity = domain.mesh_connectivity(True)
    t0 = time()
    from gpuSolve.entities.materialproperties import MaterialProperties
    dummy_matprops = MaterialProperties()
    # the geometric mass: no_mass_property keeps the vectorised path
    from gpuSolve.physics.diffusion_tensor import no_mass_property
    dummy_matprops.add_ud_function('mass', no_mass_property)
    local_matrices_dict = {'mass': localMass}
    for elemtype, Elements in domain.Elems().items():
        batch_lmat, Elems_noids = _batch_local_matrices(
            elemtype, Elements, domain, local_matrices_dict, dummy_matprops)
        nElems = Elems_noids.shape[0]
        nV     = Elems_noids.shape[1]
        lmat_batch = batch_lmat['mass']   # (nElems, nV, nV)
        positions  = _scatter_positions(connectivity, k0, Elems_noids)
        for iEntry in range(nV):
            for jEntry in range(nV):
                np.add.at(VM, positions[iEntry, jEntry], lmat_batch[:, iEntry, jEntry])

    if renumbering is None:
        indices   = np.hstack([I[:,np.newaxis], J[:,np.newaxis]])
    else:
        iperm   = renumbering['iperm']
        I_rnmb  = iperm[I].astype(I.dtype)
        J_rnmb  = iperm[J].astype(J.dtype)
        indices = np.hstack([I_rnmb[:,np.newaxis], J_rnmb[:,np.newaxis]])
    MASS      = tf.sparse.SparseTensor(indices=indices, values=VM.astype(np.float32), dense_shape=[npt, npt])
    elapsed = time() - t0
    print('done in {:3.2f} s'.format(elapsed),flush=True)
    return _wrap_sparse_tensor_as_csr(MASS)


def assemble_stiffness_matrix(matrix_pattern: dict ,domain,matprops,stif_pname: str = 'Sigma',connectivity : dict =None, renumbering : dict = None) -> tf.sparse.SparseTensor:
    """ function assemble_stiffness_matrix(matrix_pattern,domain,matprops,connectivity=None)
    computes the sparse stiffness matrix using the domain connectivity and the matrix pattern.
    It returs a TensorFlow sparse tensor.
    Input:
        matrix_pattern: the sparsity pattern of the matrix
        domain:         the domain object
        matprops:       a MaterialProperties object that implements functions to provide local properties
        stif_pname:     the name of the function that evaluates the matertial properties
        connectivity:   the domain connectivity (if None, it is computed and kept in memory)
        renumbering:    the node renumbering to reduce breadwidth (default = None)
    Output:
        STIFFNESS:  a TensorFlow sparse tensor storing the mass matrix.
    """
    npt = domain.Pts().shape[0]
    I   = matrix_pattern['I']
    J   = matrix_pattern['J']
    VM  = np.zeros(shape=I.shape)
    k0  = matrix_pattern['StartIndex']
    print('Assembly sparse stiffness matrix',flush=True)
    if connectivity is None:
        connectivity = domain.mesh_connectivity(True)
    t0 = time()
    local_matrices_dict = {stif_pname: localStiffness}
    for elemtype, Elements in domain.Elems().items():
        batch_lmat, Elems_noids = _batch_local_matrices(
            elemtype, Elements, domain, local_matrices_dict, matprops)
        nElems = Elems_noids.shape[0]
        nV     = Elems_noids.shape[1]
        lmat_batch = batch_lmat[stif_pname]   # (nElems, nV, nV)
        positions  = _scatter_positions(connectivity, k0, Elems_noids)
        for iEntry in range(nV):
            for jEntry in range(nV):
                np.add.at(VM, positions[iEntry, jEntry], lmat_batch[:, iEntry, jEntry])

    if renumbering is None:
        indices   = np.hstack([I[:,np.newaxis], J[:,np.newaxis]])
    else:
        iperm   = renumbering['iperm']
        I_rnmb  = iperm[I].astype(I.dtype)
        J_rnmb  = iperm[J].astype(J.dtype)
        indices = np.hstack([I_rnmb[:,np.newaxis], J_rnmb[:,np.newaxis]])
    STIFFNESS = tf.sparse.SparseTensor(indices=indices, values=VM.astype(np.float32), dense_shape=[npt, npt])
    elapsed = time() - t0
    print('done in {:3.2f} s'.format(elapsed),flush=True)
    return _wrap_sparse_tensor_as_csr(STIFFNESS)



def _assemble_global_entries(local_matrices_dict : dict, matrix_pattern: dict, domain, matprops, renumbering : dict = None) -> dict:
    """ function _assemble_global_entries(local_matrices_dict,matrix_pattern,domain,matprops,renumbering)
    assembles on the HOST the global entries of every matrix of
    local_matrices_dict over the sparsity pattern, and returns them as numpy
    arrays in the COO form of the pattern: one (row,col) pair for all the
    matrices, one values array per matrix.
    It is the host half of assemble_matrices_dict(), kept separate because the
    same entries feed two forms: the device matrices that the solver uses and
    the CSR arrays that the matrix cache stores. One assembly, two forms.
    Input:
        local_matrices_dict: a python dict of functions to compute the local matrices
        matrix_pattern:      the sparsity pattern of the matrix
        domain:              the domain object
        matprops:            a MaterialProperties object that implements functions to provide local properties
        renumbering:         the node renumbering to reduce breadwidth (default = None)
    Output (dictionary):
        npt:    the number of points; the matrices are npt x npt
        rows:   int64, the row index of every entry, in pattern order
        cols:   int64, the column index of every entry, in pattern order
        values: a dict {matrix name: float32 array of nnz entries}
    """
    npt = domain.Pts().shape[0]
    print('Assembly the following sparse matrices:'.format(len(local_matrices_dict.keys())),flush=True)
    for matr_name in local_matrices_dict.keys():
        print('{}'.format(matr_name),flush=True)

    t0 = time()
    all_rows = []
    all_cols = []
    all_vals = {name: [] for name in local_matrices_dict.keys()}

    for elemtype, Elements in domain.Elems().items():
        batch_lmat, Elems_noids = _batch_local_matrices(
            elemtype, Elements, domain, local_matrices_dict, matprops)
        nV = Elems_noids.shape[1]

        for iEntry in range(nV):
            for jEntry in range(nV):
                all_rows.append(Elems_noids[:, iEntry])        # (nElems,)
                all_cols.append(Elems_noids[:, jEntry])        # (nElems,)
                for matr_name in local_matrices_dict.keys():
                    all_vals[matr_name].append(
                        batch_lmat[matr_name][:, iEntry, jEntry])  # (nElems,)

    # The element entries are summed into the global entries on the HOST, and
    # only the finished matrices go to the device. There is one element entry
    # per (element, i, j), 16 per tetrahedron, so a mesh of 18 M tetrahedra has
    # about 290 M of them: removing their duplicates on the device (tf.unique)
    # needed a 3.6 GB scratch buffer on top of the entries themselves and did
    # not fit a 12 GB card, whereas the finished matrices have only one entry
    # per node pair of the pattern. The host sum is also DETERMINISTIC: the
    # device segment sum adds with atomics in an order that changes from run to
    # run (on a 63001-node mesh about 1% of the entries differed in their last
    # bits between two identical runs), so the previous assembly was not
    # reproducible to the bit and this one is, on any card.
    # The global entries are the sparsity pattern that is already computed
    # (matrix_pattern). The element entries are first deduplicated with ONE
    # sort (np.unique with its inverse), and only the resulting unique keys,
    # which are sorted, are located in the pattern by a binary search. Searching
    # every element entry directly is far slower: they come in element order,
    # so each lookup lands at a random place of a pattern much larger than the
    # cache (304 s against about 40 s for the sort on 292 M entries). The
    # pattern keys are sorted here rather than assumed sorted, because the
    # column order within a row is the order of the connectivity lists.
    keys = (np.concatenate(all_rows).astype(np.int64) * npt
            + np.concatenate(all_cols).astype(np.int64))
    del all_rows, all_cols
    element_keys, inverse = np.unique(keys, return_inverse=True)
    del keys
    pattern_keys = np.sort(matrix_pattern['I'].astype(np.int64) * npt
                           + matrix_pattern['J'].astype(np.int64))
    slot = np.searchsorted(pattern_keys, element_keys)
    # an entry outside the pattern would otherwise be summed into a neighbour
    # without a word
    if np.any(slot >= pattern_keys.shape[0]) or np.any(pattern_keys[np.minimum(slot, pattern_keys.shape[0] - 1)] != element_keys):
        raise ValueError('assemble_matrices_dict: an element entry is not in the sparsity pattern')
    # the pattern slot of every element entry, in element order
    idx = slot[inverse]
    del inverse, slot, element_keys
    unique_rows = pattern_keys // npt
    unique_cols = pattern_keys % npt
    if renumbering is not None:
        # the pattern is in the original numbering, so only the global entries
        # are renumbered, not every element entry
        iperm       = renumbering['iperm']
        unique_rows = iperm[unique_rows].astype(np.int64)
        unique_cols = iperm[unique_cols].astype(np.int64)

    VALUES = {}
    for matr_name in local_matrices_dict.keys():
        # summed in float32, as the device sum it replaces was, so the values
        # agree with the previous assembly up to the order of the additions
        vals   = np.concatenate(all_vals[matr_name]).astype(np.float32)
        values = np.zeros(shape=(pattern_keys.shape[0],), dtype=np.float32)
        np.add.at(values, idx, vals)
        VALUES[matr_name] = values

    elapsed = time() - t0
    print('done in {:3.2f} s'.format(elapsed),flush=True)
    return({'npt': npt, 'rows': unique_rows, 'cols': unique_cols, 'values': VALUES})


def assemble_matrices_dict(local_matrices_dict : dict ,matrix_pattern: dict,domain,matprops,connectivity : dict = None, renumbering : dict = None) -> dict[tf.sparse.SparseTensor]:
    """ function assemble_matrices_dict(local_matrices_dict,matrix_pattern,domain,matprops,connectivity=None)
    Given a python dict of functions to compute local matrices, this function computes all the
    global the sparse matrices using the domain connectivity and the matrix pattern.
    It returs a dict of TensorFlow sparse tensors.
    Input:
        local_matrices_dict: a python dict of functions to compute the local matrices
        matrix_pattern:      the sparsity pattern of the matrix
        domain:              the domain object
        matprops:            a MaterialProperties object that implements functions to provide local properties
        connectivity:        the domain connectivity (if None, it is computed and kept in memory)
        renumbering:         the node renumbering to reduce breadwidth (default = None)
    Output:
        MATRICES:  a python dict with the TensorFlow sparse tensors storing the matrices.
    """
    entries     = _assemble_global_entries(local_matrices_dict, matrix_pattern, domain,
                                           matprops, renumbering=renumbering)
    npt         = entries['npt']
    indices     = tf.constant(np.stack([entries['rows'], entries['cols']], axis=1), dtype=tf.int64)
    dense_shape = [npt, npt]
    MATRICES = {}
    for matr_name, values in entries['values'].items():
        sp = tf.sparse.SparseTensor(
            indices=indices, values=tf.constant(values, dtype=tf.float32), dense_shape=dense_shape)
        MATRICES[matr_name] = _wrap_sparse_tensor_as_csr(sp)
    return(MATRICES)


def assemble_matrices_csr_arrays(local_matrices_dict : dict, matrix_pattern: dict, domain, matprops, connectivity : dict = None, renumbering : dict = None) -> dict:
    """ function assemble_matrices_csr_arrays(local_matrices_dict,matrix_pattern,domain,matprops,connectivity,renumbering)
    assembles the same matrices as assemble_matrices_dict(), but returns them
    as host CSR arrays instead of device matrices: a row pointer and a column
    array shared by every matrix, and one values array per matrix. This is the
    form a matrix cache file stores, and csr_matrices_from_arrays() turns it
    back into the device matrices.
    Input:  as assemble_matrices_dict()
    Output (dictionary):
        npt:    the number of points; the matrices are npt x npt
        nnz:    the number of stored entries
        indptr: int64, shape (npt+1,), the first entry of each row
        col:    int32, shape (nnz,), the column of every entry
        values: a dict {matrix name: float32 array of nnz entries}
    """
    entries = _assemble_global_entries(local_matrices_dict, matrix_pattern, domain,
                                       matprops, renumbering=renumbering)
    npt     = entries['npt']
    rows    = entries['rows']
    cols    = entries['cols']
    values  = entries['values']
    if renumbering is not None:
        # The pattern is assembled in the original numbering and sorted there,
        # and the renumbering is then applied entry by entry: a permutation of
        # a sorted array is not sorted, so the entries have to be put back into
        # CSR order (by row, then by column). It is done once, here, on the run
        # that writes the cache, so that every run that reads the file gets
        # entries already in the order the CSR form needs and can skip the
        # reordering that _wrap_sparse_tensor_as_csr does on the device.
        # Without renumbering the keys are sorted already and the sort is skipped.
        order  = np.argsort(rows * npt + cols)
        rows   = rows[order]
        cols   = cols[order]
        values = {name: val[order] for name, val in values.items()}
    indptr       = np.zeros(shape=(npt + 1,), dtype=np.int64)
    indptr[1:]   = np.cumsum(np.bincount(rows, minlength=npt))
    return({'npt': npt, 'nnz': int(cols.shape[0]),
            'indptr': indptr, 'col': cols.astype(np.int32), 'values': values})


def csr_matrices_from_arrays(arrays : dict) -> dict[CSRSparseMatrix]:
    """ function csr_matrices_from_arrays(arrays)
    builds the device matrices from the host CSR arrays of
    assemble_matrices_csr_arrays() or of a matrix cache file.
    Input:
        arrays: a dict with npt, indptr, col and values, as described in
                assemble_matrices_csr_arrays()
    Output:
        MATRICES:  a python dict with the CSRSparseMatrix storing the matrices.
    """
    npt         = int(arrays['npt'])
    indptr      = np.asarray(arrays['indptr']).astype(np.int64)
    # the CSRSparseMatrix is built from a SparseTensor, the only public route,
    # so the row pointer is expanded back into one row index per entry
    rows        = np.repeat(np.arange(npt, dtype=np.int64), np.diff(indptr))
    cols        = np.asarray(arrays['col']).astype(np.int64)
    indices     = tf.constant(np.stack([rows, cols], axis=1), dtype=tf.int64)
    dense_shape = [npt, npt]
    MATRICES    = {}
    for matr_name, values in arrays['values'].items():
        sp = tf.sparse.SparseTensor(
            indices=indices, values=tf.constant(np.asarray(values), dtype=tf.float32),
            dense_shape=dense_shape)
        # the entries are in CSR order by construction, so tf.sparse.reorder is
        # not called here: it would sort nnz entries on the device to obtain the
        # order the arrays are already in
        MATRICES[matr_name] = CSRSparseMatrix(sp)
    return(MATRICES)
