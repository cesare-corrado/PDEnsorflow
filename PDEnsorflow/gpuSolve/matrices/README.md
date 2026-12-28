# Matrices

This sub-module of `gpuSolve` defines some local matrices for Finite Elements and functions to assemble global sparse matrices.

* `localMass`
* `localStiffness`
* `globalMatrices`

## localMass

This module implements the functions that compute the local mass matrices; 
the function `localMass(elemtype, elemData,props=None)` takes as a input the type of element and 
the python dict `elemData` containing the contravariant basis and the element measure and
calls one of the following:

* `linear_Edge_local_Mass(elemData,props=None)`: local mass for linear 1D elements
* `linear_triangular_local_Mass(elemData,props=None)`: local mass for linear triangular elements
* `linear_tetrahedral_local_Mass(elemData,props=None)`: local mass for linear tetrahedral elements 

the argument `props=[]` is a dummy argument, used to keep the same signature on local matrices and to
allow extra arguments in the future.


## localStiffness

This module implements the functions that compute the local stiffness matrices; 
the function `localStiffness(elemtype, elemData, Sigma=np.identity(3))` takes as a input the type of element,the python dict `elemData` containing the contravariant basisand the element measure, and the diffusion tensor `Sigma` and calls one of the following:

* `linear_Edge_local_Stiffness(elemData, Sigma=np.identity(3) )`: local stiffness for linear triangular elements
* `linear_triangular_local_Stiffness(elemData, Sigma=np.identity(3) )`: local stiffness for linear triangular elements (diffusion can be anisotropic)
* `linear_tetrahedral_local_Stiffness(elemData, Sigma=np.identity(3) )`: local stiffness for linear tetrahedral elements (diffusion can be anisotropic)

## globalMatrices

This module implements functions to assemble global finite element matrices in sparse format. Sparse formats 
are characterised by a number *nnzero* of non-zero entries proportional to the matrix shape *npt*. 

###  compute_coo_pattern(connectivity)

Given the mesh connectivity (input argument), this function computes three arrays to assemble a sparse matrix in *COO* form: 

* ``I``: an array of shape *nnzero* with the row IDs
* ``J``: an array of shape *nnzero* with the column IDs
* ``StartIndex``: an array of shape *npt+1* with the index on I and J that corresponds to the begin of each row. 

E.g., entries of row k start at index StartIndex[k] and terminate at index StartIndex[k+1]-1.

**Note:** It is also possible to use this function to extract the pattern of a *CSR* matrix, 
as ``StartIndex`` represents ``indptr`` and ``J`` represents ``indices``.

### compute_reverse_cuthill_mckee_indexing(matrix_pattern, sym_mat = True)

Computes the reverse\_cuthill\_mckee indexing to concentrate the entries aroud the diagonal. 
This function evaluates the permutaion and the inverse permutation to map back to the original indexing. 
Permutations are numpy arrays of integers.

* Input:
   * ``matrix_pattern``: the sparsity pattern of the matrix
   * ``sym_mat`` (default True): a boolean flag that tells if the original matrix is symmetric or not
* Output is a dict with:
   * ``'perm'``: direct permutation (from origin to permuted)
   * ``'iperm'``: inverse  permutation (to map back to the original indexes)



### assemble_mass_matrix(matrix_pattern,domain,connectivity=None)

This function computes the sparse mass matrix using the domain connectivity and the matrix pattern. The output is in TensorFlow sparse tensor format. Input arguments are:

* matrix_pattern: the sparsity pattern of the matrix
* domain:         the domain object
* connectivity:   the domain connectivity (if None, it is computed and kept in memory)
* renumbering:    the node renumbering to reduce breadwidth (default = None does not renumber nodes)

### assemble_stiffness_matrix(matrix_pattern,domain,matprops,stif_pname='Sigma',connectivity=None)

This function computes the sparse stiffness matrix using the domain connectivity and the matrix pattern. The output is in TensorFlow sparse tensor format. Input arguments are:

* matrix_pattern: the sparsity pattern of the matrix
* domain:         the domain object
* matprops:       a MaterialProperties object that implements functions to provide local properties 
* stif_pname:     the name of the function that evaluates the matertial properties
* connectivity:   the domain connectivity (if None, it is computed and kept in memory)
* renumbering:    the node renumbering to reduce breadwidth (default = None does not renumber nodes)

### assemble_vectmat_dict(local_matrices_dict,matrix_pattern,domain,matprops,connectivity=None)

Given a python dict of functions to compute local matrices, this function computes all the global the sparse matrices using the domain connectivity and the matrix pattern. The output is a dict with numpy arrays of the entries of each matrix (*coo format*). The places of the entries of the elements are found by one search over the keys of all the rows (`_scatter_positions`, also used by `assemble_mass_matrix` and `assemble_stiffness_matrix`): a loop over the elements took 1.64 s for 48k tetrahedra, 0.14 s now, the same matrices to the bit. Input arguments are:

* local\_matrices\_dict: a python dict of functions to compute the local matrices
* matrix_pattern: the sparsity pattern of the matrix
* domain:         the domain object
* matprops:       a MaterialProperties object that implements functions to provide local properties
* connectivity:   the domain connectivity (if None, it is computed and kept in memory)


### assemble_matrices_dict(local_matrices_dict,matrix_pattern,domain,matprops,connectivity=None)

Given a python dict of functions to compute local matrices, this function computes all the global the sparse matrices using the domain connectivity and the matrix pattern. The output is a dict with elements in TensorFlow sparse tensor format. Input arguments are:

* local\_matrices\_dict: a python dict of functions to compute the local matrices
* matrix_pattern: the sparsity pattern of the matrix
* domain:         the domain object
* matprops:       a MaterialProperties object that implements functions to provide local properties
* connectivity:   the domain connectivity (if None, it is computed and kept in memory)
* renumbering:    the node renumbering to reduce breadwidth (default = None)

The local mass and stiffness matrices of edges, triangles and tetrahedra are built for all the elements at once. The material functions decide their coefficients: `conductivity_tensor` and `mass_beta_weight` (`gpuSolve.physics`) are computed in arrays from their properties, region-based; any other function is called on every element, which is exact and costs about 8 us per element for a tensor (0.37 s for 48000 tetrahedra, against 0.10 s with `conductivity_tensor`). A function that returns the standard tensor should therefore be `conductivity_tensor` itself. Before 28 December 2026 the arrays stood in for any function that agreed with them on three elements: one that differed only in a region (a scar) was replaced without a word.

**Change Log**
19 April 2026: switch to CSR matrices

## Nonlinear problems

A nonlinear problem, scalar or vectorial, with one or several fields, has the residual
`int f0(u, grad u) . v + f1(u, grad u) : grad v`. A physics provides the two functions and their
derivatives at the quadrature points; everything else is shared.

* `AbstractForm`: the interface of a physics: `residual(...)` returns `{field: (f0, f1)}`, `tangent(...)` returns `{(test field, unknown field): (c00, c01, c10, c11)}`. Optional: `element_data()` (e.g. fibres) and `parameters()` (scalars that change during a run).
* `ScalarForm(mass, diffusion, convection)`: a linear example.
* `localForms`: `local_vector` and `local_matrix`, batches of element vectors and matrices on the device.
* `smallContraction`: `contract(spec, ...)` and `small_matmul(a, b, ...)`, the products of the small tensors of the element kernels. By default they are `tf.einsum` and `tf.linalg.matmul`; inside `broadcast_products(True)` they are a broadcast multiplication and a sum, which XLA fuses with the operations around them (batched GEMM of 3x3 blocks in float64 is slow and cannot be fused).
* `referenceElement`: quadrature rules of any degree and shape functions of order 1 and 2 on edges, triangles and tetrahedra.
* `NonlinearAssembler(spaces, form, config)`: the global residual and Jacobian.
    * `residual(U)`, `jacobian(U)`, `jacobian_values(U)`, `pattern()`, `matrix(values)`
    * `set_fixed_dofs(dofs)`: imposed values; `reactions(U)`: the forces that hold them
    * `set_old_states(states)`: solutions at the previous time steps
    * `add_boundary_form(form, select)`: an integral on a part of the boundary
    * `add_global_term(term, jacobian)`: a function of U added to the residual, that joins the unknowns of many elements (the force of a cavity pressure on the cap of an opening); its derivative, a SciPy matrix, comes out of `extra_jacobian(U)`, outside the pattern
    * `integrate(function, U)`: the integral of a quantity on the mesh
    * `evaluate(function, U, traced)`: a quantity at the quadrature points; `traced=True` runs it in a traced graph (XLA with the fused kernels), for a function made of TensorFlow operations and passed as the same object at every call
    * config: `quad_degree`, `dtype` (default float64), `batch_mb` (device memory of a batch of elements, default 256 MiB) or `batch` (its number of elements), `fused_kernels` (default False: see below), `device_arrays` (default False: see below)
    * `set_fused_kernels(fused)`, `fused_kernels()`, `set_device_arrays(keep)`, `device_arrays()`

`fused_kernels` compiles the kernel of each batch with XLA, with the broadcast products of `smallContraction`.
On the four-chamber heart (213,151 tetrahedra, Guccione and neo-Hooke, RTX A2000) one Jacobian takes 0.32 s
instead of 1.68 s and one residual 0.14 s instead of 0.55 s, the same to 5e-14. Each batch shape is compiled
once, about a minute for that mesh, so it is opt-in: it pays on large meshes and long runs.
Each group of elements (the volume, each boundary form) has its own traced function, traced
once per batch shape: one function for all would be traced again at each group, and
TensorFlow would warn of the retracing. The function of a group is a `functools.partial`, not a closure:
TensorFlow counts the traces of all the functions with the same Python code together.

`matrix(values)` keeps the indices of the pattern on the device from its first call (16 bytes per entry): from the host they were copied at every Newton iteration, 0.048 s of the 0.05 s of a CSR matrix of 5.9 million entries on the GPU (0.0027 s now, the same matrix to the bit).

`device_arrays` keeps the arrays with a row per element on the device, cut into batches once, instead
of sending each batch at every assembly. They are small next to the local matrices (76 MiB for the
four-chamber heart); `update_element_data` sends again only the element data that changed (the
tension). Four-chamber heart, loading + 100 ms: 611 s instead of 714 s, the same cavities.
The places of the local matrices in the entries of the matrix stay on the device as well
(20 ms of a 223 ms Jacobian of the heart when sent at each assembly).

The sparsity pattern is computed once, on the host; every assembly runs on the device and computes values only.

The device never holds the entries of all the elements, only those of the matrix: the arrays with a row
per element stay on the host and are sent in batches, whose entries are added in place.

**Device memory of the assembly of a hyperelastic Jacobian, float64, RTX A2000**

| Mesh | Unknowns | Matrix entries | Peak, Jacobian | Peak, conversion to CSR | Held between assemblies |
| --- | ---: | ---: | ---: | ---: | ---: |
| P2-P1, 24,576 tetrahedra | 112,724 | 10.6 M | 0.44 GB | 0.52 GB | 0.09 GB |
| P2-P1, 131,712 tetrahedra | 579,968 | 55.6 M | 1.48 GB | 1.89 GB | 0.23 GB |
| P1, 1,572,864 tetrahedra | 823,875 | 36.2 M | 0.98 GB | 1.25 GB | 0.17 GB |

The peak of the conversion includes the previous matrix. The sum on a GPU adds in an order that changes
from run to run, so two assemblies can differ in the last bits of float64.

Solid and fluid tests check the Jacobian against finite differences of the residual. Do the same for a new form (`Tests/CICD/unit/test_nonlinear_assembly.py`).
