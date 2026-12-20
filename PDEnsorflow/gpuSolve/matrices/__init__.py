"""
matrices submodule of gpuSolve.
This module contains definitions of local Finite Element matrices
and functions to assemble global sparse matrices. 
Contains:
  * localMass:      a collection of functions to assemble local mass matrices in cartesian coordinates
  * localStiffness: a collection of functions to assemble local stiffness matrices in cartesian coordinates
  * globalMatrices: a collection of functions to assemble global sparse matrices
  * matrixcache:    a cache of the assembled matrices on disk, to skip the assembly
                    when several runs share the same mesh and the same conductivities
  * referenceElement: quadrature rules and shape functions of order 1 and 2
  * localForms:     local vectors and matrices of a general nonlinear problem
  * abstractForm:   the pointwise terms that a nonlinear problem must provide
  * blockForm:      one block of the Jacobian of another form
  * scalarForm:     linear reaction, diffusion and convection
  * nonlinearAssembler: residual and Jacobian of a nonlinear problem
"""

from gpuSolve._version import __version__


def version():
  verstr=''
  for x in __version__:
      verstr = verstr+'{}.'.format(x)
  verstr=verstr=verstr[:-1]
  return(verstr)

from gpuSolve.matrices.localMass import localMass 
from gpuSolve.matrices.localStiffness import localStiffness
from gpuSolve.matrices.globalMatrices import compute_coo_pattern
from gpuSolve.matrices.globalMatrices import compute_reverse_cuthill_mckee_indexing
from gpuSolve.matrices.globalMatrices import assemble_mass_matrix
from gpuSolve.matrices.globalMatrices import assemble_stiffness_matrix
from gpuSolve.matrices.globalMatrices import assemble_vectmat_dict
from gpuSolve.matrices.globalMatrices import assemble_matrices_dict
from gpuSolve.matrices.globalMatrices import assemble_matrices_csr_arrays
from gpuSolve.matrices.globalMatrices import csr_matrices_from_arrays
from gpuSolve.matrices.matrixcache import MatrixCache
from gpuSolve.matrices.matrixcache import MATRIX_CACHE_FORMAT_VERSION
from gpuSolve.matrices.abstractForm import AbstractForm
from gpuSolve.matrices.scalarForm import ScalarForm
from gpuSolve.matrices.nonlinearAssembler import NonlinearAssembler
