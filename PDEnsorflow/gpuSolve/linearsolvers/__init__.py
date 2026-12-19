"""
linearsolvers submodule of gpuSolve.
This module contains definitions of linear solvers
to solve linear problems (matrix inversion)
Contains:
  * conjGrad: conjugate gradient, for symmetric positive definite matrices
  * gmres:    restarted GMRES, for general matrices
and of the preconditioners:
  * jacobi_precond: inverse of the diagonal
  * amg_precond:    algebraic multigrid (smoothed aggregation)
  * lu_precond:     sparse LU factorisation on the host
  * block_precond:  block triangular, for a saddle-point matrix (mixed problems)
  * mass_schur:     the pressure block of a mixed solid, for block_precond

"""

from gpuSolve._version import __version__


def version():
  verstr=''
  for x in __version__:
      verstr = verstr+'{}.'.format(x)
  verstr=verstr=verstr[:-1]
  return(verstr)

from gpuSolve.linearsolvers.abstract_precond import AbstractPrecond
from gpuSolve.linearsolvers.conjgrad import ConjGrad
from gpuSolve.linearsolvers.gmres import GMRES
from gpuSolve.linearsolvers.jacobi_precond import JacobiPrecond
from gpuSolve.linearsolvers.amg_precond import AMGPrecond
from gpuSolve.linearsolvers.lu_precond import LUPrecond
from gpuSolve.linearsolvers.block_precond import BlockPrecond
from gpuSolve.linearsolvers.mass_schur import MassSchur
