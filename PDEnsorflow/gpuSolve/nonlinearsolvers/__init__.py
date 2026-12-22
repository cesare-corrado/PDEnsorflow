"""
nonlinearsolvers submodule of gpuSolve.
This module contains definitions of nonlinear solvers: they find U with F(U) = 0
for any object that provides the residual F and its Jacobian, such as
gpuSolve.matrices.nonlinearAssembler.NonlinearAssembler
Contains:
  * newton:  Newton method with line search
  * broyden: Broyden method, which assembles the Jacobian once
  * bordered_newton: Newton method with a few more unknowns and equations (a border),
                     by the Schur complement on them

"""

from gpuSolve._version import __version__


def version():
  verstr=''
  for x in __version__:
      verstr = verstr+'{}.'.format(x)
  verstr=verstr=verstr[:-1]
  return(verstr)

from gpuSolve.nonlinearsolvers.abstract_nonlinear import AbstractNonlinearSolver
from gpuSolve.nonlinearsolvers.newton import Newton
from gpuSolve.nonlinearsolvers.broyden import Broyden
from gpuSolve.nonlinearsolvers.bordered_newton import BorderedNewton
