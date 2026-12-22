"""
entities submodule of gpuSolve.
This module contains general entities to group data 
Contains:
  * domain3D: class that defines a domain in a 3D space
  * Triangulation: a class that handles domain triangulations
  * MaterialProperties: a container for material properties; allows function definitions.
  * box_mesh: structured mesh of a segment, a rectangle or a box
  * EllipsoidVentricle: a left ventricle between two ellipsoids, with its fibres
  * FourChamberBox: a block of tissue with four closed cavities, for tests of several cavities
  * FunctionSpace: elements of order 1 or 2 on a Triangulation (import it from gpuSolve.entities.functionspace)

"""

from gpuSolve._version import __version__


def version():
  verstr=''
  for x in __version__:
      verstr = verstr+'{}.'.format(x)
  verstr=verstr=verstr[:-1]
  return(verstr)


from gpuSolve.entities.domain3D import Domain3D 
from gpuSolve.entities.triangulation import Triangulation
from gpuSolve.entities.materialproperties import MaterialProperties
from gpuSolve.entities.boxmesh import box_mesh
from gpuSolve.entities.ellipsoidventricle import EllipsoidVentricle
from gpuSolve.entities.fourchamberbox import FourChamberBox
