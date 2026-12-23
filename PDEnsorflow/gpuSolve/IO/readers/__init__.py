"""
readers
submodule of IO
Contains:
    * ImageData:      a class to read images and transform to numpy data type
    * CarpMeshReader: a class to read carp meshes
    * IGBReader:      a class to read igb files
    * VtxReader:      a class to read .vtx vertex specification files
    * SurfReader:     a class to read .surf surface files (triangles of the boundary)
    * LatReader:      a class to read nodal activation time files
    * StateReader:    a class to read checkpoint (saved state) files
    * RoeReader:      a class to read binary ionic state files (.roe)
"""


from gpuSolve._version import __version__


def version():
  verstr=''
  for x in __version__:
      verstr = verstr+'{}.'.format(x)
  verstr=verstr=verstr[:-1]
  return(verstr)


from gpuSolve.IO.readers.imagedata import ImageData
from gpuSolve.IO.readers.carpmeshreader import CarpMeshReader
from gpuSolve.IO.readers.igbreader import IGBReader
from gpuSolve.IO.readers.vtxreader import VtxReader
from gpuSolve.IO.readers.surfreader import SurfReader
from gpuSolve.IO.readers.latreader import LatReader
from gpuSolve.IO.readers.statereader import StateReader
from gpuSolve.IO.readers.roereader import RoeReader
from gpuSolve.IO.readers.svfilereader import SvFileReader
