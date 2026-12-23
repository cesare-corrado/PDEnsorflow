# readers

This is the sub-directory of I/O contains functions for reading data from files and/or convert file formats.

* `ImageData`: a class to handle images in tensor format
* `CarpMeshReader`: a class to read carp meshes
* `IGBReader`:      a class to read igb files
* `StateReader`:    a class to read checkpoint (saved state) files
* `RoeReader`:      a class to read binary ionic state files (`.roe`)
* `LatReader`:      a class to read per-node activation time files
* `SurfReader`:     a class to read `.surf` surface files

## SurfReader
Reads the triangles of a part of the boundary (the lining of a cavity, the
epicardium): blocks of a count line followed by `Tr a b c` lines, 0-based node
indices. Every block is read, and its count is checked. Quadrilaterals (`Qd`) are
refused: the mechanics uses tetrahedra.

* `read(fname)`: returns the faces, shape (n,3) of int64.
* `faces()`, `fname()`: the result and the name of the last read.

## LatReader
Reads a nodal vector of local activation times: the values in mesh order,
whitespace separated, with no header and no node indices. This is what
`LatDetector.write()` emits with `all = 0` (`init_acts_<ID>.dat`) and what
`prepacing_lats` names. A negative value marks a node that never activated and
is passed through unchanged, because what it means is the caller's decision.

Members:

* `read(fname, npt=0)`: reads `fname` and returns the times as a numpy array of
  float64. With `npt > 0` the file must hold exactly `npt` values: a short file
  is almost always one written for another mesh, and the nodes it does not reach
  would otherwise be used with an uninitialised activation time.
* `times()`, `fname()`: the result and the name of the last read.

## StateReader
Reads a checkpoint written by `StateWriter`: a pickled dict with `ionic_model`
(cell-model class name, `''` for pure diffusion), `time` (ms), `num_nodes`, `Vm`
and `state_variables` (`{name: per-node values}`), every nodal array in the
user's node order. `read(fname)` checks that the file is complete, that every
array has `num_nodes` values and that none is NaN or Inf, and returns the dict.
Loading a pickle can run code: read only checkpoint files you produced.

## RoeReader
Reads a binary ionic state file (`.roe`) as the reference simulator writes it
(`tsav`, `chkpt_intv`) and reads it (`start_statef`); formats 1 (release 19.0),
2 and 3. `read(fname)` returns a dict with the header (`format`, `revision`,
`created`, `time` as the stored float32, `num_nodes`, `index_bytes`), the global
vectors (`globals`, float64, canonical node order), the region table
(`regions`), the region `mask` and the raw per-node `records`, one uint8 array
per region. The reader needs no model knowledge: `region_state(region, fields,
plugin=None)` decodes a region's records given the ordered `(name, C type)`
list of the state structure (`record_dtype()` gives its C or packed layout,
`fingerprint()` the format-3 fingerprint). The plugin sizes of a release-19.0
file, which its region table gets wrong, are recovered from the file size or
given with `set_plugin_sizes`. A truncated or foreign file is refused.

## ImageData

This class handles images in *NIfTI* format (through the *nibabel* library). 
Input data can be eithr a *NIfTI* image, or a *png*
2D image with slices organised in a `Mx` X `My` matrix.

Members:

* `load_image(fname,mx=1,my=1)`: reads the image specified in `fname`. If this is a *png* file, `mx` and `my` specifies the slice grid sizes
* `save_nifty(fout)`: save the image to `fout` in *NIfTI* format
* `get_data` returns the image tensor
* `get_rescaled_data(scaling_type)`: rescale the image values with scaling type: `'unit'` (default): between `[0,1]`; `'mstd'`: ofset to mean value and rescaled to standard deviation.
* `image`: returnf the *nibabel* object

## CarpMeshReader
This class reads meshes in *Carp* format. The input data is formed by three files with the same prefix:

* A file with extension *.pts* that contains the coordinates of the vertices
* A file with extension *.elem* that contains the element type, the point IDs belonging to each element and the element region ID
* A file with extension *.lon* that contains the fibers.

Members:

* `read(fsuffix)`: reads the mesh files with suffix `fsuffix` (the suffix must contain the path).
* `Pts()`: returns the numpy array of the point coordinates
* `Elems()`: returns the python dict that contains the mesh Elements; each key corresponds to an element type (e.g.: `Trias` corresponds to Triangles); each entry is a numpy array of type int.
* `Edges()`, `Trias()`, `Tetras()`, etc: shortcuts to `Elems()[key]`. It provides a numpy array of type int where the first n-1 columns are the element point IDs; the last column is the lement region ID. If the mesh does not contain the type, it returns `None`.
* `Fibres()`: returns the numpy array of the fiber directions.


## IGBReader 
This class reads files in *igb* format.

Members:

* `read(igbfname)`: reads the file `igbfname` and fills the class attributes
* `header()`: returns the header dictionary
* `data()`: returns the numpy array that contains the data
* `filename()`: returns the file name that contained the data
* `ndiff()`: returns the number of entries in excess/missing in the original file
* `org_t()`: returns the time origin
* `nt()`: returns the total number of time steps
* `nx()`: returns the x space dimension
* `ny()`: returns the y space dimension
* `nz()`: returns the z space dimension
* `dim_t()`: returns the temporal dimension
* `dt()`: returns the time step (nan if nt=1)
* `timevalues(shifted=False)`: returns a numpy array with the time axis; if `shifted=True`, it shifts the time values to have 0 as the first one
