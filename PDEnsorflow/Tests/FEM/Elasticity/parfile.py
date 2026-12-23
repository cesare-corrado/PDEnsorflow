#!/usr/bin/env python
"""
    A contracting block of myocardium run from a parameter file, as the PDEnsorflow
    executable runs it (`PDEnsorflow +F block.par`).

    The script writes, in a new folder, a block of 4 x 1 x 1 mm in the three-file mesh
    format (block.pts/.elem/.lon, um, fibres along x), the vertex file of its face x = 0
    and the parameter file block.par. The block is held on that face and stimulated
    there; mechDT > 0 makes the front end run the mechanics: first the monodomain
    (ten Tusscher-Panfilov) gives the activation time of each element, then the TanhStress
    tension of Niederer et al. (2011) contracts a Guccione material (mregion type 9) along
    the fibres. Prints the shortening of the free end against time.

    Usage: python parfile.py [folder] [options of the PDEnsorflow command line ...]
    e.g.   python parfile.py /tmp/block -tend 60 -imp_region[0].plug_param "Tpeak=40,t_emd=0"

    The folder defaults to a new temporary one, so that nothing is written in the
    repository; the options after it override block.par, as on the command line.

    Copyright 2022-2023 Cesare Corrado (c.corrado@imperial.ac.uk)
"""
import os
import sys
import tempfile
os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '3')
from time import perf_counter
import numpy as np

from gpuSolve.carp_compatibility.main import main
from gpuSolve.entities.boxmesh import box_mesh

SIZE  = (4000.0, 1000.0, 1000.0)                 # um, the length unit of the mesh files
CELLS = (8, 2, 2)

PARFILE = """# a block held on its face x = 0, stimulated there, that contracts along its fibres
meshname = block
simID    = out_block
dt       = 25
tend     = 40
spacedt  = 2
timedt   = 2
# mechDT > 0 turns the mechanics on; the electrics, once, give the activation times
mechDT   = 2

num_phys_regions       = 2
phys_region[0].ptype   = 0
phys_region[0].num_IDs = 1
phys_region[0].ID[0]   = 1
phys_region[1].ptype   = 2

num_imp_regions          = 1
imp_region[0].im         = tenTusscherPanfilov
imp_region[0].plugins    = TanhStress
imp_region[0].plug_param = "Tpeak=20,t_emd=0"

num_stim                   = 1
stim[0].elec.vtx_file      = block_left.vtx
stim[0].ptcl.start         = 0
stim[0].ptcl.duration      = 2
stim[0].pulse.strength     = 60

# Guccione (type 9), nearly incompressible through kappa (kPa)
mech_vol_function = 5
num_mregions      = 1
mregion[0].type   = 9
mregion[0].params = "kappa=200,a=2.0,b_f=8,b_t=3,b_fs=4"

num_mechanic_dbc         = 1
mechanic_dbc[0].vtx_file = block_left.vtx
mechanic_dbc[0].apply_ux = 1
mechanic_dbc[0].apply_uy = 1
mechanic_dbc[0].apply_uz = 1

newton_tol_mech  = 1e-8
newton_atol_mech = 1e-12
"""


def write_block(folder: str) -> np.ndarray:
    """ write_block(folder) writes block.pts/.elem/.lon, block_left.vtx and block.par in
        folder and returns the indices of the nodes of the free end x = L """
    mesh = box_mesh(CELLS, SIZE)
    pts  = mesh.Pts()
    el   = mesh.Elems()['Tetras']
    with open(os.path.join(folder, 'block.pts'), 'w') as f:
        f.write('{}\n'.format(pts.shape[0]))
        np.savetxt(f, pts, fmt='%.6f')
    with open(os.path.join(folder, 'block.elem'), 'w') as f:
        f.write('{}\n'.format(el.shape[0]))
        np.savetxt(f, np.column_stack([el[:, :4], np.ones(el.shape[0], dtype=int)]), fmt='Tt %d %d %d %d %d')
    # fibre and sheet directions of each element: the front end needs the fibre only
    with open(os.path.join(folder, 'block.lon'), 'w') as f:
        f.write('2\n')
        np.savetxt(f, np.tile([1.0, 0.0, 0.0, 0.0, 1.0, 0.0], (el.shape[0], 1)), fmt='%.6f')
    left = np.flatnonzero(pts[:, 0] < 1.0e-6)
    with open(os.path.join(folder, 'block_left.vtx'), 'w') as f:
        f.write('{}\nintra\n'.format(left.size))
        np.savetxt(f, left, fmt='%d')
    with open(os.path.join(folder, 'block.par'), 'w') as f:
        f.write(PARFILE)
    return(np.flatnonzero(pts[:, 0] > SIZE[0] - 1.0e-6))


if __name__ == '__main__':
    args    = sys.argv[1:]
    folder  = args.pop(0) if args and not args[0].startswith(('-', '+')) else tempfile.mkdtemp(prefix='parfile_')
    os.makedirs(folder, exist_ok=True)
    right   = write_block(folder)
    os.chdir(folder)
    start   = perf_counter()
    status  = main(['+F', 'block.par'] + args)
    elapsed = perf_counter() - start
    if status != 0:
        sys.exit(status)
    # u.igb holds vec3f frames (3 floats per node), which IGBReader does not read:
    # after the 1024-byte header, the frames are float32, little endian, every spacedt
    fname   = os.path.join('out_block', 'u.igb')
    header  = dict(item.split(':', 1) for item in open(fname, 'rb').read(1024).decode('ascii', 'ignore').split() if ':' in item)
    frames  = np.fromfile(fname, dtype='<f4', offset=1024).reshape(-1, int(header['x']), 3)
    dt      = float(header['dim_t']) / max(1, int(header['t']) - 1)
    print('\nfolder: {}  ({:.1f} s)'.format(os.path.abspath(folder), elapsed))
    print('   t (ms)   mean u_x of the free end (um)')
    for k in range(0, frames.shape[0], max(1, frames.shape[0] // 10)):
        print('  {:7.1f}   {:10.3f}'.format(k * dt, frames[k, right, 0].mean()))
