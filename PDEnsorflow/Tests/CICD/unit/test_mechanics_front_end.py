#!/usr/bin/env python
"""
    Tier-1 tests of the mechanics of the parameter-file front end: SurfReader,
    MechanicsMapper and MechanicsRunner, on a block of 2 x 1 x 1 mm written in the
    three-file format (um).

    A static run must be the problem that the solver builds from the same numbers in
    its own units (mm), and an active run must take its activation from the monodomain
    run of the same parameters and give the tension of TanhTension at those times.

    Copyright 2022-2023 Cesare Corrado (c.corrado@imperial.ac.uk)
"""
import os
os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '2')

import numpy as np
import pytest

from gpuSolve.carp_compatibility.main import main
from gpuSolve.carp_compatibility.mechanicsmapper import MechanicsMapper, face_selector, faces_inside
from gpuSolve.carp_compatibility.mechanicsrunner import MechanicsRunner
from gpuSolve.carp_compatibility.optionreader import OptionReader
from gpuSolve.carp_compatibility.parametermapper import ParameterMapper
from gpuSolve.entities.boxmesh import box_mesh
from gpuSolve.entities.functionspace import FunctionSpace
from gpuSolve.IO.readers import LatReader, SurfReader
from gpuSolve.physics import ElasticitySolver
from gpuSolve.physics.mechanics import ActiveStress, Guccione, NeoHooke, TanhTension

SIZE = (2000.0, 1000.0, 1000.0)


def _write_block(folder: str, halves: bool = False) -> tuple:
    """The block as block.pts/.elem/.lon (fibres along x, tag 1, or 1 and 2 on the two
    halves along x), with the nodes of x = 0 in block_left.vtx and the faces of x = L in
    block_right.surf"""
    mesh = box_mesh((4, 2, 2), SIZE)
    pts, el = mesh.Pts(), mesh.Elems()['Tetras']
    tags = 1 + (pts[el[:, :4]].mean(axis=1)[:, 0] > 0.5 * SIZE[0]).astype(int) if halves else np.ones(el.shape[0], dtype=int)
    with open(os.path.join(folder, 'block.pts'), 'w') as f:
        f.write('{}\n'.format(pts.shape[0]))
        np.savetxt(f, pts, fmt='%.6f')
    with open(os.path.join(folder, 'block.elem'), 'w') as f:
        f.write('{}\n'.format(el.shape[0]))
        np.savetxt(f, np.column_stack([el[:, :4], tags]), fmt='Tt %d %d %d %d %d')
    with open(os.path.join(folder, 'block.lon'), 'w') as f:
        f.write('2\n')
        np.savetxt(f, np.tile([1.0, 0.0, 0.0, 0.0, 1.0, 0.0], (el.shape[0], 1)), fmt='%.6f')
    left  = np.flatnonzero(pts[:, 0] < 1.0e-6)
    with open(os.path.join(folder, 'block_left.vtx'), 'w') as f:
        f.write('{}\nintra\n'.format(left.size))
        np.savetxt(f, left, fmt='%d')
    faces = FunctionSpace(mesh, {'order': 1}).boundary_facets()
    right = faces[np.all(pts[faces][:, :, 0] > SIZE[0] - 1.0e-6, axis=1)]
    with open(os.path.join(folder, 'block_right.surf'), 'w') as f:
        f.write('{}\n'.format(right.shape[0]))
        np.savetxt(f, right, fmt='Tr %d %d %d')
    return(mesh, left, right)


COMMON = """meshname = block
spacedt = 4
timedt = 4
mechDT = 4
mech_vol_function = 5
num_mechanic_dbc = 1
mechanic_dbc[0].vtx_file = block_left.vtx
mechanic_dbc[0].apply_ux = 1
mechanic_dbc[0].apply_uy = 1
mechanic_dbc[0].apply_uz = 1
newton_tol_mech = 1e-10
newton_atol_mech = 1e-12
krylov_tol_mech = 1e-10
"""

STATIC = COMMON + """simID = out_static
tend = 0
num_mregions = 1
mregion[0].type = 2
mregion[0].params = "kappa=200,c=10"
num_mechanic_nbc = 1
mechanic_nbc[0].surf_file = block_right
mechanic_nbc[0].pressure = -2.0
"""

ACTIVE = COMMON + """simID = out_active
dt = 25
tend = 8
num_phys_regions = 2
phys_region[0].ptype = 0
phys_region[0].num_IDs = 1
phys_region[0].ID[0] = 1
phys_region[1].ptype = 2
num_imp_regions = 1
imp_region[0].im = tenTusscherPanfilov
imp_region[0].plugins = TanhStress
imp_region[0].plug_param = "Tpeak=20,t_emd=0"
num_mregions = 1
mregion[0].type = 9
mregion[0].params = "kappa=200,a=2.0,b_f=8,b_t=3,b_fs=4"
num_stim = 1
stim[0].elec.vtx_file = block_left.vtx
stim[0].ptcl.start = 0
stim[0].ptcl.duration = 2
stim[0].pulse.strength = 60
"""


def _runner(folder: str, text: str) -> MechanicsRunner:
    with open(os.path.join(folder, 'run.par'), 'w') as f:
        f.write(text)
    mapper = ParameterMapper()
    mapper.resolve(OptionReader().read(['+F', os.path.join(folder, 'run.par')]))
    runner = MechanicsRunner({'verbose': False})
    runner.set_mapper(mapper)
    return(runner)


def _frames(fname: str, npt: int) -> np.ndarray:
    raw = open(fname, 'rb').read()
    assert b'type:vec3f' in raw[:1024]
    return(np.frombuffer(raw[1024:], dtype='<f4').reshape(-1, npt, 3))


def test_surf_reader(tmp_path):
    fname = tmp_path / 'two.surf'
    fname.write_text('2 lining\nTr 0 1 2\nTr 1 2 3\n1\nTr 4 5 6\n')
    np.testing.assert_array_equal(SurfReader().read(str(fname)), [[0, 1, 2], [1, 2, 3], [4, 5, 6]])
    fname.write_text('3\nTr 0 1 2\nTr 1 2 3\n')
    with pytest.raises(ValueError, match='announces 3 faces and holds 2'):
        SurfReader().read(str(fname))
    fname.write_text('1\nQd 0 1 2 3\n')
    with pytest.raises(ValueError, match='quadrilateral'):
        SurfReader().read(str(fname))


def test_a_static_run_is_the_problem_of_the_solver(tmp_path, monkeypatch):
    """Units (um to mm), the vertex file, the surface file and the material: the same
    displacement as the solver built by hand, to the rounding of the float32 output."""
    monkeypatch.chdir(tmp_path)
    mesh, left, right = _write_block(str(tmp_path))
    with open('run.par', 'w') as f:
        f.write(STATIC)
    assert main(['+F', 'run.par']) == 0
    mesh.set_Pts(mesh.Pts() * 1.0e-3)
    solver = ElasticitySolver({'order': 1, 'mixed': False, 'kappa': 200.0, 'volume_law': 'logarithmic',
                               'preconditioner': 'amg', 'toll': 1.0e-12, 'toll_rel': 1.0e-10, 'linear_toll': 1.0e-10})
    solver.set_mesh(mesh)
    solver.set_material(NeoHooke({'mu': 10.0}))
    solver.impose(left, [0.0, 0.0, 0.0], [0, 1, 2])
    solver.add_pressure(face_selector(mesh.Pts(), right), -2.0)
    solver.finalize_for_run()
    assert solver.solve(1.0)
    u = solver.displacement() * 1.0e3
    frames = _frames(os.path.join('out_static', 'u.igb'), u.shape[0])
    assert frames.shape[0] == 1 and np.abs(u).max() > 100.0
    np.testing.assert_allclose(frames[0], u, atol=1.0e-6 * np.abs(u).max())


def test_an_active_run_takes_its_activation_from_the_monodomain(tmp_path, monkeypatch):
    """TanhStress: the activation times are the first crossings of -60 mV of the nodes
    in the monodomain run, which travel from the stimulus; the tension of an element is
    the mean of those of its nodes, the solid is the one of TanhTension at those times,
    and shortens along its fibres."""
    monkeypatch.chdir(tmp_path)
    mesh, left, _ = _write_block(str(tmp_path))
    runner = _runner(str(tmp_path), ACTIVE)
    runner.build()
    runner.run()
    lat = LatReader().read(os.path.join('out_active', 'activation', 'init_acts_tanh_activation.dat'), mesh.Pts().shape[0])
    x   = mesh.Pts()[:, 0]
    assert lat[x < 1.0].max() < lat[x > SIZE[0] - 1.0].min()
    elements = mesh.Elems()['Tetras'][:, :4]
    np.testing.assert_allclose(runner.activation(), lat[elements], rtol=1.0e-12)

    mesh.set_Pts(mesh.Pts() * 1.0e-3)
    nelem  = elements.shape[0]
    fibres = np.tile([1.0, 0.0, 0.0], (nelem, 1))
    solver = ElasticitySolver({'order': 1, 'mixed': False, 'kappa': 200.0, 'volume_law': 'logarithmic',
                               'preconditioner': 'amg', 'toll': 1.0e-12, 'toll_rel': 1.0e-10, 'linear_toll': 1.0e-10})
    solver.set_mesh(mesh)
    solver.set_material(Guccione({'c': 2.0, 'bf': 8.0, 'bt': 3.0, 'bfs': 4.0, 'fibres': fibres}))
    solver.impose(left, [0.0, 0.0, 0.0], [0, 1, 2])
    tension = TanhTension(nelem, {'Tpeak': 20.0, 't_emd': 0.0, 'activation': lat[elements]})
    solver.set_active_stress(ActiveStress(tension, {'fibres': fibres}))
    solver.finalize_for_run()
    assert solver.solve(1.0)
    for _ in range(2):
        assert solver.advance(4.0, load=1.0)
    np.testing.assert_allclose(runner.solver().displacement(), solver.displacement(), atol=1.0e-9)
    frames = _frames(os.path.join('out_active', 'u.igb'), x.shape[0])
    assert frames.shape[0] == 3
    assert frames[-1][x > SIZE[0] - 1.0, 0].mean() < -10.0



TWO_TENSIONS = ACTIVE.replace("""phys_region[0].num_IDs = 1
phys_region[0].ID[0] = 1
""", """phys_region[0].num_IDs = 2
phys_region[0].ID[0] = 1
phys_region[0].ID[1] = 2
""").replace("""num_imp_regions = 1
imp_region[0].im = tenTusscherPanfilov
imp_region[0].plugins = TanhStress
imp_region[0].plug_param = "Tpeak=20,t_emd=0"
""", """num_imp_regions = 2
imp_region[0].im = tenTusscherPanfilov
imp_region[0].plugins = TanhStress
imp_region[0].plug_param = "Tpeak=20,t_emd=0"
imp_region[1].im = tenTusscherPanfilov
imp_region[1].num_IDs = 1
imp_region[1].ID[0] = 2
imp_region[1].plugins = TanhStress
imp_region[1].plug_param = "Tpeak=5,t_emd=0"
""")


@pytest.mark.parametrize('ldOn', [0, 1])
def test_a_node_between_two_regions_takes_the_tension_of_the_last(tmp_path, monkeypatch, ldOn):
    """Two halves with TanhStress of Tpeak 20 and 5: each node has the parameters of the
    highest-numbered imp_region among its elements, so the nodes of the middle plane have
    Tpeak 5 in the elements of both halves. With ldOn 1 an element keeps its own Tpeak and
    the mean time of its nodes, with a note."""
    monkeypatch.chdir(tmp_path)
    mesh, _, _ = _write_block(str(tmp_path), halves=True)
    text   = TWO_TENSIONS if not ldOn else TWO_TENSIONS.replace('Tpeak=20,t_emd=0', 'Tpeak=20,t_emd=0,ldOn=1').replace(
        'Tpeak=5,t_emd=0', 'Tpeak=5,t_emd=0,ldOn=1')
    runner = _runner(str(tmp_path), text)
    runner.build()
    tension  = runner.solver().Assembler().Form().Active().Tension()
    elements = mesh.Elems()['Tetras'][:, :4]
    centre   = mesh.Pts()[elements].mean(axis=1)[:, 0] > 0.5 * SIZE[0]
    peaks    = tension._values['Tpeak']
    if ldOn:
        assert tension.points() == 1 and runner.activation().shape == (elements.shape[0],)
        np.testing.assert_array_equal(peaks[:, 0], np.where(centre, 5.0, 20.0))
        return
    middle   = np.abs(mesh.Pts()[elements][:, :, 0] - 0.5 * SIZE[0]) < 1.0
    assert tension.points() == 4 and runner.activation().shape == elements.shape
    assert np.any(middle[~centre]) and np.any(middle[centre])
    np.testing.assert_array_equal(peaks, np.where(middle | centre[:, None], 5.0, 20.0))


@pytest.mark.parametrize('extra,message', [
    ('mech_finite_element = 2\n', 'mech_finite_element'),
    ('mregion[0].type = 5\n', 'mregion.0..type = 5'),
    ('mech_vol_function = 3\n', 'mech_vol_function'),
    ('num_phys_regions = 1\nphys_region[0].ptype = 2\nphys_region[0].num_IDs = 1\nphys_region[0].ID[0] = 2\n',
     'leaves out the tags .1.'),
])
def test_what_is_not_provided_is_refused(tmp_path, monkeypatch, extra, message):
    monkeypatch.chdir(tmp_path)
    _write_block(str(tmp_path))
    runner = _runner(str(tmp_path), STATIC + extra)
    with pytest.raises(ValueError, match=message):
        runner.build()


def test_two_materials_in_two_regions(tmp_path, monkeypatch):
    """Guccione on tag 1 and neo-Hooke on tag 2 make one RegionMaterial; two bulk moduli
    are refused, since the body has one."""
    monkeypatch.chdir(tmp_path)
    _write_block(str(tmp_path), halves=True)
    two = STATIC.replace("""num_mregions = 1
mregion[0].type = 2
mregion[0].params = "kappa=200,c=10"
""", """num_mregions = 2
mregion[0].type = 9
mregion[0].params = "kappa=200,a=2.0"
mregion[0].ID = 1
mregion[1].type = 2
mregion[1].params = "kappa=200,c=10"
mregion[1].ID = 2
""")
    runner = _runner(str(tmp_path), two)
    runner.build()
    material = runner.solver().Material()
    assert type(material).__name__ == 'RegionMaterial'
    np.testing.assert_array_equal(np.bincount(material.index()), [16 * 3, 16 * 3])
    runner = _runner(str(tmp_path), two.replace('kappa=200,c=10', 'kappa=300,c=10'))
    with pytest.raises(ValueError, match='one bulk modulus'):
        runner.build()


def _write_ventricle(folder: str):
    """An ellipsoidal ventricle (mm, written in um), open at its base: its lining in
    lv_endo.surf, its epicardium in lv_epi.surf, the nodes of its base in lv_base.vtx"""
    from gpuSolve.entities.ellipsoidventricle import EllipsoidVentricle
    shape = EllipsoidVentricle()
    mesh  = shape.mesh((2, 3, 1))
    pts, el = mesh.Pts() * 1.0e3, mesh.Elems()['Tetras']
    with open(os.path.join(folder, 'lv.pts'), 'w') as f:
        f.write('{}\n'.format(pts.shape[0]))
        np.savetxt(f, pts, fmt='%.6f')
    with open(os.path.join(folder, 'lv.elem'), 'w') as f:
        f.write('{}\n'.format(el.shape[0]))
        np.savetxt(f, el, fmt='Tt %d %d %d %d %d')
    with open(os.path.join(folder, 'lv.lon'), 'w') as f:
        f.write('1\n')
        np.savetxt(f, np.reshape(mesh.Fibres(), (el.shape[0], -1))[:, :3], fmt='%.6f')
    space = FunctionSpace(mesh, {'order': 1})
    faces = space.boundary_facets()
    centre = mesh.Pts()[faces].mean(axis=1)
    with open(os.path.join(folder, 'lv_endo.surf'), 'w') as f:
        endo = faces[shape.endocardium(centre)]
        f.write('{}\n'.format(endo.shape[0]))
        np.savetxt(f, endo, fmt='Tr %d %d %d')
    with open(os.path.join(folder, 'lv_epi.surf'), 'w') as f:
        epi = faces[shape.epicardium(centre)]
        f.write('{}\n'.format(epi.shape[0]))
        np.savetxt(f, epi, fmt='Tr %d %d %d')
    base = np.unique(faces[shape.base(centre)])
    with open(os.path.join(folder, 'lv_base.vtx'), 'w') as f:
        f.write('{}\nintra\n'.format(base.size))
        np.savetxt(f, base, fmt='%d')


VENTRICLE = """meshname = lv
simID = out_lv
tend = 0
spacedt = 1
mechDT = 1
mech_vol_function = 5
num_mregions = 1
mregion[0].type = 2
mregion[0].params = "kappa=100,c=10"
num_mechanic_dbc = 1
mechanic_dbc[0].vtx_file = lv_base.vtx
mechanic_dbc[0].apply_ux = 1
mechanic_dbc[0].apply_uy = 1
mechanic_dbc[0].apply_uz = 1
num_mechanic_nbc = 1
mechanic_nbc[0].surf_file = lv_endo
numSurfVols = 1
surfVols[0].surf_file = lv_endo
num_cavities = 1
cavities[0].cav_type = 0
cavities[0].cavVol = 0
cavities[0].cavP = 0
cavities[0].p0_cav = {}
CVS_mode = 1
cvs_cycle_length = 0.8
cvs_systemic_pressure_drop = 80.0
"""


def test_a_cavity_and_its_circulation(tmp_path, monkeypatch):
    """A ventricle open at its base: its lining has an opening, so it gets a cap; the
    pressure of the beginning (mmHg in the file) inflates it, and the keys of the
    circulation reach CircAdapt in SI units."""
    monkeypatch.chdir(tmp_path)
    _write_ventricle(str(tmp_path))
    volumes = []
    for p0 in (0.0, 8.0):
        runner = _runner(str(tmp_path), VENTRICLE.format(p0))
        runner.build()
        solver = runner.solver()
        assert solver.cavities()[0].openings() > 0
        np.testing.assert_allclose(solver.cavity_pressures(), [p0 * 0.133322368])
        runner.run()
        table = np.loadtxt(os.path.join('out_lv', 'cavities.dat'), ndmin=2)
        np.testing.assert_allclose(table[0, 1], p0, rtol=1.0e-9)
        volumes.append(table[0, 2])
    circulation = runner.solver().Circulation()
    assert circulation.parameter('cycle_length') == 0.8
    np.testing.assert_allclose(circulation.parameter('pressure_drop'), [80.0 * 133.322368, 11.250924 * 133.322368])
    assert volumes[1] > 1.02 * volumes[0] > 0.0


def test_the_lids_of_a_cavity(tmp_path, monkeypatch):
    """surfVols[].lid_vtx_file gives the rim of each opening in order, as in the reference
    simulator: the rim of the base found by the solver, given as a lid file (reversed: a
    .vtx may run either way), gives the same cap and volume, with or without num_lid_files."""
    monkeypatch.chdir(tmp_path)
    _write_ventricle(str(tmp_path))
    faces = np.loadtxt(os.path.join(str(tmp_path), 'lv_endo.surf'), skiprows=1, usecols=(1, 2, 3), dtype=np.int64)
    edges = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    keys, count = np.unique(np.sort(edges, axis=1), axis=0, return_counts=True)
    border = keys[count == 1]
    nexts  = {}
    for a, b in border:
        nexts.setdefault(int(a), []).append(int(b))
        nexts.setdefault(int(b), []).append(int(a))
    rim = [int(border[0, 0]), int(border[0, 1])]
    while True:
        step = [v for v in nexts[rim[-1]] if v != rim[-2]][0]
        if step == rim[0]:
            break
        rim.append(step)
    assert len(rim) == border.shape[0]
    with open(os.path.join(str(tmp_path), 'lv_lid.vtx'), 'w') as f:
        f.write('{}\nintra\n'.format(len(rim)))
        np.savetxt(f, rim[::-1], fmt='%d')
    volumes = []
    # without the counter the file counts too: it was dropped with no word
    for extra in ('', 'surfVols[0].num_lid_files = 1\nsurfVols[0].lid_vtx_file[0] = lv_lid\n',
                  'surfVols[0].lid_vtx_file[0] = lv_lid\n'):
        runner = _runner(str(tmp_path), VENTRICLE.format(0.0) + extra)
        runner.build()
        cavity = runner.solver().cavities()[0]
        assert cavity.openings() == 1
        volumes.append(cavity.volume(np.zeros((runner.solver().space().nnodes(), 3))))
    np.testing.assert_allclose(volumes[1:], [volumes[0]] * 2, rtol=1.0e-13)
    # read without the counter: half a rim is refused (it was ignored)
    with open(os.path.join(str(tmp_path), 'lv_half.vtx'), 'w') as f:
        f.write('{}\nintra\n'.format(len(rim) // 2))
        np.savetxt(f, rim[:len(rim) // 2], fmt='%d')
    runner = _runner(str(tmp_path), VENTRICLE.format(0.0) + 'surfVols[0].lid_vtx_file[0] = lv_half\n')
    with pytest.raises(ValueError, match='do not close'):
        runner.build()
    # a count with a slot that no file fills names the slot (it was 'cannot find  (nor .vtx)')
    runner = _runner(str(tmp_path), VENTRICLE.format(0.0) + 'surfVols[0].num_lid_files = 2\nsurfVols[0].lid_vtx_file[0] = lv_lid\n')
    with pytest.raises(ValueError, match=r'lid_vtx_file\[1\]: no file'):
        runner.build()


SPRING = """num_mechanic_bs = 1
mechanic_bs[0].value = 0.002
"""


@pytest.mark.parametrize('extra,reset', [('', True), ('nspring_update = 0\n', False),
                                         ('mechanic_nbc[0].nspring_config = 0\n', False)])
def test_the_springs_that_rest_at_the_loaded_shape(tmp_path, monkeypatch, extra, reset):
    """The normal springs of a mechanic_nbc rest at the loaded shape after the loading
    when nspring_config and nspring_update are 1 (the defaults), in a run with a
    circulation only; nspring_config 2 is refused."""
    from gpuSolve.carp_compatibility.mechanicsmapper import MechanicsMapper
    monkeypatch.chdir(tmp_path)
    _write_block(str(tmp_path))
    text   = STATIC + SPRING + 'mechanic_nbc[0].nspring_idx = 0\n' + extra
    runner = _runner(str(tmp_path), text)
    loads  = MechanicsMapper(runner.mapper()).boundary_loads()
    assert loads[0]['reset'] is reset
    np.testing.assert_allclose(loads[0]['normal_stiffness'], 2.0)
    # no circulation: the springs keep their rest
    runner.build()
    assert runner.solver().support_pressures() == []
    with pytest.raises(ValueError, match='nspring_config = 2'):
        MechanicsMapper(_runner(str(tmp_path), text + 'mechanic_nbc[0].nspring_config = 2\n').mapper()).boundary_loads()


def test_a_ventricle_in_its_pericardium(tmp_path, monkeypatch):
    """With a circulation, the springs of the epicardium rest at the loaded shape after
    the loading: their force there becomes a pressure per element behind them."""
    monkeypatch.chdir(tmp_path)
    _write_ventricle(str(tmp_path))
    text   = VENTRICLE.format(8.0).replace('num_mechanic_nbc = 1\n', 'num_mechanic_nbc = 2\n') + SPRING + \
        'mechanic_nbc[1].surf_file = lv_epi\nmechanic_nbc[1].nspring_idx = 0\n'
    runner = _runner(str(tmp_path), text)
    runner.build()
    pressures = runner.solver().support_pressures()
    assert len(pressures) == 1 and np.all(pressures[0].values() == 0.0)
    runner.run()
    values = pressures[0].values()
    assert np.count_nonzero(values) > 0 and np.abs(values).max() > 0.0


def test_the_units_of_the_solver_settings(tmp_path, monkeypatch):
    """loadStepping -N is 2^N steps of the load; the absolute tolerance of Newton is a
    force, N with mechanics_unit 0 (mm, MPa) and kPa um^2 with 1, mN here; the tolerance of
    the linear solves is adaptive unless newton_adaptive_tol_mech is 0; the element
    kernels are fused, and the columns of the cavities start from the last ones."""
    from gpuSolve.carp_compatibility.mechanicsmapper import MechanicsMapper
    monkeypatch.chdir(tmp_path)
    _write_block(str(tmp_path))
    tags = np.ones(96, dtype=int)
    for extra, step, toll, adaptive in (('loadStepping = -5\n', 1.0 / 32.0, 1.0e-12 * 1.0e3, True),
                                        ('mechanics_unit = 1\nnewton_adaptive_tol_mech = 0\n', None, 1.0e-12 * 1.0e-6, False)):
        runner = _runner(str(tmp_path), STATIC + extra)
        mm = MechanicsMapper(runner.mapper())
        mm.material(tags, np.tile([1.0, 0.0, 0.0, 0.0, 1.0, 0.0], (96, 1)))
        config = mm.solver_config(tags)
        assert config.get('load_step') == step
        assert abs(config['toll'] - toll) < 1.0e-6 * toll
        assert config['adaptive_toll'] is adaptive
        # the front end compiles the element kernels (XLA)
        assert config['fused_kernels'] is True
        assert config['warm_columns'] is True
        assert config['device_arrays'] is True
        assert config['predictor'] == 'linear'


def test_the_frames_of_u_agree_with_its_header(tmp_path, monkeypatch, capsys):
    """spacedt 3 is not a multiple of mechDT 2: the loop writes a frame every 2 steps (4 ms).
    The header announced tend/spacedt + 1 = 4 frames, and the file held 3."""
    monkeypatch.chdir(tmp_path)
    mesh, _, _ = _write_block(str(tmp_path))
    with open('run.par', 'w') as f:
        f.write(ACTIVE.replace('tend = 8', 'tend = 10').replace('spacedt = 4', 'spacedt = 3').replace('mechDT = 4', 'mechDT = 2'))
    assert main(['+F', 'run.par']) == 0
    header = open(os.path.join('out_active', 'u.igb'), 'rb').read(1024).decode('ascii', errors='ignore')
    frames = _frames(os.path.join('out_active', 'u.igb'), mesh.Pts().shape[0])
    assert ' t:3 ' in ' ' + ' '.join(header.split()) + ' ' and frames.shape[0] == 3
    assert 'u.igb has a frame every 4' in capsys.readouterr().out


def test_the_keys_of_the_circulation_as_the_reference_tool_reads_them(tmp_path, monkeypatch):
    """cvs_sarc_v_max sets the shortening velocity of the ventricles and twice it for the
    atria, as the tool does (the atria kept 14 um/s before). TriSeg, the clamp of negative
    pressures and the loss of blood are on by default in the reference and absent here:
    the run banner says so when the file keeps those defaults, and not when it asks for
    what gpuSolve does."""
    monkeypatch.chdir(tmp_path)
    _write_ventricle(str(tmp_path))
    for extra, noted in (('cvs_sarc_v_max = 3.5\n', True),
                         ('cvs_sarc_v_max = 3.5\ncvs_triseg = 0\ncvs_allow_negative_p = 1\ncvs_mass_conservation = 1\n', False)):
        with open('run.par', 'w') as f:
            f.write(VENTRICLE.format(0.0) + extra)
        mapper = ParameterMapper()
        mapper.resolve(OptionReader().read(['+F', 'run.par']))
        mechanics = MechanicsMapper(mapper)
        mechanics.check()
        np.testing.assert_allclose(mechanics.circulation()['parameters']['shortening_velocity'], [3.5, 3.5, 7.0, 7.0])
        notes = ' '.join(mapper.notes())
        for key in ('cvs_triseg', 'cvs_allow_negative_p', 'cvs_mass_conservation'):
            assert (key in notes) == noted


def test_faces_that_are_not_on_the_boundary_are_refused(tmp_path, monkeypatch, capsys):
    """face_selector finds boundary facets only: a face inside the mesh was dropped
    without a word (a load on fewer faces, an extra cap on a lining)."""
    monkeypatch.chdir(tmp_path)
    mesh, left, right = _write_block(str(tmp_path))
    tets   = np.asarray(mesh.Elems()['Tetras'])[:, :4]
    inside = np.sort(np.concatenate([tets[:, [0, 1, 2]], tets[:, [0, 1, 3]], tets[:, [0, 2, 3]], tets[:, [1, 2, 3]]]), axis=1)
    keys, count = np.unique(inside, axis=0, return_counts=True)
    assert faces_inside(tets, right) == 0
    assert faces_inside(tets, np.vstack([right, keys[count == 2][:1]])) == 1
    with open('block_right.surf', 'w') as f:
        faces = np.vstack([right, keys[count == 2][:1]])
        f.write('{}\n'.format(faces.shape[0]))
        np.savetxt(f, faces, fmt='Tr %d %d %d')
    with open('run.par', 'w') as f:
        f.write(STATIC)
    assert main(['+F', 'run.par']) == 1
    assert '1 of its {} faces are not on the boundary of the mesh'.format(faces.shape[0]) in capsys.readouterr().err


def test_the_faces_of_a_lining_are_checked_before_the_activation(tmp_path, monkeypatch):
    """A lining with a face inside the mesh was refused only after the activation run,
    which may take long; it is refused before it now."""
    monkeypatch.chdir(tmp_path)
    _write_ventricle(str(tmp_path))
    endo  = np.loadtxt('lv_endo.surf', skiprows=1, usecols=(1, 2, 3), dtype=np.int64)
    tets  = np.loadtxt('lv.elem', skiprows=1, usecols=(1, 2, 3, 4), dtype=np.int64)
    every = np.sort(np.concatenate([tets[:, [0, 1, 2]], tets[:, [0, 1, 3]], tets[:, [0, 2, 3]], tets[:, [1, 2, 3]]]), axis=1)
    keys, count = np.unique(every, axis=0, return_counts=True)
    with open('lv_cavity.surf', 'w') as f:
        faces = np.vstack([endo, keys[count == 2][:1]])
        f.write('{}\n'.format(faces.shape[0]))
        np.savetxt(f, faces, fmt='Tr %d %d %d')

    def activation(*args):
        raise RuntimeError('the activation ran first')
    monkeypatch.setattr(MechanicsRunner, '_MechanicsRunner__set_active_stress', activation)
    runner = _runner(str(tmp_path), VENTRICLE.format(0.0).replace('surf_file = lv_endo', 'surf_file = lv_cavity'))
    with pytest.raises(ValueError, match='1 of its {} faces are not on the boundary'.format(faces.shape[0])):
        runner.build()


def test_the_faces_of_a_large_mesh_are_not_confused():
    """The number (a n + b) n + c of a face overflowed int64 past 2.1 million nodes: with
    n = 2^22 a face and another 2^20 away in its first node had the same number, and a
    face inside the mesh passed for one on its boundary."""
    big   = 2 ** 21
    tets  = np.array([[1, big, big + 1, 2 * big - 1]], dtype=np.int64)
    other = np.array([[1 + 2 ** 20, big, big + 1]], dtype=np.int64)
    assert faces_inside(tets, np.array([[1, big, big + 1]])) == 0
    assert faces_inside(tets, other) == 1
