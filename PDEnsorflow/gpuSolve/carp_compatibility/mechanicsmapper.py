#!/usr/bin/env python
"""
    MechanicsMapper: turns the keys of the mechanics of a resolved parameter store into
    the settings of gpuSolve's ElasticitySolver.

    Units in, units out: the file gives lengths in um, springs in kPa/um, densities in
    kg/m^3, the pressures of the boundary in kPa and those of the cavities in mmHg; the
    solid of gpuSolve works in mm, kPa and ms, so the density is in g/cm^3
    (kPa ms^2/mm^2 = 1e3 kg/m^3) and a spring in kPa/mm.

    What the two simulators share, and why the choices below are the same problem:
      * mech_finite_element 0 (P1-P0): for tetrahedra of order 1 the deformation is
        constant in an element, so the pressure of order 0 is U'(J) of that element, and
        the problem is the one of the displacement of order 1 alone (order 1, not mixed);
      * the energy of a material acts on the part of C without change of volume, and the
        energy of the volume is a function of J (mech_vol_function); with
        mech_vol_split_aniso 1, the default, also the anisotropic part;
      * active_stress_mode 3: the stress T/l f x f (ActiveStress 'sqrt'), 1: T f x f;
      * with inertia, the generalized-alpha method of Chung and Hulbert with rho_inf, and
        the damping of Rayleigh. The reference takes the stiffness of the damping at the
        present iterate; gpuSolve at the beginning of the step (see ElasticitySolver).
    A choice that gpuSolve does not provide is refused here, with the key that asks for it,
    so that a file never runs a different problem without a word.

    Copyright 2022-2023 Cesare Corrado (c.corrado@imperial.ac.uk)
"""
import os

import numpy as np
from scipy.spatial import cKDTree

from gpuSolve.carp_compatibility.mechanicskeys import (ACTIVE_STRESS_MODES, CAVITY_TYPES, CIRCULATION_KEYS, FIXED_BEHAVIOUR,
                                                       MATERIAL_TYPES, MECHANICS_REGISTRY, MMHG, TENSION_PLUGINS,
                                                       VOLUME_LAWS)
from gpuSolve.carp_compatibility.parametermapper import PHYSREG_MECHANICS, apply_param_mod, parse_im_param, pattern_of
from gpuSolve.entities.materialproperties import MaterialProperties
from gpuSolve.IO.readers import SurfReader, VtxReader
from gpuSolve.physics.mechanics import Guccione, NeoHooke, RegionMaterial

UM_TO_MM : float        = 1.0e-3
MMHG_TO_KPA : float     = MMHG * 1.0e-3
# kg/m^3 to the density of the solid, kPa ms^2/mm^2
DENSITY_TO_SOLID : float = 1.0e-3


def face_selector(points: np.ndarray, faces: np.ndarray):
    """ face_selector(points,faces) returns select(x): True for the facet centres x that
        are the centres of the given faces. The assembler chooses boundary facets by their
        centres; a list of faces is exact where a box or a set of nodes is not (at the rim
        of an opening a facet may have all of its nodes on the lining and not be on it) """
    centres = np.mean(points[faces], axis=1)
    tree    = cKDTree(centres)
    scale   = np.ptp(points, axis=0).max()

    def select(x: np.ndarray) -> np.ndarray:
        distance, _ = tree.query(x, k=1)
        return(distance < 1.0e-9 * scale)
    return(select)


def _rows(triangles: np.ndarray, n: int) -> np.ndarray:
    """ the triangles (m,3) of a mesh of n nodes, their nodes sorted, as one item each:
        the number (a n + b) n + c while n^3 fits in int64, else the bytes of the three
        nodes (the number overflowed past 2.1 million nodes, and two faces could then be
        taken for one; the bytes take 3.5 times as long to sort) """
    nodes = np.sort(np.asarray(triangles, dtype=np.int64), axis=1)
    if n ** 3 < 2 ** 63:
        return((nodes[:, 0] * n + nodes[:, 1]) * n + nodes[:, 2])
    nodes = np.ascontiguousarray(nodes)
    return(nodes.view(np.dtype((np.void, 3 * nodes.dtype.itemsize))).ravel())


def boundary_facets(tetrahedra: np.ndarray) -> tuple:
    """ boundary_facets(tetrahedra) returns the facets of one tetrahedron only (the
        boundary of the mesh) of the tetrahedra (m,4), in the form faces_inside takes: build
        it once for all the surfaces of a mesh (13 s for 4 million tetrahedra) """
    tets        = np.asarray(tetrahedra, dtype=np.int64)[:, :4]
    n           = int(tets.max()) + 1
    facets      = np.concatenate([tets[:, [0, 1, 2]], tets[:, [0, 1, 3]], tets[:, [0, 2, 3]], tets[:, [1, 2, 3]]])
    keys, count = np.unique(_rows(facets, n), return_counts=True)
    return((keys[count == 1], n))


def faces_inside(tetrahedra: np.ndarray, faces: np.ndarray, boundary: tuple = None) -> int:
    """ faces_inside(tetrahedra,faces,boundary=None) returns how many of the faces (m,3)
        are not boundary facets of the tetrahedra (m,4), given by boundary_facets (built
        when None): face_selector finds only those, so the others would be dropped without
        a word (a pressure or a spring on fewer faces, an extra cap on a lining) """
    if boundary is None:
        boundary = boundary_facets(tetrahedra)
    keys, n = boundary
    return(int(np.count_nonzero(~np.isin(_rows(faces, n), keys))))


def is_closed(faces: np.ndarray) -> bool:
    """ is_closed(faces) returns True when every edge of the triangles belongs to an even
        number of them: a lining without openings, whose volume needs no cap. Even, not
        two: two sheets of a real mesh may touch along an edge (4 faces), and the volume
        of the divergence theorem stays that of the cavity, since no edge is a border """
    edges    = np.sort(np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]]), axis=1)
    _, count = np.unique(edges, axis=0, return_counts=True)
    return(bool(np.all(count % 2 == 0)))


class MechanicsMapper:
    """
    class MechanicsMapper: the mechanics of a parameter store, for MechanicsRunner.
    MechanicsMapper(mapper) reads a ParameterMapper that has resolved the store.
    """

    def __init__(self, mapper):
        self._mapper = mapper
        # the bulk modulus of the body (kPa), known after material()
        self._kappa : float = None

    def mapper(self):
        """ mapper() returns the ParameterMapper """
        return(self._mapper)

    def active(self) -> bool:
        """ active() returns True when the parameters ask for mechanics (mechDT > 0) """
        return(self._mapper.value('mechDT') > 0.0)

    def check_solid(self, tags: np.ndarray):
        """ check_solid(tags) refuses a phys_region of the mechanics (ptype 2) that lists
            tags and leaves some of the mesh out: the reference solves the solid on those
            elements only, gpuSolve on the whole mesh """
        m       = self._mapper
        present = set(int(tag) for tag in np.unique(tags))
        for index in range(m.count('phys_region')):
            if m.value('phys_region[{}].ptype'.format(index)) != PHYSREG_MECHANICS:
                continue
            listed = set(int(tag) for tag in m.region_tags('phys_region', index))
            if len(listed) > 0 and not present <= listed:
                raise ValueError('phys_region[{}]: the solid leaves out the tags {}; gpuSolve solves the '
                                 'mechanics on the whole mesh'.format(index, sorted(present - listed)))

    def dt(self) -> float:
        """ dt() returns the step of the mechanics (ms) """
        return(self._mapper.value('mechDT'))

    # ---- checks -----------------------------------------------------------------
    def check(self):
        """ check() refuses what gpuSolve does not provide and notes the keys it accepts
            without acting on them, when the file gives them a value that is not the
            default """
        m      = self._mapper
        refuse = {'mech_finite_element': (0,), 'mech_tangent_comp': (0,), 'mech_configuration': (1,),
                  'mech_vol_split_aniso': (1,), 'CVS_mode': (0, 1), 'CV_coupling': (0,)}
        for key, allowed in refuse.items():
            if m.value(key) not in allowed:
                raise ValueError('{} = {}: gpuSolve provides {}'.format(key, m.value(key), ' or '.join(str(a) for a in allowed)))
        if m.value('mech_vol_function') not in VOLUME_LAWS:
            raise ValueError('mech_vol_function = {}: give it explicitly; gpuSolve provides {}'.format(
                m.value('mech_vol_function'), ', '.join('{} ({})'.format(k, v) for k, v in VOLUME_LAWS.items())))
        if m.value('active_stress_mode') not in ACTIVE_STRESS_MODES:
            raise ValueError('active_stress_mode = {}: gpuSolve provides {}'.format(
                m.value('active_stress_mode'), ', '.join('{} ({})'.format(k, v) for k, v in ACTIVE_STRESS_MODES.items())))
        if m.value('newton_tol_mech_type') != 0:
            raise ValueError('newton_tol_mech_type = {}: gpuSolve stops on the residual (0)'.format(m.value('newton_tol_mech_type')))
        for i in range(m.count('mregion')):
            if m.value('mregion[{}].viscosity_model'.format(i)) != 0:
                raise ValueError('mregion[{}].viscosity_model: gpuSolve provides 0 (none)'.format(i))
        for i in range(m.count('mechanic_nbc')):
            for key, allowed in (('trace', ''), ('rbc_pressure', 0.0), ('spring_mode', 1)):
                if m.value('mechanic_nbc[{}].{}'.format(i, key)) != allowed:
                    raise ValueError('mechanic_nbc[{}].{} = {}: not provided by gpuSolve'.format(
                        i, key, m.value('mechanic_nbc[{}].{}'.format(i, key))))
        for i in range(m.count('mechanic_bs')):
            if m.value('mechanic_bs[{}].edidx'.format(i)) != -1:
                raise ValueError('mechanic_bs[{}].edidx: a spring scaled by element data is not provided by '
                                 'gpuSolve; give one value'.format(i))
        for i in range(m.count('surfVols')):
            if m.value('surfVols[{}].scaling'.format(i)) != 1.0:
                raise ValueError('surfVols[{}].scaling: gpuSolve provides 1'.format(i))
        for i in range(m.count('cavities')):
            if m.value('cavities[{}].state'.format(i)) != -1:
                raise ValueError('cavities[{}].state = {}: gpuSolve lets the circulation open and close the '
                                 'valves (-1)'.format(i, m.value('cavities[{}].state'.format(i))))
        if m.value('constant_active_stress') != 0.0 and self.tension_plugin_regions():
            raise ValueError('constant_active_stress and a TanhStress plugin: give one of the two')
        for key in m.assigned():
            pattern = pattern_of(key)
            if pattern in MECHANICS_REGISTRY and not MECHANICS_REGISTRY[pattern][2] and pattern not in FIXED_BEHAVIOUR:
                if m.value(key) != MECHANICS_REGISTRY[pattern][1]:
                    m.add_note('{} = {}: accepted, but gpuSolve does not act on it'.format(key, m.value(key)))
        if m.count('cavities') > 0 and m.value('CVS_mode') == 1:
            for key, value in FIXED_BEHAVIOUR.items():
                if m.value(key) != value:
                    m.add_note('{} = {}: accepted, but the circulation of gpuSolve runs as with {} = {}'.format(
                        key, m.value(key), key, value))
        given = set(m.assigned())
        if not m.value('mech_activate_inertia') and ({'mech_mass_damping', 'mech_stiffness_damping'} & given):
            m.add_note('mech_activate_inertia = 0: the damping of Rayleigh acts only with inertia, as in the '
                       'reference; it is not applied')

    # ---- the material -----------------------------------------------------------
    def __region_of_tags(self, tags: set) -> dict:
        """ {tag: index of the mregion that governs it} """
        assignment = self._mapper.tag_to_entry('mregion', tags)
        if len(assignment) == 0:
            raise ValueError('mechanics: no mregion; give num_mregions and mregion[].type, params')
        return(assignment)

    def __params(self, index: int) -> tuple:
        """ (name of the law, its parameters) of mregion[index], with the defaults """
        kind = self._mapper.value('mregion[{}].type'.format(index))
        if kind not in MATERIAL_TYPES:
            raise ValueError('mregion[{}].type = {}: gpuSolve provides {}'.format(index, kind, ', '.join(
                '{} ({})'.format(k, v[0]) for k, v in MATERIAL_TYPES.items())))
        name, defaults = MATERIAL_TYPES[kind]
        values = dict(defaults)
        for item, modifier in parse_im_param(self._mapper.value('mregion[{}].params'.format(index)), {}).items():
            if item not in values:
                raise ValueError('mregion[{}].params: {} has no parameter {}; it has {}'.format(index, name, item, ', '.join(values)))
            values[item] = apply_param_mod(values[item], modifier)
        return(name, values)

    def material(self, tags: np.ndarray, fibres: np.ndarray):
        """ material(tags,fibres) returns the material of the elements with these tags:
            one Guccione with values per element for every Guccione region, one NeoHooke
            for every neo-Hooke region, and RegionMaterial if both are present """
        assignment = self.__region_of_tags(set(int(t) for t in np.unique(tags)))
        index      = np.array([assignment[int(t)] for t in tags])
        laws       = {}
        for region in np.unique(index):
            laws[int(region)] = self.__params(int(region))
        kappas = set(values['kappa'] for _, values in laws.values())
        if len(kappas) > 1:
            raise ValueError('mregion[].params: kappa {}; gpuSolve has one bulk modulus for the body'.format(sorted(kappas)))
        self._kappa = kappas.pop()
        parts, owner = [], np.zeros(tags.shape[0], dtype=np.int64)
        for law in ('guccione', 'neohooke'):
            mine = [region for region, (name, _) in laws.items() if name == law]
            if len(mine) == 0:
                continue
            first = laws[mine[0]][1]
            keys  = ('a', 'b_f', 'b_t', 'b_fs') if law == 'guccione' else ('c',)
            # the values per element come from the same handler as the conductivities;
            # the elements of the other law take those of the first region of this
            # one, which RegionMaterial masks out
            cells = self.__element_values(assignment, tags, {region: laws[region][1] for region in mine}, first, keys)
            if law == 'guccione':
                if fibres is None:
                    raise ValueError('mregion: the Guccione material needs the fibres of the mesh (.lon)')
                parts.append(Guccione({'c': cells['a'], 'bf': cells['b_f'], 'bt': cells['b_t'], 'bfs': cells['b_fs'],
                                       'fibres': np.asarray(fibres, dtype=np.float64)[:, :3]}))
            else:
                parts.append(NeoHooke({'mu': cells['c']}))
            owner[np.isin(index, mine)] = len(parts) - 1
        if len(parts) == 1:
            return(parts[0])
        return(RegionMaterial({'materials': parts, 'index': owner}))

    @staticmethod
    def __element_values(assignment: dict, regions: np.ndarray, values: dict, default: dict, keys: tuple) -> dict:
        """ __element_values(assignment,regions,values,default,keys) returns, for each key,
            its value on every element (shape of regions): the value of values[entry] for
            the entry that governs the tag of the element (assignment, tag -> entry),
            default where that entry is not in values. A MaterialProperties holds them as
            properties per region, the form of the conductivities. """
        properties = MaterialProperties()
        tags       = [int(tag) for tag in np.unique(regions)]
        for key in keys:
            properties.add_element_property(key, 'region', {tag: values.get(assignment.get(tag), default)[key]
                                                            for tag in tags})
        return({key: properties.element_array(key, 'Tetras', regions).reshape(np.shape(regions)) for key in keys})

    def kappa(self) -> float:
        """ kappa() returns the bulk modulus (kPa), after material() """
        return(self._kappa)

    def density(self, tags: np.ndarray) -> float:
        """ density(tags) returns the density of the solid (g/cm^3), 0 without inertia """
        if not self._mapper.value('mech_activate_inertia'):
            return(0.0)
        assignment = self.__region_of_tags(set(int(t) for t in np.unique(tags)))
        values     = set(self._mapper.value('mregion[{}].density'.format(i)) for i in set(assignment.values()))
        if len(values) > 1:
            raise ValueError('mregion[].density {}: gpuSolve has one density for the body'.format(sorted(values)))
        return(values.pop() * DENSITY_TO_SOLID)

    def solver_config(self, tags: np.ndarray) -> dict:
        """ solver_config(tags) returns the configuration of ElasticitySolver, after
            material() """
        m       = self._mapper
        inertia = bool(m.value('mech_activate_inertia'))
        # the absolute tolerance is a force: N in the reference with mechanics_unit 0 (mm,
        # MPa), kPa um^2 with 1 (um, kPa); mN (kPa mm^2) here
        force   = 1.0e3 if m.value('mechanics_unit') == 0 else 1.0e-6
        config  = {'order': 1, 'mixed': False, 'kappa': self._kappa,
                   'volume_law': VOLUME_LAWS[m.value('mech_vol_function')],
                   'rho': self.density(tags), 'preconditioner': 'amg',
                   'toll': m.value('newton_atol_mech') * force, 'toll_rel': m.value('newton_tol_mech'),
                   'maxiter': m.value('newton_maxit_mech'), 'linear_toll': m.value('krylov_tol_mech'),
                   # the reference chooses the tolerance of each linear solve unless this is 0
                   'adaptive_toll': m.value('newton_adaptive_tol_mech') != 0,
                   'linear_maxiter': m.value('krylov_maxit_mech'),
                   # XLA kernels: a whole-organ run assembles thousands of times, so the
                   # compilation (once per batch shape) is paid back many times over
                   'fused_kernels': True,
                   # the columns of the cavities change little between Newton iterations:
                   # starting from the last ones saves most of their iterations
                   'warm_columns': True,
                   # the element arrays of a whole organ take tens of MiB on the device:
                   # sending them once saves a copy at every assembly
                   'device_arrays': True,
                   # each time step starts from 2 u_n - u_n-1 (and the same for the cavity
                   # pressures), with the Newton target of the usual start: one Newton
                   # iteration less in most steps, the same accuracy
                   'predictor': 'linear'}
        if inertia:
            config.update({'time_scheme': 'generalized_alpha', 'rho_inf': m.value('mech_rho_inf'),
                           'mass_damping': m.value('mech_mass_damping'),
                           'stiffness_damping': m.value('mech_stiffness_damping')})
        # loadStepping -N: the reference loads in 2^N equal steps (-5 gives 32; its log
        # reads "load step 1 of 32"). Here 2^-N is the first step, which grows after easy
        # steps and halves after failed ones: the same equilibrium, often in fewer steps
        if m.value('loadStepping') < 0:
            config['load_step'] = 2.0**m.value('loadStepping')
        return(config)

    # ---- the boundary -----------------------------------------------------------
    @staticmethod
    def __file(name: str, extension: str) -> str:
        """ the file of a key: as given, or with its extension added """
        if os.path.isfile(name):
            return(name)
        if os.path.isfile(name + extension):
            return(name + extension)
        raise ValueError('cannot find {} (nor {}{})'.format(name, name, extension))

    def dirichlet(self) -> list:
        """ dirichlet() returns, for each mechanic_dbc, (nodes, components, values in mm) """
        m, out = self._mapper, []
        for i in range(m.count('mechanic_dbc')):
            key   = 'mechanic_dbc[{}].'.format(i)
            nodes = VtxReader().read(self.__file(m.value(key + 'vtx_file'), '.vtx'))
            comps = [c for c, axis in enumerate('xyz') if m.value(key + 'apply_u' + axis)]
            if len(comps) == 0:
                raise ValueError('{}apply_ux/uy/uz: the condition fixes no component'.format(key))
            if m.value(key + 'bctype') == 0:
                values = [0.0] * len(comps)
            else:
                # um in the file
                values = [m.value(key + 'u' + 'xyz'[c]) * UM_TO_MM for c in comps]
            out.append((np.asarray(nodes, dtype=np.int64), comps, values))
        return(out)

    def __faces(self, key: str) -> np.ndarray:
        return(SurfReader().read(self.__file(self._mapper.value(key), '.surf')))

    def __lids(self, vol: int) -> list:
        """ the rims of the lids of surfVols[vol], or None without lid files. The count is
            the larger of num_lid_files and the highest lid_vtx_file slot given, as the
            reference parser resolves a counter: a file past the counter, or one without
            it, was dropped with no word; a slot that the count claims and no file fills
            is an error """
        m     = self._mapper
        head  = 'surfVols[{}].lid_vtx_file['.format(vol)
        slots = [int(key[len(head):].split(']')[0]) for key in m.assigned() if key.startswith(head)]
        count = max([int(m.value('surfVols[{}].num_lid_files'.format(vol)))] + [j + 1 for j in slots])
        if count == 0:
            return(None)
        lids  = []
        for j in range(count):
            key = '{}{}]'.format(head, j)
            if j not in slots or m.value(key) == '':
                raise ValueError('{}: no file, and the lids of surfVols[{}] are {}'.format(key, vol, count))
            lids.append(VtxReader().read(self.__file(m.value(key), '.vtx')))
        return(lids)

    def __cavity_loads(self) -> set:
        """ the mechanic_nbc that are the walls of a cavity """
        return(set(self._mapper.value('cavities[{}].cavP'.format(i)) for i in range(self._mapper.count('cavities'))))

    def boundary_loads(self) -> list:
        """ boundary_loads() returns, for each mechanic_nbc that is not the wall of a
            cavity, a dict: name, faces, pressure (kPa), normal_stiffness and stiffness
            (kPa/mm), and reset: True when the rest of its normal springs moves to the
            loaded shape in a run with a circulation (nspring_config 1, nspring_update 1,
            see ElasticitySolver.reset_supports) """
        m, out = self._mapper, []
        walls  = self.__cavity_loads()
        for i in range(m.count('mechanic_nbc')):
            if i in walls:
                continue
            key    = 'mechanic_nbc[{}].'.format(i)
            config = m.value(key + 'nspring_config')
            # 2 switches the springs off during the loading
            if config not in (0, 1) and m.value(key + 'nspring_idx') >= 0:
                raise ValueError('{}nspring_config = {}: only 0 and 1 are provided'.format(key, config))
            load = {'name': m.value(key + 'name'), 'faces': self.__faces(key + 'surf_file'),
                    'pressure': m.value(key + 'pressure'), 'normal_stiffness': 0.0, 'stiffness': 0.0,
                    'reset': config == 1 and m.value('nspring_update') == 1}
            for which, target in (('nspring_idx', 'normal_stiffness'), ('spring_idx', 'stiffness')):
                spring = m.value(key + which)
                if spring >= 0:
                    if spring >= m.count('mechanic_bs'):
                        raise ValueError('{}{} = {}: there are {} mechanic_bs'.format(key, which, spring, m.count('mechanic_bs')))
                    # kPa/um in the file
                    load[target] = m.value('mechanic_bs[{}].value'.format(spring)) / UM_TO_MM
            out.append(load)
        return(out)

    def cavities(self) -> list:
        """ cavities() returns, for each cavity in the order of the file, a dict: name (LV,
            RV, LA, RA), faces of its lining, closed (True when the lining has no opening),
            pressure (kPa) at the beginning, lids (the rim nodes of each opening in order,
            from surfVols[].lid_vtx_file, or None) """
        m, out = self._mapper, []
        for i in range(m.count('cavities')):
            key   = 'cavities[{}].'.format(i)
            kind  = m.value(key + 'cav_type')
            if kind not in CAVITY_TYPES:
                raise ValueError('{}cav_type = {}: one of {}'.format(key, kind, CAVITY_TYPES))
            vol, wall = m.value(key + 'cavVol'), m.value(key + 'cavP')
            if vol >= m.count('surfVols') or wall >= m.count('mechanic_nbc'):
                raise ValueError('{}cavVol = {}, cavP = {}: there are {} surfVols and {} mechanic_nbc'.format(
                    key, vol, wall, m.count('surfVols'), m.count('mechanic_nbc')))
            lining = self.__faces('surfVols[{}].surf_file'.format(vol))
            loaded = self.__faces('mechanic_nbc[{}].surf_file'.format(wall))
            # the same faces, in any order and with any orientation
            if not np.array_equal(np.unique(np.sort(lining, axis=1), axis=0), np.unique(np.sort(loaded, axis=1), axis=0)):
                raise ValueError('{}: the surface of its volume (surfVols[{}]) and that of its pressure '
                                 '(mechanic_nbc[{}]) differ; gpuSolve uses one lining for both'.format(key, vol, wall))
            # the rims of its openings, in order (surfVols[].lid_vtx_file): None lets the
            # solver find them from the border of the lining
            lids  = self.__lids(vol)
            if lids is not None and is_closed(lining):
                raise ValueError('surfVols[{}]: lid files for a lining with no opening'.format(vol))
            out.append({'name': CAVITY_TYPES[kind], 'faces': lining, 'closed': is_closed(lining),
                        'pressure': m.value(key + 'p0_cav') * MMHG_TO_KPA, 'lids': lids})
        names = [cavity['name'] for cavity in out]
        if len(set(names)) != len(names):
            raise ValueError('cavities[].cav_type: a chamber is given twice ({})'.format(names))
        return(out)

    def circulation(self) -> dict:
        """ circulation() returns the configuration of CircAdapt for the cavities, or None
            without cavities (CVS_mode 0 or no cavity) """
        m = self._mapper
        if m.count('cavities') == 0 or m.value('CVS_mode') != 1:
            if m.count('cavities') > 0:
                raise ValueError('num_cavities = {} with CVS_mode = 0: gpuSolve couples the cavities to '
                                 'CircAdapt (CVS_mode 1)'.format(m.count('cavities')))
            return(None)
        from gpuSolve.physics.circulation.circadapt import DEFAULTS
        parameters = {}
        for key, (name, where, factor) in CIRCULATION_KEYS.items():
            if key not in m.assigned():
                continue
            value = m.value(key) * factor
            if where is None:
                parameters[name] = value
                continue
            current = list(parameters.get(name, DEFAULTS[name]))
            for position in (where if isinstance(where, tuple) else (where,)):
                position, multiplier = position if isinstance(position, tuple) else (position, 1.0)
                current[position] = value * multiplier
            parameters[name] = current
        cavities = self.cavities()
        return({'cavities': [cavity['name'] for cavity in cavities], 'parameters': parameters,
                'pressures': [cavity['pressure'] for cavity in cavities]})

    # ---- the active stress --------------------------------------------------------
    def active_stress_config(self) -> dict:
        """ active_stress_config() returns the scaling and the fractions of ActiveStress """
        m = self._mapper
        return({'scaling': ACTIVE_STRESS_MODES[m.value('active_stress_mode')],
                'fractions': (m.value('active_stress_percentage_f'), m.value('active_stress_percentage_s'),
                              m.value('active_stress_percentage_n'))})

    def tension_plugin_regions(self) -> dict:
        """ tension_plugin_regions() returns {imp_region index: parameters of its
            TanhStress}, with the defaults of the plugin and its plug_param """
        m, out = self._mapper, {}
        for index in range(m.count('imp_region')):
            names = m.region_plugins(index)
            if 'TanhStress' not in names:
                continue
            text  = m.value('imp_region[{}].plug_param'.format(index)).strip()
            lists = text.split(':') if len(text) > 0 else []
            mine  = lists[names.index('TanhStress')] if names.index('TanhStress') < len(lists) else ''
            values = dict(TENSION_PLUGINS['TanhStress'])
            for item, modifier in parse_im_param(mine, {}).items():
                if item not in values:
                    raise ValueError('imp_region[{}].plug_param: TanhStress has no parameter {}'.format(index, item))
                values[item] = apply_param_mod(values[item], modifier)
            out[index] = values
        return(out)

    def tension(self, tags: np.ndarray, elements: np.ndarray = None) -> dict:
        """ tension(tags,elements) returns the parameters of TanhTension, one value per
            element (Tpeak 0 where no imp_region has TanhStress), with VmThresh; None
            without TanhStress. With elements (their nodes, shape (nelem,k)), one value per
            node of each element: the reference computes the tension at the nodes, and a
            node takes the TanhStress of the highest-numbered imp_region among its
            elements. That rule is read from the output of the reference (the nodes of
            the ventricles that touch an atrium have the Tpeak of the atria), not from
            its source. """
        regions = self.tension_plugin_regions()
        if len(regions) == 0:
            return(None)
        assignment = self._mapper.tag_to_entry('imp_region', set(int(t) for t in np.unique(tags)))
        index      = np.array([assignment.get(int(t), -1) for t in tags])
        if elements is not None:
            elements = np.asarray(elements, dtype=np.int64)
            node     = np.full(int(elements.max()) + 1, -1, dtype=np.int64)
            np.maximum.at(node, elements.ravel(), np.repeat(index, elements.shape[1]))
            index    = node[elements]
        names      = [name for name in TENSION_PLUGINS['TanhStress'] if name not in ('ldOn', 'VmThresh')]
        first      = next(iter(regions.values()))
        for key in ('ldOn', 'VmThresh'):
            if len(set(values[key] for values in regions.values())) > 1:
                raise ValueError('imp_region[].plug_param: TanhStress {} differs between regions; gpuSolve has '
                                 'one value'.format(key))
        # an element (or node) of no TanhStress region has no tension: Tpeak 0
        entries = {int(entry): int(entry) for entry in np.unique(index)}
        config  = self.__element_values(entries, index, regions, dict(first, Tpeak=0.0), tuple(names))
        config['ldOn'] = int(first['ldOn'])
        config['VmThresh'] = first['VmThresh']
        return(config)
