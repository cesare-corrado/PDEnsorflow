#!/usr/bin/env python
"""
    MechanicsRunner: runs the mechanics that a parameter file describes (mechDT > 0):
    the deformation of the mesh under its materials, its boundary conditions, the active
    tension of its fibres and the pressures of its cavities, joined to CircAdapt.

    The tension of TanhStress is a function of the activation time of each element. As in
    the reference simulator, that time is the upward crossing of VmThresh by the potential
    of the cell model of imp_region, with the stimuli of the file; the deformation does not
    act on the potential, so the activation is found first, by a monodomain run of the
    same parameters on the elements of the intracellular phys_region (the myocardium),
    and the mechanics follows. The run of the potential is written in the folder
    `activation` of the output. As in the reference, the tension of an element is the
    mean of the tensions of its nodes, each with its own activation time and the
    TanhStress of its region (MechanicsMapper.tension); with length dependence (ldOn 1)
    an element has the mean time of its nodes, as each node would need its own stretch.

    Output, in simID:
      * u.igb: the displacement of the nodes (um, vec3f), every spacedt;
      * cavities.dat: time (ms), then pressure (mmHg) and volume (mL) of each cavity;
      * the potential of the activation run, in activation/.

    Copyright 2022-2023 Cesare Corrado (c.corrado@imperial.ac.uk)
"""
import os
import re
import time

import numpy as np

from gpuSolve.carp_compatibility.mechanicsmapper import UM_TO_MM, MechanicsMapper, boundary_facets, face_selector, faces_inside
from gpuSolve.entities.triangulation import Triangulation
from gpuSolve.IO.readers import LatReader, VtxReader
from gpuSolve.IO.writers import IGBWriter
from gpuSolve.physics import ElasticitySolver
from gpuSolve.physics.circulation import CircAdapt
from gpuSolve.physics.mechanics import ActiveStress, PrescribedTension, TanhTension

MMHG_KPA : float = 0.133322368
# the name of the detector of the activation run, and so of its file init_acts_<ID>.dat
ACTIVATION_ID : str = 'tanh_activation'


class MechanicsRunner:
    """
    class MechanicsRunner: builds and runs the mechanics of a ParameterMapper.
    """

    def __init__(self, config: dict = None):
        self._mapper                   = None
        self._mechanics : MechanicsMapper = None
        self._solver : ElasticitySolver = None
        self._mesh : Triangulation     = None
        self._tags : np.ndarray        = None
        self._outdir : str             = None
        self._writer : IGBWriter       = None
        self._activation : np.ndarray  = None
        self._cavity_names : list      = []
        self._elapsed : float          = 0.0
        self._verbose : bool           = True
        if config is not None:
            for attribute in self.__dict__.keys():
                if attribute[1:] in config.keys():
                    setattr(self, attribute, config[attribute[1:]])

    # ---- accessors ------------------------------------------------------------
    def mapper(self):
        """ mapper() returns the ParameterMapper """
        return(self._mapper)

    def set_mapper(self, mapper):
        """ set_mapper(mapper) assigns the resolved ParameterMapper """
        self._mapper    = mapper
        self._mechanics = MechanicsMapper(mapper)

    def solver(self) -> ElasticitySolver:
        """ solver() returns the ElasticitySolver, after build() """
        return(self._solver)

    def outdir(self) -> str:
        """ outdir() returns the output directory """
        return(self._outdir)

    def activation(self) -> np.ndarray:
        """ activation() returns the activation times of TanhTension (ms): of the nodes
            of each element, shape (nelem,4), or of each element (ldOn 1); None without
            TanhStress """
        return(self._activation)

    def elapsed(self) -> float:
        """ elapsed() returns the time of the loop of run() (s) """
        return(self._elapsed)

    # ---- build ----------------------------------------------------------------
    def build(self):
        """ build() reads the mesh, finds the activation times and sets up the solver """
        try:
            m  = self._mapper
            mm = self._mechanics
            mm.check()
            self._outdir = m.value('simID')
            os.makedirs(self._outdir, exist_ok=True)
            mesh = Triangulation()
            mesh.readMesh(m.value('meshname'))
            self._tags = np.asarray(mesh.Elems()['Tetras'][:, 4], dtype=np.int64)
            mm.check_solid(self._tags)
            fibres     = mesh.Fibres()
            material   = mm.material(self._tags, fibres)
            # the solid works in mm
            micrometres = np.array(mesh.Pts(), dtype=np.float64)
            mesh.set_Pts(micrometres * UM_TO_MM)
            self._mesh   = mesh
            solver       = ElasticitySolver(mm.solver_config(self._tags))
            solver.set_mesh(mesh)
            solver.set_material(material)
            points       = mesh.Pts()
            for nodes, comps, values in mm.dirichlet():
                solver.impose(nodes, values, comps)
            circulation = mm.circulation()
            tetrahedra  = mesh.Elems()['Tetras']
            loads       = mm.boundary_loads()
            cavities    = mm.cavities()
            # every surface before the activation run, which may take long: a lining was
            # refused only after it. The boundary is built once for all of them
            boundary    = boundary_facets(tetrahedra)
            for surface in loads + cavities:
                self.__check_faces(tetrahedra, surface['faces'], surface['name'] or 'a mechanic_nbc', boundary)
            for load in loads:
                select = face_selector(points, load['faces'])
                if load['pressure'] != 0.0:
                    solver.add_pressure(select, load['pressure'])
                if load['normal_stiffness'] != 0.0 or load['stiffness'] != 0.0:
                    # the reference moves the rest of the normal springs after the loading
                    # only in a run with a circulation
                    reset = load['reset'] and load['normal_stiffness'] != 0.0 and circulation is not None
                    solver.add_support(select, {'normal_stiffness': load['normal_stiffness'], 'stiffness': load['stiffness']},
                                       resettable=reset)
                    if reset:
                        m.add_note('the normal springs of {} rest at the loaded shape after the loading, their force '
                                   'kept as a pressure per element (nspring_update 1)'.format(load['name'] or 'a mechanic_nbc'))
            self.__set_active_stress(solver, fibres, micrometres)
            for cavity in cavities:
                # a lining with openings is closed by caps for its volume; one without (the
                # valve planes and the caps of the veins are tissue) needs none
                # the lids of the file close the openings as given (two valves in one hole)
                solver.add_cavity(face_selector(points, cavity['faces']), cavity['pressure'],
                                  {'caps': not cavity['closed'], 'lids': cavity['lids']})
                self._cavity_names.append(cavity['name'])
            if circulation is not None:
                solver.set_circulation(CircAdapt(circulation))
            solver.finalize_for_run()
            self._solver = solver
            self.__open_output()
        except Exception as err:
            print(f"Unexpected {err=}, {type(err)=}")
            raise

    def __set_active_stress(self, solver: ElasticitySolver, fibres: np.ndarray, micrometres: np.ndarray):
        """ TanhStress from the activation run, or the constant active stress """
        mm, nelem = self._mechanics, self._tags.shape[0]
        config    = mm.active_stress_config()
        config['fibres'] = None if fibres is None else np.asarray(fibres, dtype=np.float64)[:, :3]
        if any(fraction != 0.0 for fraction in config['fractions'][1:]):
            config['sheets'] = np.asarray(fibres, dtype=np.float64)[:, 3:6]
        constant  = self._mapper.value('constant_active_stress')
        elements  = np.asarray(self._mesh.Elems()['Tetras'][:, :4], dtype=np.int64)
        tanh      = mm.tension(self._tags)
        nodal     = tanh is not None and not tanh['ldOn']
        if nodal:
            tanh  = mm.tension(self._tags, elements)
        elif tanh is not None:
            self._mapper.add_note('TanhStress ldOn = 1: the tension of an element is the one at the mean '
                                  'activation time of its nodes; the reference takes the mean of the tensions '
                                  'of its nodes')
        if tanh is None and constant == 0.0:
            return
        if config['fibres'] is None:
            raise ValueError('active stress: the mesh has no fibres (.lon)')
        if tanh is None:
            # a stress, not a force per unit of area: no division by the stretch
            config['scaling'] = 'constant'
            solver.set_active_stress(ActiveStress(PrescribedTension(constant, nelem), config))
            return
        threshold, cycle = tanh.pop('VmThresh'), self.__cycle()
        self._activation = self.__activation_times(threshold, micrometres, fibres, cycle, nodal)
        tanh.update({'activation': self._activation, 'cycle': cycle})
        solver.set_active_stress(ActiveStress(TanhTension(nelem, tanh), config))

    def __cycle(self) -> float:
        """ the length of the cycle of the stimuli (ms): their bcl when they repeat, 0 for
            one beat. TanhTension repeats the twitch with it """
        cycles = set()
        for props, _ in self._mapper.stimuli():
            if props['nstim'] > 1:
                cycles.add(props['period'])
        if len(cycles) > 1:
            raise ValueError('stim[].ptcl.bcl: the stimuli repeat with different cycles {}; the activation '
                             'of TanhStress needs one'.format(sorted(cycles)))
        return(cycles.pop() if len(cycles) == 1 else 0.0)

    # ---- the activation run ---------------------------------------------------
    def __activation_times(self, threshold: float, micrometres: np.ndarray, fibres: np.ndarray, cycle: float,
                           nodal: bool) -> np.ndarray:
        """ the activation times of the nodes of each element (nodal) or of each element:
            a monodomain run on the myocardium, with a detector of the upward crossing of
            threshold, for one cycle """
        from gpuSolve.carp_compatibility.parametermapper import ParameterMapper
        from gpuSolve.carp_compatibility.simulationrunner import SimulationRunner
        m        = self._mapper
        elements = np.asarray(self._mesh.Elems()['Tetras'][:, :4], dtype=np.int64)
        _, tags  = m.intracellular_region()
        tissue   = np.ones(elements.shape[0], dtype=bool) if tags is None else np.isin(self._tags, sorted(tags))
        if not np.any(tissue):
            raise ValueError('the intracellular phys_region has no element: no activation for TanhStress')
        nodes    = np.unique(elements[tissue])
        local    = -np.ones(micrometres.shape[0], dtype=np.int64)
        local[nodes] = np.arange(nodes.shape[0])
        folder   = os.path.join(self._outdir, 'activation')
        os.makedirs(folder, exist_ok=True)
        prefix   = os.path.join(folder, 'myocardium')
        self.__write_mesh(prefix, micrometres[nodes], local[elements[tissue]], self._tags[tissue],
                          None if fibres is None else np.asarray(fibres)[tissue])
        store    = m.store()
        store['meshname'] = prefix
        store['simID']    = folder
        store['mechDT']   = '0'
        self.__drop_solid(store)
        first    = min([props['tstart'] for props, _ in m.stimuli()] + [m.value('tend')])
        if cycle > 0.0:
            store['tend'] = repr(min(m.value('tend'), first + cycle))
        for index, (_, geometry) in enumerate(m.stimuli()):
            if 'vtx_file' in geometry:
                old  = VtxReader().read(geometry['vtx_file'])
                kept = local[old][local[old] >= 0]
                name = os.path.join(folder, 'stim_{}.vtx'.format(index))
                with open(name, 'w') as fvtx:
                    fvtx.write('{}\nintra\n'.format(kept.shape[0]) + ''.join('{}\n'.format(n) for n in kept))
                key = 'stim[{}].elec.vtx_file'.format(index)
                store[key if key in store else 'stimulus[{}].vtx_file'.format(index)] = name
        count = m.count('lats')
        store['num_LATs'] = str(count + 1)
        store.update({'lats[{}].ID'.format(count): ACTIVATION_ID, 'lats[{}].threshold'.format(count): repr(threshold),
                      'lats[{}].mode'.format(count): '0', 'lats[{}].all'.format(count): '0',
                      'lats[{}].method'.format(count): '1'})
        ep = ParameterMapper()
        ep.resolve(store)
        if self._verbose:
            print('activation: monodomain on {} of {} elements, to {} ms'.format(
                int(np.count_nonzero(tissue)), elements.shape[0], ep.value('tend')), flush=True)
        runner = SimulationRunner({'verbose': self._verbose})
        runner.set_mapper(ep)
        runner.build()
        runner.run()
        lat    = LatReader().read(os.path.join(folder, 'init_acts_{}.dat'.format(ACTIVATION_ID)), nodes.shape[0])
        times  = np.full(micrometres.shape[0], -1.0)
        times[nodes] = lat
        mine   = times[elements]
        if nodal:
            # a node that never activated has no tension, nor has an element out of the
            # myocardium (also one whose nodes all lie on it)
            out = np.where((mine < 0.0) | ~tissue[:, None], np.inf, mine)
            late = int(np.count_nonzero(np.all(mine < 0.0, axis=1) & tissue))
            if late > 0:
                m.add_note('{} element(s) of the myocardium have no node that activated: no tension there'.format(late))
            return(out)
        # out of the myocardium, also an element whose nodes all lie on it
        never  = np.any(mine < 0.0, axis=1) | ~tissue
        out    = np.where(never, np.inf, np.mean(mine, axis=1))
        # an element out of the myocardium, or with a node that never activated, has no
        # tension
        late   = int(np.count_nonzero(np.any(mine < 0.0, axis=1) & tissue))
        if late > 0:
            m.add_note('{} element(s) of the myocardium have a node that never activated: no tension there'.format(late))
        return(out)

    def __drop_solid(self, store: dict):
        """ the phys_region of the solid out of the store of the activation run, the
            others renumbered: without mechanics, type 2 would be the eikonal """
        from gpuSolve.carp_compatibility.parametermapper import PHYSREG_MECHANICS
        m     = self._mapper
        kept  = [i for i in range(m.count('phys_region'))
                 if m.value('phys_region[{}].ptype'.format(i)) != PHYSREG_MECHANICS]
        if len(kept) == m.count('phys_region'):
            return
        entry = re.compile(r'^phys_region\[(\d+)\]\.(.*)$')
        moved = {}
        for key in list(store.keys()):
            match = entry.match(key)
            if match is not None:
                value = store.pop(key)
                index = int(match.group(1))
                if index in kept:
                    moved['phys_region[{}].{}'.format(kept.index(index), match.group(2))] = value
        store.update(moved)
        store['num_phys_regions'] = str(len(kept))

    @staticmethod
    def __write_mesh(prefix: str, pts: np.ndarray, elems: np.ndarray, tags: np.ndarray, fibres: np.ndarray):
        """ the .pts, .elem and .lon files of a mesh of tetrahedra, for the monodomain """
        with open(prefix + '.pts', 'w') as fpts:
            fpts.write('{}\n'.format(pts.shape[0]))
            np.savetxt(fpts, pts, fmt='%.6f')
        with open(prefix + '.elem', 'w') as felem:
            felem.write('{}\n'.format(elems.shape[0]))
            np.savetxt(felem, np.column_stack([elems, tags]), fmt='Tt %d %d %d %d %d')
        if fibres is not None:
            # the fibre alone: the conductivity of the monodomain needs no sheet
            fibres = np.reshape(np.asarray(fibres, dtype=np.float64), (elems.shape[0], -1))[:, :3]
            with open(prefix + '.lon', 'w') as flon:
                flon.write('1\n')
                np.savetxt(flon, fibres, fmt='%.8f')

    @staticmethod
    def __check_faces(tetrahedra: np.ndarray, faces: np.ndarray, name: str, boundary: tuple):
        """ refuses a surface with faces that are not on the boundary of the mesh """
        inside = faces_inside(tetrahedra, faces, boundary)
        if inside > 0:
            raise ValueError('{}: {} of its {} faces are not on the boundary of the mesh'.format(name, inside, len(faces)))

    # ---- run ------------------------------------------------------------------
    def __frames(self) -> tuple:
        """ the steps of the run, the steps between two frames of u.igb, and the frames:
            the header of u.igb and the loop of run must agree. A frame every spacedt in
            the header and one every round(spacedt/mechDT) steps in the loop gave 11 frames
            in the header and 6 in the file (tend 10, mechDT 2, spacedt 1) """
        dt        = self._mechanics.dt()
        # never past tend, where the activation is not known; the frames at the nearest
        # step, halves up (round() takes halves to even: spacedt 3 and 5 both gave 4 ms
        # with mechDT 2, and tend 7 ran to 8 ms)
        steps     = int(np.floor(self._mapper.value('tend') / dt + 1.0e-9))
        per_frame = max(1, int(np.floor(self._mapper.value('spacedt') / dt + 0.5)))
        return(steps, per_frame, steps // per_frame + 1)

    def __open_output(self):
        m                    = self._mapper
        dt                   = self._mechanics.dt()
        steps, per_frame, nt = self.__frames()
        if abs(steps * dt - m.value('tend')) > 1.0e-9 * max(1.0, m.value('tend')):
            m.add_note('tend = {} is not a multiple of mechDT = {}: the mechanics stops at {} ms'.format(m.value('tend'), dt, steps * dt))
        if abs(per_frame * dt - m.value('spacedt')) > 1.0e-9 * max(1.0, m.value('spacedt')):
            m.add_note('spacedt = {} is not a multiple of mechDT = {}: u.igb has a frame every {} ms'.format(m.value('spacedt'), dt, per_frame * dt))
        self._writer = IGBWriter({'fname': os.path.join(self._outdir, 'u.igb'), 'nt': nt,
                                  'nx': self._mesh.Pts().shape[0], 'dim_t': (nt - 1) * per_frame * dt,
                                  'units_t': 'ms', 'units': 'um', 'type': 'vec3f'})

    def __frame(self):
        self._writer.imshow(np.reshape(self._solver.displacement() / UM_TO_MM, (-1,)))

    def run(self):
        """ run() brings the solid to the loads of the beginning (in steps), then advances
            to tend; writes the displacement every spacedt and the cavities every step """
        try:
            m, solver = self._mapper, self._solver
            dt        = self._mechanics.dt()
            steps, per_frame, _ = self.__frames()
            then      = time.time()
            if not solver.solve(1.0):
                raise ValueError('mechanics: no equilibrium under the loads of the beginning')
            solver.reset_supports()
            self.__frame()
            table     = [self.__cavity_row(0.0)]
            for step in range(1, steps + 1):
                if not solver.advance(dt, load=1.0):
                    raise ValueError('mechanics: no equilibrium at t = {} ms; try a smaller mechDT'.format(step * dt))
                table.append(self.__cavity_row(step * dt))
                if step % per_frame == 0:
                    self.__frame()
                if self._verbose and step % max(1, int(round(m.value('timedt') / dt))) == 0:
                    print('  t = {:9.3f} ms  Newton {}  {}'.format(step * dt, solver.NonlinearSolver().niters(),
                                                                     self.__cavity_text(table[-1])), flush=True)
            self._elapsed = time.time() - then
            self.__write_cavities(table)
            self._writer.wait()
            if self._verbose:
                print('mechanics, elapsed: {:f} sec'.format(self._elapsed), flush=True)
        except Exception as err:
            print(f"Unexpected {err=}, {type(err)=}")
            raise

    def __cavity_row(self, t: float) -> list:
        if len(self._cavity_names) == 0:
            return([t])
        # kPa to mmHg, mm^3 to mL
        return([t] + list(np.asarray(self._solver.cavity_pressures()) / MMHG_KPA)
               + list(np.asarray(self._solver.cavity_volumes()) * 1.0e-3))

    def __cavity_text(self, row: list) -> str:
        k = len(self._cavity_names)
        return('  '.join('{} {:6.1f} mmHg {:6.1f} mL'.format(name, row[1 + i], row[1 + k + i])
                         for i, name in enumerate(self._cavity_names)))

    def __write_cavities(self, table: list):
        if len(self._cavity_names) == 0:
            return
        header = 't_ms ' + ' '.join('p_{}_mmHg'.format(n) for n in self._cavity_names) + ' ' \
            + ' '.join('V_{}_mL'.format(n) for n in self._cavity_names)
        np.savetxt(os.path.join(self._outdir, 'cavities.dat'), np.array(table), header=header, fmt='%.6f')
