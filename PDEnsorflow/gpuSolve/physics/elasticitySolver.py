#!/usr/bin/env python
"""
    ElasticitySolver: a hyperelastic solid in large deformations, at rest or in motion.

    Copyright 2022-2023 Cesare Corrado (c.corrado@imperial.ac.uk)
"""
import numpy as np
import tensorflow as tf
from gpuSolve.entities.functionspace import FunctionSpace
from gpuSolve.entities.triangulation import Triangulation
from gpuSolve.linearsolvers import AbstractPrecond, AMGPrecond, BlockPrecond, LUPrecond, MassSchur
from gpuSolve.matrices.nonlinearAssembler import NonlinearAssembler
from gpuSolve.physics.mechanics import (AbstractMaterial, ActiveStress, CavityVolume, ElementPressure, HyperelasticForm,
                                        PressureLoad, TimeScheme, TissueSupport)
from gpuSolve.physics.circulation import AbstractCirculation, CavityBorder
from gpuSolve.physics.nonlinearPhysics import NonlinearPhysics
from gpuSolve.nonlinearsolvers import BorderedNewton


class ElasticitySolver(NonlinearPhysics):
    """
    Class ElasticitySolver
    The unknown is the displacement and, when mixed is True (default), the
    pressure (see HyperelasticForm). All the loads and the imposed displacements
    are multiplied by one load factor; solve(load) goes from the present factor to
    the one asked in steps, shorter after a failure and longer after a success.

    Example: a beam clamped at one end, with a pressure on its lower face
        solver = ElasticitySolver({'kappa': None})
        solver.set_mesh(box_mesh((20, 4, 4), (10.0, 1.0, 1.0)))
        solver.set_material(NeoHooke({'mu': 2.0}))
        solver.impose(lambda x: x[:, 0] < 1.0e-9)
        solver.add_pressure(lambda x: x[:, 2] < 1.0e-9, 0.004)
        solver.solve()
        u = solver.displacement()

    advance(dt) goes on in time. With a density rho the solid has inertia (see TimeScheme);
    with rho = 0, the default, every step is an equilibrium. With time_scheme
    'generalized_alpha' the equations of a step hold between its two ends (the mid-point
    when rho_inf = 1); the displacement is that of the end, the pressure that of the time
    where the equations hold. The viscosity of the material, the damping of Rayleigh
    (mass_damping rho M + stiffness_damping K, with K the stiffness of the volume at the
    beginning of the step, with the active tension of the step) and the dashpots of add_support act in both cases. solve() finds a state of rest: it
    has none of these terms, and sets the velocity to zero.

    A circulation (set_circulation) joins the cavities of add_cavity to a model of zero
    dimension: their pressures become unknowns, found with the displacement by
    BorderedNewton, and the valves open and close (see CavityBorder).

    A contraction: advance(dt,calcium) follows the active stress in time too
        active = ActiveStress(LandTension(), {'fibres': mesh.Fibres()})
        solver.set_active_stress(active)
        for calcium in trace:
            solver.advance(1.0, calcium)
    """

    _LINE_SEARCH = 'energy'

    def __init__(self, config: dict = None):
        self._order : int            = 2
        self._mixed : bool           = True
        # bulk modulus; None for an incompressible material (mixed only)
        self._kappa : float          = 100.0
        # 'quadratic' or 'logarithmic', see HyperelasticForm
        self._volume_law : str       = 'quadratic'
        self._body_force : tuple     = None
        # density at rest, and viscosity of the material
        self._rho : float            = 0.0
        self._viscosity : float      = 0.0
        # damping of Rayleigh, C = mass_damping rho M + stiffness_damping K (1/ms and ms):
        # 0 (default) for none of them, which leaves the previous numerics unchanged
        self._mass_damping : float   = 0.0
        self._stiffness_damping : float = 0.0
        # damping of the fastest vibrations, from 0 (all) to 1 (none), and the method in
        # time with inertia, 'bossak' or 'generalized_alpha': see TimeScheme
        self._rho_inf : float        = 0.5
        self._time_scheme : str      = 'bossak'
        # the first increment of the load factor, and the smallest before solve
        # gives up
        self._load_step : float      = 1.0
        self._min_load_step : float  = 1.0e-3
        # element kernels compiled by XLA, with broadcast products (NonlinearAssembler):
        # 4 to 5 times faster assemblies on a large mesh, the same to rounding. False
        # (default) keeps the previous kernels, which need no compilation
        self._fused_kernels : bool   = False
        # the element arrays on the device for the whole run (NonlinearAssembler): no
        # copy to the device at every assembly, the same results; False (default)
        # sends each batch when it is integrated, the least device memory
        self._device_arrays : bool   = False
        # the precision of the V-cycle of 'amg': 'float64' (default) or 'float32' (opt-in:
        # the closed loop of a ventricle 66 s instead of 76 s, the same volume to 1e-6 mL;
        # GMRES may need more iterations at tight tolerances)
        self._amg_dtype : str        = 'float64'
        # with a circulation, start the solves of the columns of the cavities from those
        # of the last Newton iteration (see BorderedNewton); True by default (owner
        # decision, 29 December 2026: the closed loop of a ventricle 80 s instead of 100 s,
        # the same volume to 1e-6 mL); False from zero
        self._warm_columns : bool    = True
        # the start of the Newton method in a time step: 'constant' (default) the last
        # solution and cavity pressures; 'linear' their extrapolation from the last two
        # steps, closer to the solution when the motion is smooth. The Newton method
        # stops at toll_rel of its first residual, so a better start also gives a more
        # accurate solution. Only for steps without the generalized-alpha method
        self._predictor : str        = 'constant'
        # NonlinearPhysics._configure sees the attributes of this class too
        super().__init__(config)

        self._Material : AbstractMaterial = None
        self._Active : ActiveStress       = None
        self._Form : HyperelasticForm     = None
        self._pressures : list            = []
        self._supports : list             = []
        # the supports whose springs reset_supports moves to rest: (select, TissueSupport,
        # ElementPressure)
        self._resettable : list           = []
        # the force of the normal springs of those supports at their rest, and that rest
        # (nodes of field 0), after reset_supports
        self._rest_force : tf.Tensor      = None
        self._rest_u : np.ndarray         = None
        self._cavities : list             = []
        # the pressures given to add_cavity, those of a new mesh (set_mesh)
        self._given_pressures : list      = []
        self._Circulation : AbstractCirculation = None
        self._Border : CavityBorder       = None
        # the displacement at which the chambers of the circulation last had the volumes
        # of the cavities; None before the first step
        self._circulation_U : tf.Tensor   = None
        self._Scheme : TimeScheme         = None
        self._time : float                = 0.0
        self._load : float                = 0.0
        self._load_history : list         = []
        # the solution whose stretch the active tension has received
        self._settled : tf.Tensor         = None
        # during a step of the generalized-alpha method: af, the solution and the load
        # factor at its beginning, and the load factor at its end
        self._alpha_step : tuple          = None
        # tension and stretch at the end of the last step, for the generalized-alpha method:
        # the model may have changed since (PrescribedTension.set_tension)
        self._tension_start : tuple       = None
        # during a step with stiffness damping: K at its beginning (CSR), rate and v0
        self._damping : tuple             = None
        # the terms with the velocity and the acceleration in force (see _set_rates): a
        # failed step puts back those of the last one
        self._rates : tuple               = (0.0, 0.0, [])
        # the state of the equations at the end of the last step, for reaction(): the
        # unknowns they were solved for (w of the generalized-alpha method), the damping of
        # the step, the load factor there, the unknowns the step left, the load factors
        # of the cavities, the given pressures that acted (form, value) and af (see reaction);
        # after a solve, its equilibrium with af None
        self._solved : tuple              = None
        # the forces (load times pressure) of the given pressures at the end of the last
        # step or solve, or at the first set-up: with the generalized-alpha method w takes
        # the pressure between those and the new ones (see _between_pressures)
        self._pressure_start : list       = None
        # with the generalized-alpha method and an active stress: the state of the tension
        # model and the tension and stretch of the beginning of the last step, whose
        # interpolation gave the tension of w, and the af of the step (that of the next one
        # differs after a first step of implicit Euler; see reaction)
        self._solved_tension : tuple      = None
        # the solution, the cavity pressures (or None) and dt of the beginning of the
        # last step, for the linear predictor; None after solve or a failed step
        self._last_step : tuple           = None
        # the start of the next Newton method, when it is not the last solution
        self._prediction : tf.Tensor      = None
        # the cavity pressures before those of the prediction, given back by a failed try
        self._unpredicted : np.ndarray    = None
        # (_solved, the reactions of its equations) computed before a setter changed them
        self._kept_reactions : tuple      = None
        # True from set_mesh to the next set-up: the assembler is that of the old mesh,
        # also when the new mesh is the same object
        self._old_set_up : bool           = False
        # a space of order 1 of the present mesh, for the checks of the selections
        self._facet_space : FunctionSpace = None

    def Material(self) -> AbstractMaterial:
        """ Material() returns the material """
        return(self._Material)

    def set_material(self, material: AbstractMaterial):
        """ set_material(material) assigns the material; reaction() stays that of the
            last step or solve, with the old material, until the next one (see
            finalize_for_run) """
        self._Material      = material
        self._ready_for_run = False

    def set_U(self, U: tf.Tensor):
        """ set_U(U) assigns the vector of all the unknowns; the next step has no
            prediction (the linear one extrapolated from the last step to this U) """
        super().set_U(U)
        self._last_step = None

    def set_active_stress(self, active: ActiveStress):
        """ set_active_stress(active) adds the stress of the contracting fibres; reaction()
            stays that of the last step, with the old model, until the next one """
        # with the rates of the last step and the new tension, reaction() was neither the
        # step nor the new state (a free residual of 0.11)
        self._keep_reactions()
        self._Active        = active
        self._settled       = None
        # the tension of the last step was of the old model: reaction() gave it to the
        # new one (to None, or a state of another model) and failed
        self._solved_tension = None
        self._tension_start  = None
        self._ready_for_run = False

    def predictor(self) -> str:
        """ predictor() returns the start of the Newton method in a time step """
        return(self._predictor)

    def set_predictor(self, predictor: str):
        """ set_predictor(predictor) starts the Newton method of a time step from the last
            solution ('constant') or from its extrapolation from the last two steps
            ('linear') """
        if predictor not in ('constant', 'linear'):
            raise ValueError("ElasticitySolver: predictor is 'constant' or 'linear', not {}".format(predictor))
        self._predictor = predictor
        self._last_step = None

    def _takes_facets(self, select) -> bool:
        """ whether select takes a boundary facet of the present mesh (True without one) """
        if self._Domain is None or select is None:
            return(True)
        if self._facet_space is None or self._facet_space.Domain() is not self._Domain:
            self._facet_space = FunctionSpace(self._Domain, {'order': 1})
        return(self._facet_space.facet_nodes(select).shape[0] > 0)

    def _check_selection(self, select):
        """ refuses a selection that takes no boundary facet of the present mesh: kept, it
            made every later set-up fail, and nothing could remove it """
        if not self._takes_facets(select):
            raise ValueError('ElasticitySolver: the selection takes no boundary facet')

    def _drop_empty_selections(self):
        """ drops the pressures, supports and cavities that take no boundary facet of a
            new mesh, with a warning (they made every set-up fail) """
        count = len(self._pressures) + len(self._supports) + len(self._cavities)
        self._pressures  = [(select, load) for select, load in self._pressures if self._takes_facets(select)]
        self._supports   = [(select, support) for select, support in self._supports if self._takes_facets(select)]
        self._resettable = [item for item in self._resettable if self._takes_facets(item[0])]
        kept             = [k for k, cavity in enumerate(self._cavities) if self._takes_facets(cavity.selection())]
        self._cavities         = [self._cavities[k] for k in kept]
        self._given_pressures  = [self._given_pressures[k] for k in kept]
        count -= len(self._pressures) + len(self._supports) + len(self._cavities)
        if count > 0:
            print('WARNING: ElasticitySolver: {} pressures, supports or cavities take no boundary facet of the new mesh '
                  'and are dropped'.format(count))

    def add_pressure(self, select, pressure: float) -> PressureLoad:
        """ add_pressure(select,pressure) adds a pressure on the facets chosen by
            select; it follows the deformed surface. Returns the PressureLoad """
        self._check_selection(select)
        load = PressureLoad(pressure)
        self._pressures.append((select, load))
        self._ready_for_run = False
        return(load)

    def add_cavity(self, select, pressure: float = 0.0, config: dict = None) -> CavityVolume:
        """ add_cavity(select,pressure,config) adds a cavity whose lining is the facets chosen
            by select, closed at its openings, with a pressure that does the work pressure
            dV. config goes to CavityVolume. Returns the CavityVolume """
        self._check_selection(select)
        cavity = CavityVolume(select, config)
        cavity.set_pressure(pressure)
        self._cavities.append(cavity)
        self._given_pressures.append(pressure)
        self._ready_for_run = False
        return(cavity)

    def set_circulation(self, circulation: AbstractCirculation):
        """ set_circulation(circulation) joins the cavities, in the order of add_cavity, to
            the circulation. The pressures of the cavities are then unknowns of advance;
            solve keeps them as they are. The load factor multiplies them, as all the
            loads: it must not be 0 (advance(dt,load=1) the first time). During a step of
            the generalized-alpha method they act with the load factor of the end of the
            step, the other loads with that of w: with a load that changes during the step
            the two differ. CircAdapt starts from its own 'pressures' (0 by default): when
            solve loads the cavities first, give it the same ones. """
        self._Circulation   = circulation
        self._ready_for_run = False

    def Circulation(self) -> AbstractCirculation:
        """ Circulation() returns the circulation, or None """
        return(self._Circulation)

    def cavity_pressures(self) -> np.ndarray:
        """ cavity_pressures() returns the pressure of every cavity """
        return(np.array([cavity.pressure() for cavity in self._cavities]))

    def cavities(self) -> list:
        """ cavities() returns the CavityVolume of add_cavity """
        return(self._cavities)

    def cavity_volumes(self) -> np.ndarray:
        """ cavity_volumes() returns the volume of every cavity at the present solution """
        self._require_ready()
        return(np.array([cavity.volume(self.displacement()) for cavity in self._cavities]))

    def add_support(self, select, config: dict, resettable: bool = False) -> TissueSupport:
        """ add_support(select,config,resettable) puts a viscoelastic tissue on the facets
            chosen by select; config holds stiffness, damping, normal_stiffness,
            normal_damping. With resettable True (default False), reset_supports can move
            the rest of its normal springs. Returns the TissueSupport """
        self._check_selection(select)
        support = TissueSupport(config)
        self._supports.append((select, support))
        if resettable:
            self._resettable.append((select, support, None))
        self._ready_for_run = False
        return(support)

    def reset_supports(self):
        """ reset_supports() moves the rest of the normal springs of the supports added
            with resettable True to the present displacement u, and keeps their force as
            a pressure that follows the surface, one value per element behind the support:
                p_e = k (1/A) int_facet u . cof(F) N dA
            with k the normal stiffness, A the area at rest and cof(F) = J F^-T (the mean
            on its facets for an element with several). The reference simulator does so
            after the loading of a run with a circulation (nspring_update 1), and so does
            this formula: the force it keeps is not that of the springs, but k (u . N) A r^2
            for a facet whose area grew by r (2.07 times the spring force at a dilation of
            0.2, 1.22 at 0.05), and p_e is one value per element where the spring varies
            along the facet. Called again, it adds the pressure of the
            stretch of the springs since their last rest (u - rest in p_e). Order 1,
            3D. reaction() keeps the equations of the last step or solve. """
        self._require_ready()
        if len(self._resettable) == 0:
            return
        self._keep_reactions()
        space = self._spaces[0]
        if self._order != 1 or space.space_dim() != 3:
            raise ValueError('ElasticitySolver: reset_supports needs order 1 in 3D')
        u, X  = self.displacement(), space.coordinates()
        x     = X + u
        rest_u = np.zeros_like(u) if self._rest_u is None else self._rest_u
        nelem = space.element_nodes().shape[0]
        # the force of the normal springs at u from no rest (the term of the last rest is
        # in both), which their new rest takes away
        with_springs = self._Assembler.reactions(self._U)
        stiffness    = [support.normal_stiffness() for _, support, _ in self._resettable]
        try:
            for _, support, _ in self._resettable:
                support.set_normal_stiffness(0.0)
            without  = self._Assembler.reactions(self._U)
        finally:
            # an error left the springs with no normal stiffness
            for (_, support, _), k in zip(self._resettable, stiffness):
                support.set_normal_stiffness(k)
        # the new values first, given together at the end: an error in between left the
        # rest of the springs moved without their pressure
        new_values   = []
        for (select, support, pressure), k in zip(self._resettable, stiffness):
            facets = space.boundary_facets()
            owner  = space.facet_owner()
            keep   = np.asarray(select(np.mean(X[facets], axis=1)), dtype=bool)
            facets, owner = facets[keep], owner[keep]
            # the outer area vectors, at rest and deformed: the vertex opposite to the
            # facet tells the orientation of its vertices
            opposite = space.element_nodes()[owner[:, 0], owner[:, 1]]
            rest     = 0.5 * np.cross(X[facets[:, 1]] - X[facets[:, 0]], X[facets[:, 2]] - X[facets[:, 0]])
            sign     = np.sign(np.sum(rest * (np.mean(X[facets], axis=1) - X[opposite]), axis=1))
            area     = sign[:, None] * 0.5 * np.cross(x[facets[:, 1]] - x[facets[:, 0]], x[facets[:, 2]] - x[facets[:, 0]])
            # u is linear and cof(F) N dA constant on a facet of order 1
            p        = k * np.sum(np.mean((u - rest_u)[facets], axis=1) * area, axis=1) / np.linalg.norm(rest, axis=1)
            total    = np.zeros(nelem)
            count    = np.zeros(nelem)
            np.add.at(total, owner[:, 0], p)
            np.add.at(count, owner[:, 0], 1.0)
            values   = pressure.values().copy()
            values[count > 0] += total[count > 0] / count[count > 0]
            new_values.append((pressure, values))
        for pressure, values in new_values:
            pressure.set_values(values)
        self._rest_force = with_springs - without
        self._rest_u     = u
        self._Assembler.update_element_data()

    def support_pressures(self) -> list:
        """ support_pressures() returns the ElementPressure of every support added with
            resettable True (None before finalize_for_run) """
        return([pressure for _, _, pressure in self._resettable])

    def _support_rest(self, U: tf.Tensor) -> tf.Tensor:
        """ minus the force of the resettable normal springs at their rest (reset_supports);
            zero before """
        if self._rest_force is None:
            return(tf.zeros((1, 1), dtype=U.dtype))
        return(-self._rest_force)

    def _setup_problem(self):
        if self._Material is None:
            raise ValueError('ElasticitySolver: no material; call set_material')
        field        = FunctionSpace(self._Domain, {'order': self._order})
        field        = FunctionSpace(self._Domain, {'order': self._order, 'ncomp': field.space_dim()})
        self._spaces = [field]
        if self._mixed:
            if self._order != 2:
                raise ValueError('ElasticitySolver: the mixed formulation needs order 2')
            self._spaces.append(FunctionSpace(self._Domain, {'order': 1}))
        self._Form      = HyperelasticForm(self._Material, {'kappa': self._kappa, 'mixed': self._mixed,
                                                            'body_force': self._body_force, 'rho': self._rho,
                                                            'viscosity': self._viscosity, 'volume_law': self._volume_law,
                                                            'mass_damping': self._mass_damping})
        if self._Scheme is None:
            self._Scheme = TimeScheme(self._rho > 0.0, self._rho_inf, self._time_scheme)
        if self._Active is not None:
            # at rest, without calcium, until the first call of advance
            if self._settled is None:
                one = np.ones((self._Active.nelem(), 1))
                self._Active.Tension().start(0.0 * one, one)
            self._Form.set_active_stress(self._Active)
        self._Assembler = NonlinearAssembler(self._spaces, self._Form, {'quad_degree': self._quad_degree, 'batch_mb': self._batch_mb,
                                                                       'fused_kernels': self._fused_kernels,
                                                                       'device_arrays': self._device_arrays})
        for select, form in self._pressures + self._supports:
            self._Assembler.add_boundary_form(form, select)
        if len(self._resettable) > 0:
            nelem = field.element_nodes().shape[0]
            self._resettable = [(select, support, ElementPressure(nelem) if pressure is None else pressure)
                                for select, support, pressure in self._resettable]
            for select, _, pressure in self._resettable:
                self._Assembler.add_boundary_form(pressure, select)
            self._Assembler.add_global_term(self._support_rest)
        for cavity in self._cavities:
            cavity.setup(self._spaces[0])
            self._Assembler.add_boundary_form(cavity.lining_load(), cavity.select())
            if cavity.openings() > 0:
                self._Assembler.add_global_term(cavity.cap_residual, cavity.cap_jacobian)
        if self._stiffness_damping != 0.0:
            self._Assembler.add_global_term(self._damping_force)
        self._set_load(self._load)

    def _damping_force(self, U: tf.Tensor) -> tf.Tensor:
        """ stiffness_damping K v, with K the stiffness at the beginning of the step and v
            the velocity of the configuration of the equations; its derivative is in the
            Jacobian (set_jacobian_addition). Zero outside a step in time. K of the
            beginning keeps the term linear in the step, but at large motion its change
            over the step makes the scheme of first order (a cantilever: orders 1.1 to 1.2
            against 1.8 to 2.1 without it; 2.0 at small amplitude); K holds the tangent of
            the active tension advanced to the end of the step """
        if self._damping is None:
            return(tf.zeros((1, 1), dtype=U.dtype))
        K, rate, v0 = self._damping
        first       = self._spaces[0].size()
        # K is zero outside the block of the displacement (stiffness_values): the whole
        # vector, pressure included, gives K_uu v_u in the rows of the displacement. The
        # rows of the displacement alone made the mixed form fail at the first step
        v           = rate * U + v0
        return(self._stiffness_damping * tf.raw_ops.SparseMatrixMatMul(a=K, b=v)[:first])

    def _begin_damping(self, rate: float, v0: tf.Tensor):
        """ freezes the stiffness at the displacement of the beginning of the step: the
            damping is linear in the step, and its derivative is exact. The stiffness is the
            one of the volume, material and geometric, without the loads of the boundary """
        if self._stiffness_damping == 0.0 or rate == 0.0:
            return
        values        = self._Assembler.stiffness_values(self._U)
        K             = self._Assembler.matrix(values)
        self._damping = (K._matrix, rate, tf.zeros_like(self._U) if v0 is None else v0)
        self._Assembler.set_jacobian_addition(self._stiffness_damping * rate * values)

    def _end_damping(self):
        self._damping = None
        self._Assembler.set_jacobian_addition(None)

    def finalize_for_run(self):
        """ finalize_for_run() builds the spaces, the assembler and the solvers; a second
            one keeps the equations of the last step (rates, pressures of w), and
            reaction() stays that of the last step or solve, with the equations of before:
            a pressure, a support or a cavity added after it changed it (0.24 at a clamp) """
        if self._Circulation is not None:
            # before the set-up: one that failed here was marked ready, without the border,
            # and the next advance ran without the circulation
            if self._nonlinear_solver != 'newton':
                raise ValueError('ElasticitySolver: a circulation needs the Newton solver')
            if len(self._cavities) != self._Circulation.ncavities():
                raise ValueError('ElasticitySolver: {} cavities and a circulation for {}'.format(
                    len(self._cavities), self._Circulation.ncavities()))
        self._keep_reactions()
        # the pressures stay in the cavities; those of w of the last step were in the border
        old          = self._Border
        super().finalize_for_run()
        self._old_set_up = False
        if self._pressure_start is None:
            # the pressures of the beginning of the first step
            self._pressure_start = self._pressure_forces()
        # the new form has no rates: reaction() lost the inertia and the damping of the
        # last step (a free residual of 1.3e-2)
        self._set_rates(*self._rates)
        try:
            self._Border = None
            if self._Circulation is not None:
                self._Border = CavityBorder(self._cavities, self._Circulation, self._Assembler.free_mask())
                self._Border.setup(self._spaces[0].size(), np.zeros(self._spaces[0].size()))
                if old is not None and old.Circulation() is self._Circulation and old.size() == len(self._cavities):
                    # a second set-up of the same circulation: the solid and the circulation are
                    # where the last step left them. The rest volumes put in the chambers were
                    # 187 mm3 off until the next step; and with _circulation_U dropped, that
                    # step forgot the pressures of w, which a failure did not give back (a
                    # free residual of 0.65)
                    if old.last_w() is not None:
                        self._Border.commit(old.last_w())
                else:
                    self._Circulation.set_cavity_volumes(self._Border.rest())
                    self._circulation_U = None
                solver = BorderedNewton(self._Assembler, self._LinearSolver,
                                        {'toll': self._toll, 'toll_rel': self._toll_rel, 'linear_toll': self._linear_toll,
                                         'adaptive_toll': self._adaptive_toll, 'warm_columns': self._warm_columns,
                                         'maxiter': self._maxiter, 'line_search_on': self._LINE_SEARCH, 'verbose': self._verbose})
                # the energy of the solid: solve(), with no border, is Newton's with it (the
                # residual search failed four load steps of a bending cantilever); the bordered
                # step uses its own merit search for any choice but 'none'
                self._NonlinearSolver = solver
        except BaseException as err:
            # the solver of the parent was marked ready: the next advance ran without the
            # circulation, with a plain Newton method
            self._ready_for_run = False
            print(f"Unexpected {err=}, {type(err)=}")
            raise

    def _new_preconditioner(self, fixed: np.ndarray) -> AbstractPrecond:
        if self._preconditioner == 'lu':
            primal = LUPrecond()
        else:
            if self._amg_dtype not in ('float64', 'float32'):
                raise ValueError("ElasticitySolver: amg_dtype is 'float64' or 'float32', not {}".format(self._amg_dtype))
            primal = AMGPrecond({'dtype': {'float64': tf.float64, 'float32': tf.float32}[self._amg_dtype], 'block_size': self._spaces[0].ncomp(),
                                 'near_nullspace': self.rigid_modes()})
        if not self._mixed:
            return(primal)
        scale = 1.0 / self._Material.shear_modulus() + (0.0 if self._kappa is None else 1.0 / self._kappa)
        # the uniform expansion costs no energy in the displacement block: the stiffness
        # against it comes from the pressure. Where only planes of symmetry hold the body
        # that block is singular, its LU factors are round-off, and one solve in three
        # failed. From 1e-8 to 1e-2 none does; 1e-6 adds no iteration to a clamped beam
        return(BlockPrecond(self._spaces[0].size(), primal, MassSchur(self._spaces[1], scale), {'shift': 1.0e-6}))

    def rigid_modes(self) -> np.ndarray:
        """ rigid_modes() returns the rigid motions of the mesh, one per column: the
            multigrid preconditioner must represent them """
        dim = self._spaces[0].ncomp()
        x   = self._spaces[0].coordinates()[:, :dim]
        x   = (x - np.mean(x, axis=0)) / np.max(np.ptp(x, axis=0))
        B   = [np.tile(np.eye(dim)[i], (x.shape[0], 1)) for i in range(dim)]
        for i in range(dim):
            for j in range(i):
                rotation       = np.zeros_like(x)
                rotation[:, i] = x[:, j]
                rotation[:, j] = -x[:, i]
                B.append(rotation)
        return(np.stack(B, axis=-1).reshape(-1, len(B)))

    def _set_load(self, load: float):
        self._Form.set_load(load)
        for _, pressure in self._pressures:
            pressure.set_load(load)
        # the pressures of the cavities joined to the circulation are unknowns, those that
        # it sees: during a step of the generalized-alpha method they act with the load
        # factor of the end of the step, not that of w. With that of w the first step from
        # load 0 to 1 at rho_inf = 1 applied half of them, and the circulation received
        # twice the pressure that the solid felt (0.599 where it is 0.300)
        cavity_load = load
        if self._alpha_step is not None and self._Border is not None:
            cavity_load = self._alpha_step[3]
        for cavity in self._cavities:
            cavity.set_load(cavity_load)

    def _pressure_forms(self) -> list:
        """ the forms whose pressure the user gives (set_pressure): those of add_pressure,
            and the cavities without a circulation (with one their pressures are unknowns) """
        forms = [pressure for _, pressure in self._pressures]
        if self._Circulation is None:
            forms += list(self._cavities)
        return(forms)

    def _pressure_forces(self) -> list:
        """ (form, load times pressure) of the given pressures now, and of every cavity:
            one that becomes given (no circulation) starts from the pressure it had """
        forms = [pressure for _, pressure in self._pressures] + list(self._cavities)
        return([(form, self._load * form.pressure()) for form in forms])

    def _between_pressures(self, af: float, old: float, new: float) -> list:
        """ (form, pressure) that gives the force of w to the given pressures, with the
            load factor of w (1 - af) new + af old: (1 - af) new p + af F_start, with F_start
            the force of the beginning of the step (generalized-alpha: Chung and Hulbert,
            J. Appl. Mech. 60 (1993) 371). The value of the end of the step at w made the
            method first order with a pressure that changes (10 times the error at dt 0.05).
            An unchanged force keeps its pressure; a pressure added since has no force at
            the beginning (it acted at w with its value of the end: 1.17e-2 away) """
        load    = (1.0 - af) * new + af * old
        start   = [] if self._pressure_start is None else self._pressure_start
        between = []
        for form in self._pressure_forms():
            p     = form.pressure()
            force = next((value for other, value in start if other is form), None if self._pressure_start is None else 0.0)
            if force is None or force == old * p or load == 0.0:
                between.append((form, p))
            else:
                between.append((form, ((1.0 - af) * new * p + af * force) / load))
        return(between)

    def _guess(self, dofs: np.ndarray, values: np.ndarray) -> tf.Tensor:
        """ initial guess with the new imposed displacements. Written in the nodes of
            the boundary alone they would crush the elements behind it: the first
            correction, linear in the displacement, carries them inside. """
        # the prediction serves the first try only: after a failure the next one starts
        # from the last solution
        base = self._U if self._prediction is None else self._prediction
        self._prediction = None
        jump = np.zeros((self._Assembler.size(), 1))
        jump[dofs, 0] = values - base.numpy()[dofs, 0]
        top  = np.max(np.abs(jump)) if jump.shape[0] > 0 else 0.0
        if top == 0.0:
            return(base)
        # J jump, by a difference: the columns of the imposed unknowns are not in
        # the matrix
        h      = 1.0e-7 * float(np.max(np.ptp(self._spaces[0].coordinates(), axis=0))) / top
        R      = self._Assembler.residual(base)
        Jjump  = (self._Assembler.residual(base + h * jump) - R) / h
        return(base + jump + self._NonlinearSolver.linear_correction(base, R + Jjump))

    def solve(self, load: float = 1.0) -> bool:
        """ solve(load) brings the solid to the equilibrium under load times the
            loads; returns False, with the last equilibrium found, if it cannot. The
            function of an imposed displacement receives the load as its time. A solve
            that fails or is stopped before it moves the solid keeps the velocity and the
            reactions of before (they went: the velocity of a run became 0) """
        self._require_ready()
        self._keep_reactions()
        before = (self._U, self._rates, self._Scheme.state(), self._solved, self._solved_tension,
                  self._last_step, self._kept_reactions)
        try:
            found = self._solve(load)
        except BaseException:
            self._give_back(before)
            self._keep_solve(False, before[0])
            raise
        if not found:
            self._give_back(before)
        self._keep_solve(found, before[0])
        return(found)

    def _keep_solve(self, found: bool, U: tf.Tensor):
        """ the equations of the equilibrium a solve reached, also when it stopped after
            some load steps (the solid moved): the start of the pressures of the next step
            (stale, a tip 8% away at rho_inf = 1) and, for reaction(), its given pressures
            and tension (set_pressure after a solve moved the reaction by 1.0e-2) """
        if not found and self._U is U:
            return
        self._pressure_start = self._pressure_forces()
        self._solved         = (self._U, self._damping, self._load, self._U, [cavity.load() for cavity in self._cavities],
                                [(form, form.pressure()) for form in self._pressure_forms()], None)
        self._solved_tension = None if self._Active is None else (self._Active.Tension().state(), None, 0.0)

    def _give_back(self, before: tuple):
        """ the state of before a solve that did not move the solid """
        U, rates, scheme, solved, solved_tension, last_step, kept = before
        if self._U is not U:
            return
        self._set_rates(*rates)
        self._Scheme.set_state(scheme)
        self._solved, self._solved_tension, self._last_step, self._kept_reactions = solved, solved_tension, last_step, kept

    def _solve(self, load: float) -> bool:
        """ the solve of solve() """
        # a solve that keeps U (no iteration) has the equations of now
        self._kept_reactions = None
        self._set_rates(0.0, 0.0, [])
        self._Scheme.reset()
        self._last_step = None
        # the equations of the last step are not those of this equilibrium: with 0
        # Newton iterations U stayed the same object and reaction() was the one of the step
        self._solved         = None
        self._solved_tension = None
        if self._Active is not None:
            # a tension changed since the last step (set_tension): the assembler sees it
            # only after update_element_data (a tip 0.26 where it is 0.70)
            self._Assembler.update_element_data()
        return(self._find(load))

    def _set_rates(self, rate: float, accel: float, known: list):
        """ the terms with the velocity and the acceleration, see TimeScheme """
        self._rates = (rate, accel, known)
        self._Form.set_rates(rate, accel)
        for _, support in self._supports:
            support.set_rate(rate)
        self._Assembler.set_old_states(known)

    def _first_target(self, load: float) -> float:
        """ the load factor of the first try of _find(load) """
        step   = float(np.copysign(min(abs(self._load_step), abs(load - self._load)), load - self._load))
        target = self._load + step
        if abs(load - target) < 1.0e-9 * max(abs(load), 1.0) or (load - target) * step < 0.0:
            target = load
        return(target)

    def _residual_under(self, load: float) -> float:
        """ the norm of the residual at the last solution under the load factor load """
        self._set_load(load)
        try:
            return(float(tf.norm(self._Assembler.residual(self._U))))
        finally:
            self._set_load(self._load)

    def _find(self, load: float, time: float = None) -> bool:
        """ the solution under load times the loads, reached in steps of the load """
        solver = self._NonlinearSolver
        step   = float(np.copysign(min(abs(self._load_step), abs(load - self._load)), load - self._load))
        again  = self._load == load
        try:
            return(self._find_steps(load, time, step, again))
        except BaseException as err:
            # the loads stayed at the target of the attempt, and a reference residual
            # set for it would be used by the next solve
            self._set_load(self._load)
            solver.set_reference_residual(None)
            print(f"Unexpected {err=}, {type(err)=}")
            raise

    def _find_steps(self, load: float, time: float, step: float, again: bool) -> bool:
        """ the steps of the load of _find """
        solver = self._NonlinearSolver
        while again or self._load != load:
            again  = False
            target = self._load + step
            if abs(load - target) < 1.0e-9 * max(abs(load), 1.0) or (load - target) * step < 0.0:
                target = load
            self._set_load(target)
            pressures = None if self._Border is None else self._Border.values()
            if self._prediction is not None and self._unpredicted is not None:
                # the try from the prediction: the next one starts from the last solution,
                # with the pressures of before the prediction (it took the predicted ones)
                pressures = self._unpredicted
            predicted = self._prediction is not None
            new    = solver.solve(self._guess(*self._imposed_values(target if time is None else time, target)))
            if self._verbose:
                print('load {:.5f}: {} in {} iterations'.format(target, 'converged' if solver.converged() else 'failed',
                                                                solver.niters()), flush=True)
            if solver.converged():
                self._U    = new
                self._load = target
                self._load_history.append((target, solver.niters(), sum(solver.linear_history())))
                if solver.niters() <= 6:
                    step *= 1.5
            else:
                self._set_load(self._load)
                if pressures is not None:
                    # the next try starts from the last solution, its pressures too (they
                    # stayed at the last iterate of the failed one)
                    self._Border.set_values(pressures)
                if predicted:
                    # the try from the prediction failed: one more at the same load, from
                    # the last solution (with a constant load the step of the load is 0, and
                    # the step failed at once)
                    again = True
                    continue
                step *= 0.5
                if abs(step) < self._min_load_step:
                    print('WARNING: ElasticitySolver stopped at load {:.5f} of {:.5f}'.format(self._load, load))
                    return(False)
        return(True)

    def advance(self, dt: float, calcium: np.ndarray = None, load: float = None) -> bool:
        """ advance(dt,calcium,load) advances by dt the active tension and the solid, with
            its inertia if rho is not zero. calcium (uM) is the one at the end of the step: a
            number, or one value per point of the mesh. load changes the load factor. The
            first call starts the tension at rest with that calcium. LandTension needs dt in
            ms. The function of an imposed displacement receives time(), and the load
            factor multiplies it. Returns False, with everything back at the beginning of
            the step, if there is no solution: try a smaller dt.
        """
        self._require_ready()
        if self._solved is None or self._solved[3] is not self._U:
            # the reactions of a solve or of a state given with set_U, before the step
            # changes the tension: a step that failed left those of the new tension (a
            # free residual of 0.33)
            self._keep_reactions()
        kept = self._step_state()
        try:
            done = self._advance(dt, calcium, load)
            if done:
                self._pressure_start = self._pressure_forces()
            return(done)
        except BaseException as err:
            # an error in a step (a singular factor, a circulation that cannot be
            # integrated) or an interruption (KeyboardInterrupt) left it half done: the
            # tension one step ahead of the solid
            self._set_step_state(kept)
            print(f"Unexpected {err=}, {type(err)=}")
            raise

    def _step_state(self) -> tuple:
        """ what a step changes, for _set_step_state """
        tension     = None if self._Active is None else (self._Active.Tension().state(), self._Active.interpolation())
        # the pressures of w of the last step and the state that the circulation follows
        # change once the circulation took the step: an error after it (settle) gave a
        # free residual of 1.34
        circulation = None if self._Circulation is None or self._Border is None else (
            self._Circulation.state(), self._Border.values(), self._Border.last_w(), self._circulation_U)
        return((self._U, self._load, self._time, self._rates, self._solved, self._solved_tension, self._settled,
                self._tension_start, self._last_step, self._Scheme.state(), tension, circulation))

    def _set_step_state(self, state: tuple):
        """ gives back a _step_state() """
        (self._U, self._load, self._time, rates, self._solved, self._solved_tension, self._settled,
         self._tension_start, self._last_step, scheme, tension, circulation) = state
        self._set_rates(*rates)
        self._set_load(self._load)
        self._Scheme.set_state(scheme)
        self._alpha_step = None
        self._prediction = None
        # an error between the start of the damping, of the target or of the predicted
        # pressures and the try of the step: the next solve kept the damping force (a tip
        # 22% away) and the reference residual
        self._unpredicted = None
        if self._Assembler is not None:
            self._end_damping()
        if self._NonlinearSolver is not None:
            self._NonlinearSolver.set_reference_residual(None)
        if circulation is not None:
            self._Circulation.set_state(circulation[0])
            self._Border.set_values(circulation[1])
            if circulation[2] is None:
                self._Border.forget()
            else:
                self._Border.commit(circulation[2])
            self._circulation_U = circulation[3]
        if tension is not None:
            self._Active.Tension().set_state(tension[0])
            self._Active.set_interpolation_state(tension[1])
            self._Assembler.update_element_data()

    def _advance(self, dt: float, calcium: np.ndarray, load: float) -> bool:
        """ the step of advance() """
        if self._Active is None:
            if (self._rho == 0.0 and self._viscosity == 0.0 and self._stiffness_damping == 0.0
                    and not any(form.viscous() for _, form in self._supports)):
                raise ValueError('ElasticitySolver: no active stress, density or viscosity: nothing depends on the time; use solve')
            self._solved_tension = None
            before = (self._U, self._load)
            begin  = self._step_beginning(dt)
            if self._advance_solid(dt, load):
                self._last_step = begin
                return(True)
            self._U, self._load = before
            self._set_load(self._load)
            return(False)
        tension = self._Active.Tension()
        # a failed step keeps the equations of the last one (reaction)
        kept_tension         = self._solved_tension
        self._solved_tension = None
        npt     = np.asarray(self._Domain.Pts()).shape[0]
        points  = self._Assembler.interpolate(np.broadcast_to(np.asarray(0.0 if calcium is None else calcium).reshape(-1), npt))
        between = self._Scheme.method() == 'generalized_alpha'
        # the beginning of the step, before a start: a first step that failed left the
        # model started with its calcium, and the next one did not start it again (a tip
        # 36 times that of a new run after a failed step of 20 ms)
        prior   = (tension.state(), self._settled, self._tension_start)
        if self._settled is None:
            tension.start(points, self.stretch())
            self._tension_start = None
        elif self._settled is not self._U:
            # solve() was called in between
            tension.settle(self.stretch())
            self._tension_start = None
        self._settled = self._U
        if between and self._tension_start is None:
            self._tension_start = self._tension_now()
        start   = self._tension_start
        before  = (tension.state(), self._U, self._load)
        begin   = self._step_beginning(dt)
        tension.advance(dt, points)
        # the af of this step: after it alpha_f() is that of the next one
        af      = self._Scheme.alpha_f()
        if between:
            self._Active.set_interpolation(af, *start)
        self._Assembler.update_element_data()
        done    = self._advance_solid(dt, load)
        # the tension of the equations solved (that of w, before settle), for reaction():
        # without it a set_tension then a failed step changed the reaction of the last
        # step with Bossak or without inertia (a free residual of 3.0)
        solved  = (tension.state(), start if between else None, af if between else 0.0)
        if between:
            # alpha = 0 gives the tension of the end of the step, for solve
            self._Active.set_interpolation(0.0, *start)
        if not done:
            state, self._U, self._load = before
            # the state before the start too: the one started at the calcium of the failed
            # step acted in a solve() before the next step (113 kPa, a tip of -0.16 for 0)
            tension.set_state(prior[0])
            self._settled, self._tension_start = prior[1], prior[2]
            self._Assembler.update_element_data()
            self._set_load(self._load)
            self._solved_tension = kept_tension
            return(False)
        tension.settle(self.stretch())
        self._Assembler.update_element_data()
        self._settled   = self._U
        self._last_step = begin
        if between:
            self._tension_start  = self._tension_now()
        self._solved_tension = solved
        return(True)

    def _step_beginning(self, dt: float) -> tuple:
        """ the solution, the cavity pressures (None without a circulation) and dt of the
            beginning of a step """
        return((self._U, None if self._Border is None else self._Border.values(), dt))

    def _predicted(self, dt: float) -> tuple:
        """ (solution, cavity pressures) at the end of a step of dt from the present
            ones, extrapolated linearly from the last step; None for either one that has
            no prediction """
        if self._predictor != 'linear' or self._last_step is None:
            return((None, None))
        U, pressures, last = self._last_step
        if U is self._U or U.shape != self._U.shape:
            return((None, None))
        ratio = dt / last
        new   = self._U + ratio * (self._U - U)
        if pressures is None or self._Border is None:
            return((new, None))
        now   = self._Border.values()
        return((new, now + ratio * (now - pressures)))

    def _tension_now(self) -> tuple:
        """ the tension and the stretch of the present solution, at the quadrature points """
        tension = self._Active.Tension()
        stretch = self.stretch()
        data    = {name: tf.constant(value, dtype=tf.float64) for name, value in tension.point_data().items()}
        return((tension.tension(tf.constant(stretch, dtype=tf.float64), data, False)[0].numpy(), stretch))

    def _advance_solid(self, dt: float, load: float) -> bool:
        """ the step in time of the displacement, with the circulation if there is one """
        if self._Border is None:
            return(self._advance_alone(dt, load))
        if (self._load if load is None else load) == 0.0:
            raise ValueError('ElasticitySolver: the load factor is 0 and multiplies the cavity pressures; give load=1 to advance')
        circulation = self._Circulation
        if self._circulation_U is not self._U:
            # the solid moved without the circulation (solve, such as the loading of the
            # cavities, or set_U): its chambers take the volumes of the cavities, on which
            # their areas depend, and so the flows through their valves. Between steps the
            # two volumes follow the same flows.
            circulation.set_cavity_volumes(self.cavity_volumes())
            self._Border.forget()
        start       = (self._U, self._load, circulation.state(), self._Border.values(), self._Scheme.state())
        # an attempt that converged before check() changed the valves left its rates and
        # its equations: a failure puts back those of the last step (reaction() had a free
        # residual of 0.62 with them)
        kept        = (self._rates, self._solved)
        self._NonlinearSolver.set_border(self._Border)
        try:
            # one try for each state of the valves, and one more
            for _ in range(2**(2 * len(self._cavities)) + 1):
                self._Border.begin_step(self._U, dt, self._Scheme.alpha_f())
                circulation.begin_step(self._time, dt)
                time = self._time
                if not self._advance_alone(dt, load):
                    break
                pressures = self._Border.end_pressures()
                if circulation.check(pressures):
                    circulation.finish_step(pressures)
                    self._Border.commit(self._Border.values())
                    self._Border.set_values(pressures)
                    self._circulation_U = self._U
                    return(True)
                # solve again from the beginning, with the valves that check has set
                self._U, self._load, self._time = start[0], start[1], time
                self._set_load(self._load)
                self._Scheme.set_state(start[4])
                self._Border.set_values(start[3])
            self._U, self._load = start[0], start[1]
            self._set_load(self._load)
            self._Scheme.set_state(start[4])
            circulation.set_state(start[2])
            self._Border.set_values(start[3])
            self._set_rates(*kept[0])
            self._solved = kept[1]
            return(False)
        finally:
            self._NonlinearSolver.set_border(None)

    def set_mesh(self, mesh: Triangulation):
        """ set_mesh(mesh) assigns the mesh; the solid starts again at rest, at time 0
            and load 0: the displacement, the velocity, the acceleration, the rest of the
            springs (reset_supports) and the state of the active tension of the old mesh
            are dropped with it (the pressures of the springs, sized for the old one,
            stopped finalize_for_run; a mesh of the same size kept the old displacement).
            The cavities take again the pressures given to add_cavity (solve loaded the
            new mesh with the last pressure of the old run). A circulation keeps its state:
            give a new one with set_circulation to start it again. """
        super().set_mesh(mesh)
        # also for the same object: set_Pts moved its nodes
        self._facet_space = None
        self._drop_empty_selections()
        for cavity, pressure in zip(self._cavities, self._given_pressures):
            cavity.set_pressure(pressure)
        self._U             = None
        if self._Active is not None:
            # the clock of a tension that start() does not set (TanhTension kept running)
            self._Active.Tension().restart()
        # those of the old mesh (a set_U before the set-up kept them, 0.005 away)
        self._kept_reactions = None
        self._old_set_up     = True
        self._Scheme        = None
        self._solved        = None
        self._solved_tension = None
        self._pressure_start = None
        self._resettable    = [(select, support, None) for select, support, _ in self._resettable]
        self._rest_force    = None
        self._rest_u        = None
        self._circulation_U = None
        # the cavity pressures of the old run stay with it
        self._Border        = None
        self._settled       = None
        self._tension_start = None
        self._last_step     = None
        self._rates         = (0.0, 0.0, [])
        self._time          = 0.0
        self._load          = 0.0
        self._load_history  = []

    def reaction(self, select) -> np.ndarray:
        """ reaction(select) returns the total force, one value per component, that the
            conditions imposed on a part of the boundary exert on the solid. After a step
            in time it is that of the equations of the step: those of w with the
            generalized-alpha method (at u_new, with the rates and the pressure of w, the
            force had the wrong sign with rho_inf = 1), with the damping of the stiffness
            (left out before), and the pressures and the activation of the step. For a
            state given with set_U after a step, those equations at that state (at its w:
            w + (1 - af) (U - u_new)); with the rates of w at U the same state gave a clamp
            force 0.20 away """
        # after a setter, the forms of the new set-up (the old assembler had the old model)
        self._require_ready()
        nodes = self._spaces[0].boundary_nodes(select)
        R     = self._solved_residual()[:self._spaces[0].size()].numpy()
        return(np.sum(R.reshape(-1, self._spaces[0].ncomp())[nodes], axis=0))

    def _keep_reactions(self):
        """ keeps the reactions of the equations of the last step, or of the last solve
            (keyed on U), before a set-up or a setter changes them; a later step or solve
            drops them (another _solved, another U) """
        if self._Assembler is None or self._U is None or self._old_set_up or self._spaces[0].Domain() is not self._Domain:
            # nothing solved yet, or a new mesh (also the same object) with the assembler
            # of the old one (a state given before its set-up took the reactions of the old
            # mesh, 0.005 away)
            return
        if self._solved is not None and self._solved[3] is self._U:
            self._kept_reactions = (self._solved, self._solved_residual())
        else:
            # after a solve, or a state given with set_U after a step (nothing was kept:
            # a failed step and a new material moved the reaction by 1.0 and 0.41)
            self._kept_reactions = (self._U, self._solved_residual())

    def _solved_residual(self) -> tf.Tensor:
        """ the residual without the imposed values of the equations last solved: zero on
            the free unknowns, the reactions on the fixed ones """
        solved = self._solved is not None and self._solved[3] is self._U
        if not solved and self._kept_reactions is not None and self._kept_reactions[0] is self._U:
            return(self._kept_reactions[1])
        if solved and self._kept_reactions is not None and self._kept_reactions[0] is self._solved:
            return(self._kept_reactions[1])
        if self._solved is None or self._solved[3].shape != self._U.shape:
            # nothing solved in time since the last solve: the equations of now
            return(self._Assembler.reactions(self._U))
        w, damping, load, end, cavity_loads, acting, af = self._solved
        # a solve has no step: no w of its own, and the cavity pressures of w in the
        # border are those of the last step
        stepped = af is not None
        if not solved and stepped and af != 0.0:
            # a state given after a step of the generalized-alpha method: its w, the
            # pressure being that of w
            first = self._spaces[0].size()
            w     = tf.concat([w[:first] + (1.0 - af) * (self._U[:first] - end[:first]), self._U[first:]], axis=0)
        elif not solved:
            w     = self._U
        # what is changed is given back, also after an interruption (the tension of w
        # stayed, and the next solve gave a tip of -0.26 where it is -0.88)
        kept    = self._damping
        cavity  = None
        if stepped and self._Border is not None and self._Border.last_w() is not None:
            cavity = self._Border.values()
        tension = None
        if self._solved_tension is not None:
            tension         = self._Active.Tension()
            now             = tension.state()
            state, start, a = self._solved_tension
        given   = [(form, form.pressure()) for form, _ in acting]
        try:
            self._damping = damping
            self._set_load(load)
            for cavity_form, cavity_load in zip(self._cavities, cavity_loads):
                cavity_form.set_load(cavity_load)
            # the given pressures of the step: a set_pressure after it changed its
            # reaction (5.0e-3), and a failed step kept the change
            for form, value in acting:
                form.set_pressure(value)
            if cavity is not None:
                # the cavity pressures of w, which the step solved for
                self._Border.set_values(self._Border.last_w())
            if tension is not None:
                # the tension of w: that of the end of the step gave a clamp force 0.67
                # away (af times the change of the tension times the area)
                tension.set_state(state)
                if start is not None:
                    # the af of the step: alpha_f() is that of the next one, 1/3 instead of 0
                    # after a first step of implicit Euler (a free residual of 1.6e-2)
                    self._Active.set_interpolation(a, *start)
                self._Assembler.update_element_data()
            return(self._Assembler.reactions(w))
        finally:
            self._damping = kept
            self._set_load(self._load)
            for form, value in given:
                form.set_pressure(value)
            if cavity is not None:
                self._Border.set_values(cavity)
            if tension is not None:
                tension.set_state(now)
                if start is not None:
                    self._Active.set_interpolation(0.0, *start)
                self._Assembler.update_element_data()

    def _advance_alone(self, dt: float, load: float) -> bool:
        """ the step in time of the displacement, the cavity pressures being given """
        load                = self._load if load is None else load
        af                  = self._Scheme.alpha_f()
        previous            = self._rates
        rate, v0, accel, a0 = self._Scheme.start(dt, self._U)
        self._set_rates(rate, accel, [v0, a0])
        self._begin_damping(rate, v0)
        try:
            done = self._advance_rated(dt, load, af)
        finally:
            self._end_damping()
        if not done:
            # the equations of the last step stay those of reaction(): with the rates of
            # the failed one, it gave another force (a free residual of 0.04)
            self._set_rates(*previous)
        return(done)

    def _advance_rated(self, dt: float, load: float, af: float) -> bool:
        """ the step in time, once the rates are set """
        if af == 0.0:
            guess, pressures = self._predicted(dt)
            if guess is not None:
                # the Newton method stops at toll_rel of its first residual: from a
                # prediction that target would be tighter, and the better start would
                # buy accuracy instead of iterations. The target stays the one from the
                # last solution, as without the prediction (and in the reference
                # simulator). The rates of the step are set: this is that residual, under
                # the load of the first try (at the old one a ramp of the load had a tighter
                # target). New imposed displacements are left out: the start without the
                # prediction also has a linear correction for them, one more solve
                self._NonlinearSolver.set_reference_residual(self._residual_under(self._first_target(load)))
                if pressures is not None:
                    # the pressures of the beginning are kept by begin_step already
                    self._unpredicted = self._Border.values()
                    self._Border.set_values(pressures)
            self._prediction = guess
            try:
                found = self._find(load, self._time + dt)
            finally:
                self._prediction  = None
                self._unpredicted = None
            if not found:
                return(False)
            self._Scheme.finish(self._U)
            self._solved = (self._U, self._damping, self._load, self._U, [cavity.load() for cavity in self._cavities],
                            [(form, form.pressure()) for form in self._pressure_forms()], 0.0)
        else:
            # the unknown is w = (1 - af) u_new + af u_old, under the load factor between
            self._alpha_step = (af, self._U, self._load, load)
            between = self._between_pressures(af, self._load, load)
            given   = [(form, form.pressure()) for form, _ in between]
            try:
                for form, value in between:
                    form.set_pressure(value)
                found = self._find((1.0 - af) * load + af * self._load, self._time + dt)
            finally:
                self._alpha_step = None
                for form, value in given:
                    form.set_pressure(value)
            if not found:
                return(False)
            w       = self._U
            # the end of the step for the displacement; the pressure is that of w
            first   = self._spaces[0].size()
            self._U = tf.concat([self._Scheme.finish(w)[:first], w[first:]], axis=0)
            # _find left the load factor of w
            self._solved = (w, self._damping, self._load, self._U, [cavity.load() for cavity in self._cavities],
                            between, af)
            self._load = load
            self._set_load(load)
        self._time += dt
        return(True)

    def _field_ncomp(self) -> int:
        """ the components of the displacement: the dimension of the present mesh """
        if self._Domain is None:
            return(None)
        known = super()._field_ncomp()
        return(known if known is not None else FunctionSpace(self._Domain, {'order': 1}).space_dim())

    def _present_time(self) -> float:
        """ the time at which a condition is checked at the set-up """
        return(self._time)

    def _imposed_values(self, time: float, factor: float) -> tuple:
        """ the imposed unknowns and their values; during a step of the generalized-alpha
            method those of w, for the load factor of w """
        if self._alpha_step is None:
            return(super()._imposed_values(time, factor))
        af, old, old_load, _ = self._alpha_step
        dofs, values         = super()._imposed_values(time, (factor - af * old_load) / (1.0 - af))
        return(dofs, (1.0 - af) * values + af * old.numpy()[dofs, 0])

    def set_velocity(self, velocity: np.ndarray):
        """ set_velocity(velocity) sets the velocity of the nodes of space(), shape
            (nnodes,ncomp), before the first step """
        self._require_ready()
        V = np.zeros((self._Assembler.size(), 1))
        V[:self._spaces[0].size(), 0] = np.asarray(velocity, dtype=np.float64).ravel()
        self._Scheme.reset(tf.constant(V))

    # ---- results ------------------------------------------------------------
    def time(self) -> float:
        """ time() returns the time reached by advance """
        return(self._time)

    def velocity(self) -> np.ndarray:
        """ velocity() returns the velocity of the nodes of space(), shape (nnodes,ncomp) """
        return(self._nodal(self._Scheme.velocity()))

    def acceleration(self) -> np.ndarray:
        """ acceleration() returns the acceleration of the nodes of space(), zero without
            inertia. It is of first order in time, the displacement and the velocity of second;
            with the mid-point rule (generalized_alpha, rho_inf = 1) it is the one at the
            middle of the last step, of second order there """
        return(self._nodal(self._Scheme.acceleration()))

    def _nodal(self, V: tf.Tensor) -> np.ndarray:
        field = self._spaces[0]
        if V is None:
            return(np.zeros((field.nnodes(), field.ncomp())))
        return(V[:field.size()].numpy().reshape(-1, field.ncomp()))

    def load(self) -> float:
        """ load() returns the load factor of the present solution """
        return(self._load)

    def stretch(self) -> np.ndarray:
        """ stretch() returns the stretch of the contracting fibres at the quadrature
            points, shape (nelements,npoints) """
        # traced with the fused kernels only: on a small mesh the tracing costs more
        # than it saves
        return(self._Assembler.evaluate(self._stretch_at, self._U, traced=self._Assembler.fused_kernels()))

    def _stretch_at(self, fields: list, data: dict) -> tf.Tensor:
        """ the stretch of the contracting fibres from the fields, the same object at
            every call, as evaluate(traced=True) requires """
        return(self._Form.stretch(fields[0][1], data))

    def load_history(self) -> list:
        """ load_history() returns (load, nonlinear iterations, linear iterations)
            of every converged step """
        return(self._load_history)

    def displacement(self) -> np.ndarray:
        """ displacement() returns the displacement of the nodes of space() """
        return(self.field(0))

    def pressure(self) -> np.ndarray:
        """ pressure() returns the pressure unknown of the mixed formulation at the mesh
            points, the multiplier of the volume term, positive in tension: the mean Cauchy
            stress of the volumetric part only. An active stress and the terms of a
            material in C (the fibres of HolzapfelOgden) add their own trace (a free cube
            contracting at 0.5 kPa has a Cauchy stress of 0 and a pressure of -T l / (3 J)) """
        if not self._mixed:
            raise ValueError('ElasticitySolver: the pressure is an unknown of the mixed formulation only')
        return(self.field(1)[:, 0])

    def deformed_points(self) -> np.ndarray:
        """ deformed_points() returns the position of the mesh points, shape (npt,3) """
        x        = np.array(self._Domain.Pts(), dtype=np.float64)
        u        = self.displacement()[:x.shape[0]]
        x[:, :u.shape[1]] += u
        return(x)
