#!/usr/bin/env python
"""
    NavierStokesSolver: incompressible flow on a fixed mesh, viscous or not.

    Copyright 2022-2023 Cesare Corrado (c.corrado@imperial.ac.uk)
"""
import numpy as np
import tensorflow as tf
from gpuSolve.entities.functionspace import FunctionSpace
from gpuSolve.entities.triangulation import Triangulation
from gpuSolve.linearsolvers import AbstractPrecond, AMGPrecond, BlockPrecond, LUPrecond
from gpuSolve.matrices.nonlinearAssembler import NonlinearAssembler
from gpuSolve.physics.fluids import NavierStokesForm, PCDSchur, PressureBoundary, SlipWall
from gpuSolve.physics.nonlinearPhysics import NonlinearPhysics


class NavierStokesSolver(NonlinearPhysics):
    """
    Class NavierStokesSolver
    Velocity of order 2 and pressure of order 1 (Taylor-Hood). step() advances the
    flow by dt; solve_steady() finds the steady flow. mu = 0 solves the Euler
    equations: use add_slip_wall, or impose the normal component of the velocity
    alone, on the walls, and give graddiv a value (about 0.1 times a velocity times
    a length): without viscosity nothing else limits the error that the pressure
    makes on the divergence. On a steady vortex the error at t = 2 is 0.9 without it
    and 0.003 with graddiv = 0.1 and cs = 0.1.

    The default preconditioner, 'amg', suits the time steps: the iterations do not
    grow with the mesh. It fails for a steady flow where convection dominates
    (Reynolds 500 in a cavity): use 'lu', or advance in time to the steady state.
    'lu' factorises the velocity block only. Around an obstacle in a much larger
    domain both fail, for a steady flow and for time steps in which the fluid
    crosses many of the smallest cells. 'direct' factorises the whole matrix, on
    the host: one iteration per solve, for 2D problems.

    A boundary without a condition is open: its normal stress is zero, or
    given by impose_pressure. If there is none, the pressure is defined up to a
    constant, and this class sets it to zero at one inner mesh point.

    The fluid must not enter through an open boundary: the steady problem can then
    have no solution, and Newton wanders at a small residual. Around an obstacle,
    impose the velocity also where the stream runs along the boundary. There start
    from the stream (set_initial_condition): from a fluid at rest Newton fails.

    Example: the lid-driven cavity at Reynolds 100
        solver = NavierStokesSolver({'mu': 0.01})
        solver.set_mesh(box_mesh((32, 32)))
        solver.impose(None)
        solver.impose(lambda x: x[:, 1] > 1.0 - 1.0e-9, (1.0, 0.0))
        solver.solve_steady()
        u, p = solver.velocity(), solver.pressure()
    """

    def __init__(self, config: dict = None):
        # see NavierStokesForm
        self._rho : float             = 1.0
        self._mu : float              = 1.0
        self._convection : str        = 'skew'
        self._cs : float              = 0.0
        self._graddiv : float         = 0.0
        self._symmetric_stress : bool = True
        self._body_force : tuple      = None
        self._dt : float              = 0.01
        # 1 implicit Euler, 2 BDF2 (the first step is implicit Euler)
        self._time_order : int        = 2
        # the element arrays on the device for the whole run (NonlinearAssembler): no copy
        # at every assembly, the same results (5 to 7% of a step on a GPU, 96k unknowns);
        # False (default) sends each batch when it is integrated, the least device memory
        self._device_arrays : bool    = False
        # the pinned pressure point also in the Poisson problem of the PCD preconditioner
        # of an enclosed flow (no open boundary), whose stiffness is singular otherwise.
        # Off by default, which keeps the iterations: on, 13 to 25 GMRES iterations
        # instead of 14 to 35 on a lid-driven cavity (7.6 s instead of 9.8 s), the same
        # flow to 8 digits
        self._pcd_pinned : bool       = False
        super().__init__(config)

        self._Form : NavierStokesForm = None
        self._slip : list             = []
        # the SlipWall forms of the assembler, for the continuation of solve_steady
        self._SlipForms : list        = []
        self._pressures : list        = []
        self._PressureForms : list    = []
        self._open_nodes : np.ndarray = None
        # the open facets (nodes of the velocity space) of the present set-up
        self._open_facets : np.ndarray = None
        # a space of order 1 of the mesh, for its facets before a set-up (one per mesh:
        # 0.75 s to build on 384k tetrahedra)
        self._facet_space : FunctionSpace = None
        self._pinned : np.ndarray     = None
        self._time : float            = 0.0
        self._Uold : tf.Tensor        = None
        # set by set_mesh until a set-up succeeds: the flow and the equations of the
        # old mesh are not kept
        self._new_mesh : bool         = True
        # the equations of the last step (_equations), saved by the first try of a set-up
        # and kept until one succeeds (a failed one left a new form at time 0)
        self._kept_equations : tuple  = None
        # set by set_U before a set-up: the state given starts with no history
        self._given_state : bool      = False
        if self._time_order not in (1, 2):
            # 3 raised a KeyError at the second step, after a first one had succeeded
            raise ValueError('NavierStokesSolver: time_order {}, expected 1 or 2'.format(self._time_order))

    def set_mesh(self, mesh: Triangulation):
        """ set_mesh(mesh) assigns the mesh; the flow starts again at rest, at the time it
            had: the state of the old mesh is dropped with it, also for a mesh with as many
            unknowns (it was kept, and read on the new nodes) """
        super().set_mesh(mesh)
        self._U              = None
        self._Uold           = None
        self._new_mesh       = True
        self._kept_equations = None
        # a state given with set_U goes with the old mesh (the flag stayed, and a failed
        # initial condition gave back None: its error hid the real one)
        self._given_state    = False
        # also for the same object: set_Pts moved its nodes, the spaces kept the old ones
        self._facet_space    = None
        self._drop_empty_selections()

    def impose(self, select, value=0.0, components=None, layout: str = None):
        """ impose(select,value,components,layout) imposes the velocity, see
            NonlinearPhysics.impose; select None is the whole boundary """
        if callable(select):
            self._check_selection(select)
        super().impose((lambda x: np.ones(x.shape[0], dtype=bool)) if select is None else select, value, components, layout)

    def set_U(self, U: tf.Tensor):
        """ set_U(U) assigns the state, velocity and pressure: the next step starts from
            it with no history, as after set_initial_condition at the present time (BDF2
            took the old velocity of the run with it: a step 118% away) """
        size = int(tf.size(tf.convert_to_tensor(U)))
        if self._Assembler is not None and self._spaces is not None and self._spaces[0].Domain() is self._Domain \
                and size != self._Assembler.size():
            # before a set-up a wrong size became zeros, after one it failed in the next step
            raise ValueError('NavierStokesSolver: set_U with {} values for {} unknowns'.format(size, self._Assembler.size()))
        super().set_U(U)
        self._Uold = None
        if self._ready_for_run:
            self._start_at_rest(self._time)
        else:
            self._given_state    = True
            self._kept_equations = None
            if self._Assembler is not None and self._spaces is not None and self._spaces[0].Domain() is self._Domain:
                # reaction() as after the set-up (it kept the old states of the last step
                # with the given state, 4e-4 away for the same state)
                self._start_at_rest(self._time)

    def _drop_given_state(self) -> tuple:
        """ a state given with set_U and not set up yet goes: an initial condition takes
            its place (one of the wrong size made the set-up of set_initial_condition fail).
            Returns what it was, for an initial condition that fails """
        given = (self._U, self._given_state)
        if self._given_state:
            self._U, self._given_state = None, False
        return(given)

    def _give_back_state(self, given: tuple):
        """ after an initial condition that failed: the state given with set_U comes back
            (it went with the error). Not set up, as it was; set up (the set-up of the
            initial condition ran), as set_U gives it to a ready solver, or not at all if
            its size is wrong. Without a given state the state of the set-up stays (a
            state of None, with the solver ready, failed every later call) """
        U, was_given = given
        if not was_given or U is None:
            return
        if not self._ready_for_run:
            if self._Assembler is not None and self._spaces is not None and self._spaces[0].Domain() is self._Domain \
                    and int(tf.size(U)) != self._Assembler.size():
                # of the wrong size: set_U raised here and its error hid the real one; the
                # next set-up says so
                self._U, self._given_state = U, True
            else:
                # as set_U gives it: the forms of the last set-up start at rest at the
                # present time (those of a failed set-up stayed at time 0, 11.5% away)
                self.set_U(U)
        elif int(tf.size(U)) == self._Assembler.size():
            # the flag left set made the next set-up drop the equations (reaction 5.6% away)
            self.set_U(U)

    def _start_at_rest(self, time: float):
        """ the equations of a start at that time: no time term (order 0, as a new form)
            and no old states; reaction() had those of the last step, and the data of its
            time """
        self._Form.set_time_scheme(1.0, 0)
        self._Assembler.set_old_states([])
        self._set_time(time)

    def _assembler_on_device(self) -> bool:
        """ device_arrays for the assembler of the whole problem: that of the solver; a
            derived class that uses it only for its outputs keeps them on the host """
        return(self._device_arrays)

    def _check_selection(self, select):
        """ refuses a selection that takes no boundary facet of the present mesh: kept,
            it made every later set-up fail, and nothing could remove it. Before a set-up,
            and after a new mesh, the facets are those of a space of order 1 of the mesh
            (the same facets and centres) """
        if self._Domain is None:
            return
        if self._facets_of_mesh().facet_nodes(select).shape[0] == 0:
            raise ValueError('NavierStokesSolver: the selection takes no boundary facet')

    def _field_ncomp(self) -> int:
        """ the components of the velocity: the dimension of the present mesh """
        if self._Domain is None:
            return(None)
        return(self._facets_of_mesh().space_dim())

    def _drop_empty_selections(self):
        """ drops the selections, given before the mesh or for the old one, that take no
            boundary facet of the new mesh, then says so: kept, they made every set-up
            fail (no boundary facet selected), and nothing could remove them """
        space = self._facets_of_mesh()

        def empty(select) -> bool:
            return(callable(select) and space.facet_nodes(select).shape[0] == 0)
        count = 0
        for name in ('_conditions', '_slip', '_pressures'):
            kept  = [item for item in getattr(self, name) if not empty(item[0])]
            count += len(getattr(self, name)) - len(kept)
            setattr(self, name, kept)
        if count > 0:
            raise ValueError('NavierStokesSolver: {} selections take no boundary facet of the new mesh; '
                             'they are dropped'.format(count))

    def _facets_of_mesh(self) -> FunctionSpace:
        """ a space of order 1 of the present mesh: its facets and their centres are
            those of the spaces of the solver """
        if (not self._new_mesh and self._spaces is not None and len(self._spaces) > 1
                and self._spaces[1].Domain() is self._Domain):
            return(self._spaces[1])
        if self._facet_space is None or self._facet_space.Domain() is not self._Domain:
            self._facet_space = FunctionSpace(self._Domain, {'order': 1})
        return(self._facet_space)

    def add_slip_wall(self, select, penalty: float):
        """ add_slip_wall(select,penalty) adds a wall without friction, see SlipWall """
        self._check_selection(select)
        self._slip.append((select, penalty))
        self._ready_for_run = False

    def impose_pressure(self, select, value, total: bool = True):
        """ impose_pressure(select,value,total) gives the pressure on a part of the
            boundary that the fluid crosses, e.g. an inlet
        Input:
            select: function of the facet centres (n,3) -> facets to take
            value:  a number or a function of the time
            total:  True for p + rho |u|^2 / 2, False for p
        The velocity is free there. Impose also its tangential components as zero, with
        impose(select,0,components), when the fluid must cross the boundary at a right angle.
        """
        self._check_selection(select)
        self._pressures.append((select, value, total))
        self._ready_for_run = False

    def reaction(self, select) -> np.ndarray:
        """ reaction(select): see NonlinearPhysics; with the force of the slip walls on the
            selected nodes (a slip wall has no fixed unknown, and its force was left out:
            0 for a fluid at rest on a slip floor, where a wall carries its weight, 1) """
        total = super().reaction(select)
        if self._Assembler is None or len(self._SlipForms) == 0:
            return(total)
        # the force of a slip wall on the fluid is minus its part of the residual (the
        # residual of all the forms is 0 at the free unknowns, the force of the others)
        nodes = self._spaces[0].boundary_nodes(select)
        R     = self._Assembler.reactions(self._U, self._SlipForms)[:self._spaces[0].size()].numpy()
        return(total - np.sum(R.reshape(-1, self._spaces[0].ncomp())[nodes], axis=0))

    def _set_time(self, time: float):
        """ the time of the data: the body force and the given pressures """
        self._Form.set_time(time)
        for form in self._PressureForms:
            form.set_time(time)

    def _setup_problem(self):
        if self._mu == 0.0 and self._graddiv == 0.0:
            print('WARNING: NavierStokesSolver with mu = 0 and graddiv = 0: the flow loses accuracy with time')
        # the dimension of the mesh (a space of order 2 for it took 0.24 s on 384k tetrahedra)
        # the space of order 1 of the checks of the selections is the pressure space: its
        # facets were found again (0.75 s on 384k tetrahedra)
        pressure     = self._facets_of_mesh()
        dim          = pressure.space_dim()
        self._spaces = [FunctionSpace(self._Domain, {'order': 2, 'ncomp': dim}), pressure]
        self._Form   = NavierStokesForm({name: getattr(self, '_' + name) for name in (
            'rho', 'mu', 'convection', 'cs', 'graddiv', 'symmetric_stress', 'body_force')})
        x            = self._spaces[0].coordinates()[self._spaces[0].vertices()][:, :, :dim]
        volume       = np.abs(np.linalg.det(x[:, 1:] - x[:, :1])) / (2.0 if dim == 2 else 6.0)
        self._Form.set_element_size(volume**(1.0 / dim))
        self._Assembler = NonlinearAssembler(self._spaces, self._Form, {'quad_degree': self._quad_degree, 'batch_mb': self._batch_mb,
                                                                       'device_arrays': self._assembler_on_device()})
        self._SlipForms = [SlipWall(penalty, self._rho, self._Form.divergence_factor(), self._Form) for _, penalty in self._slip]
        for form, (select, _) in zip(self._SlipForms, self._slip):
            self._Assembler.add_boundary_form(form, select)
        self._PressureForms = [PressureBoundary(value, total, self._rho) for _, value, total in self._pressures]
        for form, (select, _, _) in zip(self._PressureForms, self._pressures):
            self._Assembler.add_boundary_form(form, select)
        if self._given_state and self._U is not None and int(tf.size(self._U)) != self._Assembler.size():
            # before the preconditioners; given before the set-up, it became zeros with no word
            raise ValueError('NavierStokesSolver: set_U gave {} values for {} unknowns'.format(
                int(tf.size(self._U)), self._Assembler.size()))

    def _find_open_facets(self, fixed: np.ndarray) -> np.ndarray:
        """ the boundary facets that the fluid can cross freely: not a slip wall, and
            the normal velocity is not imposed on all the nodes """
        field   = self._spaces[0]
        dim     = field.ncomp()
        facets  = field.boundary_facets()
        x       = field.coordinates()
        centre  = np.mean(x[facets], axis=1)
        is_open = np.ones(facets.shape[0], dtype=bool)
        for select, _ in self._slip:
            is_open &= ~(np.ones(facets.shape[0], dtype=bool) if select is None else np.asarray(select(centre), dtype=bool))
        edges   = x[facets[:, 1:]] - x[facets[:, :1]]
        normal  = np.stack([edges[:, 0, 1], -edges[:, 0, 0]], axis=1) if dim == 2 else np.cross(edges[:, 0], edges[:, 1])
        matters = np.abs(normal) > 1.0e-8 * np.linalg.norm(normal, axis=1, keepdims=True)
        mask    = np.zeros(self._Assembler.size(), dtype=bool)
        mask[fixed] = True
        held    = mask[:field.size()].reshape(-1, dim)[field.facet_nodes()]
        return(facets[np.logical_and(is_open, ~np.all(np.logical_or(held, ~matters[:, None, :]), axis=(1, 2)))])

    def finalize_for_run(self):
        """ finalize_for_run() builds the spaces, the matrices and the solvers: see
            NonlinearPhysics. A new mesh (set_mesh) starts at rest, at the time it had
            (also with a set_U); otherwise the flow and the equations of the last step are
            kept, also after a set-up that failed """
        kept = self._U
        if not self._new_mesh and not self._given_state and self._kept_equations is None and self._Form is not None and self._Assembler is not None:
            self._kept_equations = self._equations()
        # the forms of the last set-up, for one that fails
        before = (self._spaces, self._Form, self._Assembler, self._SlipForms, self._PressureForms)
        try:
            super().finalize_for_run()
            self._ready_for_run = False
            self._finish_set_up(kept)
        except BaseException:
            self._after_failed_set_up(before, kept)
            raise
        if self._U is not kept:
            # the old state of the other mesh made the next step fail (incompatible shapes)
            self._Uold = None
        if self._new_mesh or self._given_state or self._U is not kept or self._kept_equations is None:
            # the equations of a start at rest at the present time (the new form has time 0)
            self._set_time(self._time)
        else:
            # the new form and assembler start at time 0, with no old states: reaction()
            # moved by 3.9% after a second set-up (an impose, a slip wall)
            self._set_equations(self._kept_equations)
        self._new_mesh       = False
        # dropped only now: a set-up that failed keeps it for the next checks, which
        # otherwise built the space of order 1 again (0.75 s on 384k tetrahedra)
        self._facet_space    = None
        self._given_state    = False
        self._kept_equations = None
        self._ready_for_run  = True

    def _finish_set_up(self, kept: tf.Tensor):
        """ the rest of the set-up of a derived solver, before the equations are given
            back; kept is the state before it """
        pass

    def _after_failed_set_up(self, before: tuple, kept: tf.Tensor):
        """ what reaction() reads after a set-up that failed: the forms of the last set-up,
            with its equations, on the same mesh (the new ones had time 0 and no old states,
            1.8% away, and a pressure that the set-up dropped, 2.8%). A state given with
            set_U starts at rest at the present time, as set_U gives it to a ready solver
            (the new form read the given pressures at time 0: 11.5% away). Not ready: the
            next step sets up again """
        spaces, form, assembler = before[0], before[1], before[2]
        # no state (U None): one given with set_U that an initial condition dropped, which
        # comes back after this (_give_back_state)
        if (not self._new_mesh and assembler is not None and spaces is not None and spaces[0].Domain() is self._Domain
                and (self._U is kept or kept is None) and (kept is None or int(tf.size(kept)) == assembler.size())):
            # the zeros that a set-up gives to no state go too
            self._U = kept
            self._spaces, self._Form, self._Assembler, self._SlipForms, self._PressureForms = before
            if self._given_state:
                self._start_at_rest(self._time)
            elif self._kept_equations is not None:
                self._set_equations(self._kept_equations)
        elif self._Form is not None and self._Assembler is not None and self._U is not None \
                and int(tf.size(self._U)) == self._Assembler.size():
            # a first set-up, or a new mesh: the new forms, at the present time
            self._start_at_rest(self._time)

    def _complete_conditions(self, fixed: np.ndarray) -> np.ndarray:
        self._open_facets = self._find_open_facets(fixed)
        self._open_nodes  = np.unique(self._open_facets)
        self._pinned     = np.zeros(0, dtype=np.int64)
        if self._open_nodes.shape[0] == 0:
            inner        = np.setdiff1d(self._spaces[1].vertices(), self._spaces[1].boundary_nodes())
            # not on the boundary: the pressure error is largest in the corners
            self._pinned = (inner if inner.shape[0] > 0 else np.unique(self._spaces[1].vertices()))[:1]
        return(np.union1d(fixed, self._spaces[0].size() + self._pinned))

    def _new_preconditioner(self, fixed: np.ndarray) -> AbstractPrecond:
        if self._preconditioner not in ('direct', 'lu', 'amg'):
            # any other name became AMG with no word
            raise ValueError("NavierStokesSolver: preconditioner '{}', expected 'direct', 'lu' or 'amg'".format(self._preconditioner))
        if self._preconditioner == 'direct':
            return(LUPrecond({'symmetric_pattern': True}))
        velocity, pressure = self._spaces
        primal = LUPrecond() if self._preconditioner == 'lu' else AMGPrecond({'dtype': tf.float64, 'block_size': velocity.ncomp(), 'smoother': 'auto'})
        held   = None
        if self._open_nodes.shape[0] > 0:
            held = self._open_nodes
        elif self._pcd_pinned and self._pinned.shape[0] > 0:
            held = self._pinned
        schur  = PCDSchur(velocity, pressure, self._Form, held)
        schur.set_fixed(self._pinned)
        return(BlockPrecond(velocity.size(), primal, schur))

    def set_initial_condition(self, velocity, time: float = 0.0):
        """ set_initial_condition(velocity,time): an array (nnodes,ncomp) on the nodes of
            space(), or a function of their position (n,3) that returns it """
        given = self._drop_given_state()
        try:
            self._require_ready()
            u     = velocity(self._spaces[0].coordinates()) if callable(velocity) else velocity
            U     = np.zeros((self._Assembler.size(), 1))
            U[:self._spaces[0].size(), 0] = np.asarray(u, dtype=np.float64).ravel()
        except BaseException:
            self._give_back_state(given)
            raise
        self._U    = tf.constant(U)
        self._Uold = None
        self._time = time
        self._start_at_rest(time)

    def _with_imposed(self, U: tf.Tensor, time: float) -> tf.Tensor:
        dofs, values  = self._imposed_values(time, 1.0)
        U             = U.numpy().copy()
        U[dofs, 0]    = values
        U[self._spaces[0].size() + self._pinned] = 0.0
        return(tf.constant(U))

    def _equations(self) -> tuple:
        """ the time scheme and the old states of the equations, those of reaction() """
        return((self._Form.time_coefficients(), self._Assembler.old_states()))

    def _failed(self, equations: tuple) -> bool:
        """ after a step that failed: the data at the present time and the equations of
            before it (the given pressures stayed at t + dt, and reaction() mixed the
            old states of the failed step with the present state); returns False """
        self._set_equations(equations)
        return(False)

    def _set_equations(self, equations: tuple):
        """ the data at the present time and the equations of an _equations() """
        self._set_time(self._time)
        self._Form.set_time_coefficients(equations[0])
        self._Assembler.set_old_states(equations[1])

    def step(self) -> bool:
        """ step() advances the flow by dt; returns False, and keeps the present state,
            if the nonlinear solver does not converge. An error (e.g. a singular factor)
            puts back the data and the equations of the last step too, then is raised """
        self._require_ready()
        equations = self._equations()
        try:
            return(self._step(equations))
        except BaseException as err:
            # also an interruption (KeyboardInterrupt): the coefficients of the step it
            # stopped were left, and reaction() moved by 2e-2
            self._failed(equations)
            print(f"Unexpected {err=}, {type(err)=}")
            raise

    def _step(self, equations: tuple) -> bool:
        """ the step of step(), from the equations of the last one """
        order = 1 if self._Uold is None else self._time_order
        self._Form.set_time_scheme(self._dt, order)
        self._set_time(self._time + self._dt)
        self._Assembler.set_old_states([self._U] if order == 1 else [self._U, self._Uold])
        guess = self._U if self._Uold is None else 2.0 * self._U - self._Uold
        new   = self._NonlinearSolver.solve(self._with_imposed(guess, self._time + self._dt))
        if not self._NonlinearSolver.converged():
            return(self._failed(equations))
        self._Uold, self._U = self._U, new
        self._time         += self._dt
        return(True)

    def solve_steady(self) -> bool:
        """ solve_steady() finds the steady flow from the present state. Newton
            converges only near the solution when the Reynolds number is high: after
            a failure the problem is solved with a larger viscosity first (not at mu = 0:
            there one Newton solve is tried, give a small mu to continue from). Returns False,
            and keeps the present state and equations, if it finds no steady flow (as
            step(); the flow of a larger viscosity stayed, 1.09 away) """
        self._require_ready()
        kept = (self._U, self._Uold, self._equations())
        done = False
        self._Form.set_time_scheme(1.0, 0)
        self._set_time(self._time)
        self._Assembler.set_old_states([])
        self._Uold = None
        # the Jacobian changes too much between two iterations to keep the factors
        growth = self._NonlinearSolver.precond_growth()
        self._NonlinearSolver.set_precond_growth(0.0)
        try:
            done = self._continuation()
            return(done)
        finally:
            # also after an error: the raised viscosity of a continuation stayed in the
            # form, for the steps and the reactions after it
            self._Form.set_mu(self._mu)
            if not done:
                self._U, self._Uold = kept[0], kept[1]
                self._set_equations(kept[2])
            for form in self._SlipForms:
                form.set_scale(1.0)
            self._NonlinearSolver.set_precond_growth(growth)
            # the preconditioner of the steady problem (no time term, a larger mu) took the
            # first step to the iteration limit: 640 GMRES iterations, 40 with a new one
            self._NonlinearSolver.reset_preconditioner()

    def _continuation(self) -> bool:
        """ the steady flow at viscosity mu, through larger ones when needed """
        target, mu = self._mu, self._mu
        done       = None
        ratio      = 4.0
        for _ in range(30):
            self._Form.set_mu(mu)
            # the penalty of a slip wall must grow with mu (see SlipWall): at 4 times mu
            # the advised 15 c mu/h was 3.75 c mu/h, below the limit
            for form in self._SlipForms:
                form.set_scale(max(1.0, mu / target) if target > 0.0 else 1.0)
            new = self._NonlinearSolver.solve(self._with_imposed(self._U, self._time))
            if self._NonlinearSolver.converged():
                self._U = new
                if mu == target:
                    return(True)
                done = mu
                mu   = max(target, mu / ratio)
            elif done is None:
                if mu == 0.0:
                    break
                mu *= ratio
            else:
                ratio = np.sqrt(ratio)
                mu    = max(target, done / ratio)
                if ratio < 1.02:
                    break
        self._Form.set_mu(target)
        print('WARNING: NavierStokesSolver found no steady flow at viscosity {}'.format(target))
        return(False)

    # ---- results ------------------------------------------------------------
    def _present_time(self) -> float:
        """ the time at which a condition is checked at the set-up """
        return(self._time)

    def ctime(self) -> float:
        """ ctime() returns the time of the present state """
        return(self._time)

    def velocity(self) -> np.ndarray:
        """ velocity() returns the velocity at the nodes of space() """
        return(self.field(0))

    def pressure(self) -> np.ndarray:
        """ pressure() returns the pressure at the mesh points """
        return(self.field(1)[:, 0])

    def Form(self) -> NavierStokesForm:
        """ Form() returns the equations """
        return(self._Form)

    def kinetic_energy(self) -> float:
        """ kinetic_energy() returns the integral of rho/2 |u|^2 """
        return(self._Assembler.integrate(lambda fields: 0.5 * self._rho * tf.reduce_sum(fields[0][0]**2, axis=-1), self._U))
