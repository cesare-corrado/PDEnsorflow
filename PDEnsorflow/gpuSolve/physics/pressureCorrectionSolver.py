#!/usr/bin/env python
"""
    PressureCorrectionSolver: incompressible flow in time, velocity and pressure
    solved one after the other.

    A.J. Chorin, Math. Comp. 22 (1968); R. Temam, Arch. Rational Mech. Anal. 33
    (1969); rotational form: L.J.P. Timmermans, P.D. Minev, F.N. van de Vosse, IJNMF
    22 (1996); review: J.L. Guermond, P. Minev, J. Shen, "An overview of projection
    methods for incompressible flows", CMAME 195 (2006).

    Copyright 2022-2023 Cesare Corrado (c.corrado@imperial.ac.uk)
"""
import numpy as np
import tensorflow as tf
from tensorflow.python.ops.linalg.sparse.sparse_csr_matrix_ops import CSRSparseMatrix
from gpuSolve.linearsolvers import AbstractPrecond, AMGPrecond, ConjGrad, GMRES, JacobiPrecond, LUPrecond, MassSchur
from gpuSolve.matrices.blockForm import BlockForm
from gpuSolve.matrices.nonlinearAssembler import NonlinearAssembler
from gpuSolve.matrices.scalarForm import ScalarForm
from gpuSolve.nonlinearsolvers import Newton
from gpuSolve.physics.fluids import DynamicPressure, MomentumForm, NavierStokesForm, SlipMomentum, SlipWall
from gpuSolve.physics.navierStokesSolver import NavierStokesSolver
from gpuSolve.entities.triangulation import Triangulation


class PressureCorrectionSolver(NavierStokesSolver):
    """
    Class PressureCorrectionSolver
    The same problem, data and conditions as NavierStokesSolver, advanced by the
    incremental pressure correction. One sweep solves
        1. the velocity u, with the pressure p* and the convecting velocity w known: a
           linear problem;
        2. a Poisson problem for the correction phi, grad phi . n = 0 where the
           velocity is imposed and phi = 0 on an open boundary (with impose_pressure,
           the value that gives p the change of the imposed one, see _viscous_pressure):
                laplacian phi = rho a0 div u;
        3. p = p* + phi - c div u   (the last term is the rotational form; c is mu with
           the stress mu grad u, 2 mu with 2 mu eps(u), plus rho graddiv).
    In the first sweep of a step p* is the pressure of the last step and w is
    extrapolated from the two last projected velocities (the first step takes the initial
    velocity, the second the projected one of the first); in the next sweeps they are the
    last values found. With one sweep this is the classical
    method. With many the result is the one of NavierStokesSolver at the same dt: the
    error of splitting vanishes. Not with rotational False and an open boundary: phi = 0
    there keeps p at its first value at those points (a channel with an open end: 3.6e-2
    of a speed of 0.13 from the monolithic flow, the pressure of the end 0 instead of
    -0.2 to 0.94). Nor with an open boundary and no viscosity and no grad-div term
    (mu = 0, graddiv = 0): phi = 0 keeps p at the open points, given or not, and nothing
    there holds the continuity (1.5e-1 from the monolithic flow in a nozzle with given
    pressures, 6.4e-2 with an open outlet).

    The velocity that is kept satisfies the imposed values, and its divergence is
    small but not zero. The convecting velocity must not be that one: extrapolated, its
    divergence grows, and the flow around a cylinder at Reynolds 100 went to a wrong
    state (drag 5.9 instead of 3.2, with no failure to see). w is the projected velocity
    u - grad(phi)/(rho a0).

    With given pressures that change in time, the gap to NavierStokesSolver at the same
    dt falls only to first order in dt (see the README of physics).

    sweeps: 2 by default. One is enough only if the fluid crosses less than about one of
    the smallest cells in a step; beyond that the flow can be wrong without a failure. There
    is no steady problem to solve with this method.

    preconditioner, for the velocity: 'jacobi' (the default), 'amg' or 'lu' (on the
    host). The mass matrix dominates, and Jacobi works in all the flows tried: 30
    iterations around a sphere, 110 around a profile with a step of many times the
    time to cross its smallest cells. 'amg' fails there: use it only when the viscous
    term dominates.
    """

    def __init__(self, config: dict = None):
        # repetitions of the three problems in one step
        self._sweeps : int            = 2
        # tolerance of the Poisson problem, relative to its right-hand side
        self._poisson_toll : float    = 1.0e-6
        # False: the standard form, without the last term of p
        self._rotational : bool       = True
        super().__init__({'preconditioner': 'jacobi', **({} if config is None else config)})
        if not isinstance(self._sweeps, (int, np.integer)) or self._sweeps < 1:
            # 0 failed at the first step on a pressure correction never computed
            raise ValueError('PressureCorrectionSolver: sweeps {}, expected 1 or more'.format(self._sweeps))
        self._Velocity : NonlinearAssembler = None
        self._Momentum : Newton       = None
        self._Poisson : ConjGrad      = None
        self._Mass : MassSchur        = None
        self._D                       = None
        self._G                       = None
        self._Gtotal                  = None
        # G without the terms (p, v . n) of the given pressures (see _viscous_pressure)
        self._Gweak                   = None
        # the mesh points of every given pressure
        self._pressure_nodes : list   = []
        self._K                       = None
        # the part of p that the given pressures put at their points: P, or P - rho |u|^2 / 2
        # for a total pressure, of the last step (see _viscous_pressure)
        self._applied : tf.Tensor     = None
        # the given points of the run before an impose_pressure (None: no new one)
        self._given_before : np.ndarray = None
        self._free_pressure : tf.Tensor = None
        # phi/a0 of the last two steps, the most recent first
        self._psi : list              = []
        # projected velocities at the end of the last two steps
        self._projected : list        = []
        self._VelocityMass : ConjGrad = None
        # the velocity iterations of the last sweep: 0 when there was nothing to solve
        # (iterations() gave those of an earlier sweep)
        self._velocity_iterations : int = 0

    # ---- set-up -------------------------------------------------------------
    def finalize_for_run(self):
        """ finalize_for_run() builds the spaces, the matrices and the solvers """
        if self._rho <= 0.0:
            # the correction is grad(phi)/(rho a0) and the Poisson problem has rho a0 div u:
            # without density every step failed, with no reason given
            raise ValueError('PressureCorrectionSolver: rho = {} must be positive; use NavierStokesSolver for a flow without inertia'.format(self._rho))
        # those given before the mesh
        self._check_given(self._pressures, self._slip, True)
        super().finalize_for_run()

    def set_mesh(self, mesh: Triangulation):
        """ set_mesh(mesh): as in NavierStokesSolver; the history of the steps goes too
            (with a mesh of as many unknowns it was kept, and a step was 60% away) """
        try:
            super().set_mesh(mesh)
        finally:
            # also when it drops selections that take no facet of the new mesh (and raises)
            self._psi, self._projected, self._applied = [], [], None
            self._given_before = None

    def set_U(self, U: tf.Tensor):
        """ set_U(U): as in NavierStokesSolver; the history of the projection goes too
            (its old corrections acted on the given state: a step 10 times the flow away).
            As at a start, the pressure at the given points is all given part: no viscous
            force there in the first sweep, right for a state at rest. To go on with a
            flow, give its pressure to set_initial_condition(velocity, time, pressure),
            which takes what it holds beyond the given value as its viscous part (with
            set_U a restart from the steady flow moves by 3.8e-3 of its speed) """
        super().set_U(U)
        self._psi, self._projected, self._applied = [], [], None
        self._given_before = None

    def impose_pressure(self, select, value, total: bool = True):
        """ impose_pressure(select,value,total): as in NavierStokesSolver. In a run, the
            points given before keep their given part, and the new ones, open until now
            (-p + q = 0 there), take a given part of 0: their pressure is the viscous part
            q of the flow. Dropped, all the pressure was taken as given there (a steady
            flow given 0 where it was open moved by 1.8e-2); kept, they had the given part
            of the first step of the run (1e-2) """
        given = self._given_nodes() if self._applied is not None and self._given_before is None else None
        self._check_given(self._pressures + [(select, value, total)], self._slip)
        if self._ready_for_run:
            # the open points of the present set-up, which a new pressure does not change:
            # refused here, not at the set-up (it stayed, and every later set-up failed)
            pressures = self._pressures + [(select, value, total)]
            nodes    = [self._points_of(other) for other, _, _ in pressures]
            if self._meeting(pressures, nodes) is not None:
                raise ValueError('PressureCorrectionSolver: two given pressures of different values meet at a '
                                 'point; leave an open facet between them, or use NavierStokesSolver')
        super().impose_pressure(select, value, total)
        if given is not None:
            self._given_before = given

    def add_slip_wall(self, select, penalty: float):
        """ add_slip_wall(select,penalty): as in NavierStokesSolver; not on the facets of a
            given pressure (see _check_given) """
        self._check_given(self._pressures, self._slip + [(select, penalty)])
        super().add_slip_wall(select, penalty)

    def _assembler_on_device(self) -> bool:
        """ the assembler of the whole problem serves reaction(), divergence() and
            kinetic_energy() only: its arrays stay on the host (device memory for nothing) """
        return(False)

    def _check_given(self, pressures: list, slip: list, drop: bool = False):
        """ refuses given pressures that the method cannot hold: (1) two on the same
            facets (NavierStokesSolver adds the two values; here the coupling counted the
            facets twice and the points took the last value, a third flow 1.3e-2 away);
            (2) one on the facets of a slip wall (its points are not those of the Poisson
            problem: 5.7e-2 from the flow of NavierStokesSolver); (3) two of different
            values that meet at a point: checked at the set-up (_check_meeting). Without a
            mesh it waits for finalize_for_run. With drop (at the set-up, for those given
            before the mesh) the pressure refused is dropped, so that the next set-up can
            run (they were refused at every set-up, and nothing removed them) """
        if self._Domain is None:
            return
        space  = self._facets_of_mesh()
        facets = space.boundary_facets()
        centre = np.mean(space.coordinates()[facets], axis=1)

        def taken(select) -> np.ndarray:
            return(np.ones(facets.shape[0], dtype=bool) if select is None else np.asarray(select(centre), dtype=bool))
        walls = [taken(select) for select, _ in slip]
        given = [taken(select) for select, _, _ in pressures]
        dropped = '; it is dropped' if drop else ''
        for i, mask in enumerate(given):
            if any(np.any(mask & wall) for wall in walls):
                if drop:
                    del pressures[i]
                raise ValueError('PressureCorrectionSolver: a given pressure on the facets of a slip wall' + dropped)
            for j in range(i):
                if np.any(mask & given[j]):
                    if drop:
                        del pressures[i]
                    raise ValueError('PressureCorrectionSolver: the selection shares facets with a given pressure' + dropped +
                                     '; give one pressure there (a function of the time for one that changes)')

    def _points_of(self, select) -> np.ndarray:
        """ the pressure points of a given pressure: the vertices of the facets that it
            takes and that are open. The open points of all its facets took the corner of
            the open facet of another pressure next to a wall facet of this one: two
            pressures that do not meet were refused, and the corner took the value of the
            other (0.60 of the speed) """
        facets = self._open_facets
        centre = np.mean(self._spaces[0].coordinates()[facets], axis=1)
        taken  = np.ones(facets.shape[0], dtype=bool) if select is None else np.asarray(select(centre), dtype=bool)
        return(np.intersect1d(np.unique(facets[taken]), self._spaces[1].boundary_nodes(select)))

    @staticmethod
    def _meeting(pressures: list, nodes: list) -> int:
        """ the index of the first given pressure that shares a point of the Poisson
            problem (nodes, the open ones) with an earlier one of another value (or a
            function of the time), None if none: the point takes one value, and the force
            on the facets of the other is wrong (0.5 of the speed at a corner, the same on a
            finer mesh). Two that meet at a point of a wall only are right """
        for i, a in enumerate(pressures):
            for j in range(i):
                b    = pressures[j]
                same = a[2] == b[2] and not callable(a[1]) and not callable(b[1]) and float(a[1]) == float(b[1])
                if not same and np.intersect1d(nodes[i], nodes[j]).shape[0] > 0:
                    return(i)
        return(None)

    def _check_meeting(self):
        """ at the set-up, for pressures given before it (see _meeting): the later one is
            dropped, so that the next set-up can run """
        i = self._meeting(self._pressures, self._pressure_nodes)
        if i is not None:
            del self._pressures[i]
            del self._pressure_nodes[i]
            raise ValueError('PressureCorrectionSolver: two given pressures of different values meet at a '
                             'point; the later one is dropped. Leave an open facet between them, or use '
                             'NavierStokesSolver')

    def _given_nodes(self) -> np.ndarray:
        """ the pressure points of the given pressures of the present set-up """
        if len(self._pressure_nodes) == 0:
            return(np.zeros(0, dtype=np.int64))
        return(np.unique(np.concatenate(self._pressure_nodes)))

    def _finish_set_up(self, kept: tf.Tensor):
        """ the matrices and the solvers of the projection; the history of the steps is
            kept with the state kept (a second finalize_for_run, e.g. an impose or a slip
            wall, dropped it: the next step took the velocities that are not projected, a
            flow 3e-2 away) """
        try:
            self._NonlinearSolver = None
            velocity, pressure  = self._spaces
            self._Velocity      = NonlinearAssembler([velocity], MomentumForm(self._Form), {
                'quad_degree': self._quad_degree, 'batch_mb': self._batch_mb, 'device_arrays': self._device_arrays})
            for select, penalty in self._slip:
                self._Velocity.add_boundary_form(SlipMomentum(penalty, self._rho, self._Form.divergence_factor(), self._Form), select)
            # the points of open facets only: those of a wall, with the velocity imposed, are
            # free rows of the Poisson problem, and the given value there was a source
            # (2.4e-2 of the speed); NavierStokesSolver does nothing there
            self._pressure_nodes = [self._points_of(select) for select, _, _ in self._pressures]
            self._check_meeting()
            for select, _, total in self._pressures:
                if total:
                    self._Velocity.add_boundary_form(DynamicPressure(self._rho), select)
            fixed               = self._Assembler.fixed_dofs()
            self._Velocity.set_fixed_dofs(fixed[fixed < velocity.size()])
            # linear: one correction is the solution
            self._Momentum      = Newton(self._Velocity, self._LinearSolver, {'linear_toll': self._linear_toll})
            self._build_coupling()
            self._build_poisson(pressure)
            self._Mass          = MassSchur(pressure, 1.0, {'degree': 8})
            self._build_velocity_mass()
            # and of the sizes of the spaces: a set-up that failed after a new mesh kept a
            # history of the old one (incompatible shapes in the next step)
            sizes = (all(psi.shape[0] == pressure.size() for psi in self._psi) and all(w.shape[0] == velocity.size() for w in self._projected)
                     and (self._applied is None or self._applied.shape[0] == pressure.size()))
            if kept is None or self._U is not kept or not sizes:
                self._psi, self._projected, self._applied = [], [], None
                self._given_before = None
            # without viscosity the rotational term is zero, and the two forms are one
            if not self._rotational and self._rotational_coefficient() > 0.0 and self._open_nodes.shape[0] > 0:
                print('WARNING: PressureCorrectionSolver with rotational False and an open boundary: the '
                      'pressure there keeps its first value (where it is given, without the viscous part '
                      'of the normal stress), and the flow is not the one of NavierStokesSolver')
            if self._rotational_coefficient() == 0.0 and self._open_nodes.shape[0] > 0:
                # also an open boundary with no given pressure: 6.4e-2 with no word
                print('WARNING: PressureCorrectionSolver with mu = 0, graddiv = 0 and an open boundary: its '
                      'points keep their pressure and not the continuity, and the flow is not the one of '
                      'NavierStokesSolver (a grad-div term, graddiv > 0, gives it)')
        except Exception as err:
            print(f"Unexpected {err=}, {type(err)=}")
            raise

    def _new_preconditioner(self, fixed: np.ndarray) -> AbstractPrecond:
        if self._preconditioner == 'jacobi':
            return(JacobiPrecond({'dtype': tf.float64}))
        if self._preconditioner == 'amg':
            return(AMGPrecond({'dtype': tf.float64, 'block_size': self._spaces[0].ncomp(), 'smoother': 'auto'}))
        if self._preconditioner == 'lu':
            return(LUPrecond())
        raise ValueError("PressureCorrectionSolver: preconditioner '{}', expected 'jacobi', 'amg' or 'lu'".format(self._preconditioner))

    def _build_coupling(self):
        """ D u = -(div u, q) and G p = -(p, div v), with the terms of the slip walls. Where
            the pressure is given G has also (p, v . n): the force of the old pressure,
            which makes G p the gradient of p there. The change of the pressure is the
            work of the correction, and must not act twice. """
        self._D = self._coupling_matrix((1, 0), [])
        self._G = self._coupling_matrix((0, 1), [select for select, _, _ in self._pressures])
        # that of an earlier set-up stayed when no total pressure is left (a set-up that
        # dropped it): 4.6% of the speed away on a mesh of as many nodes, a failure on another
        self._Gtotal = None
        if any(total for _, _, total in self._pressures):
            self._Gtotal = self._coupling_matrix((0, 1), [select for select, _, total in self._pressures if not total])
        self._Gweak  = None
        if self._viscous_pressure():
            self._Gweak = self._coupling_matrix((0, 1), [])

    def _viscous_pressure(self) -> bool:
        """ True when a given pressure has viscosity: the condition is then the one of
            NavierStokesSolver, on the normal stress, -p + c mu n . grad u . n = -P (c = 2
            with the symmetric stress). The pressure at its points has two parts: the given
            one, P or P - rho |u|^2 / 2, that phi brings at once, and the viscous one
            q = c mu n . grad u . n, the force -q n on the velocity, that follows the
            rotational term. With p = P alone (q = 0) the steady flow of a channel driven
            by a pressure drop differed from the one of NavierStokesSolver by 3e-2 of the
            speed, on 6, 12 and 24 cells along it, and the gap of a flow that changes in
            time stopped at 3e-3 of the speed as dt decreased. The part q follows the
            rotational term, also that of the grad-div term without viscosity (mu = 0,
            graddiv > 0: with p = P the flow stayed 1.7e-2 away whatever the sweeps). With
            no rotational term the points take P (see the class) """
        return(self._rotational_coefficient() > 0.0 and len(self._pressures) > 0)
    def _coupling_matrix(self, block: tuple, pressures: list) -> tf.Tensor:
        """ one of the two blocks between velocity and pressure """
        assembler  = NonlinearAssembler(self._spaces, BlockForm(self._Form, block), {
            'quad_degree': self._quad_degree, 'batch_mb': self._batch_mb})
        for select in [select for select, _ in self._slip] + pressures:
            assembler.add_boundary_form(BlockForm(SlipWall(0.0), block), select)
        values     = assembler.jacobian_values(np.zeros((assembler.size(), 1)))
        size       = [space.size() for space in self._spaces]
        place      = np.stack(assembler.pattern(), axis=1) - np.array([size[0] * field for field in block])
        return(CSRSparseMatrix(tf.sparse.SparseTensor(place, values, (size[block[0]], size[block[1]])))._matrix)

    def _build_velocity_mass(self):
        """ the mass matrix of the velocity, identity on the imposed values """
        velocity  = self._spaces[0]
        mass      = NavierStokesForm({'rho': 1.0, 'mu': 0.0, 'convection': 'convective'})
        mass.set_time_scheme(1.0, 1)
        assembler = NonlinearAssembler([velocity], MomentumForm(mass))
        zero      = np.zeros((velocity.size(), 1))
        assembler.set_old_states([zero, zero])
        assembler.set_fixed_dofs(self._Velocity.fixed_dofs())
        values    = assembler.jacobian_values(zero)
        precond   = JacobiPrecond({'dtype': tf.float64})
        precond.build_preconditioner(*assembler.pattern(), values.numpy(), velocity.size())
        self._VelocityMass = ConjGrad({'precond': precond, 'maxiter': 200, 'toll': 0.0, 'toll_rel': 1.0e-6})
        self._VelocityMass.set_matrix(assembler.matrix(values))

    def _project(self, u: tf.Tensor, psi: tf.Tensor) -> tf.Tensor:
        """ u - grad(psi)/rho, whose divergence is zero against the pressure functions """
        self._VelocityMass.set_RHS(self._Velocity.free_mask() * tf.raw_ops.SparseMatrixMatMul(a=self._G, b=psi) / self._rho)
        self._VelocityMass.set_X0(tf.zeros_like(u))
        self._VelocityMass.solve()
        return(u - self._VelocityMass.X())

    def _build_poisson(self, pressure):
        held      = np.union1d(self._open_nodes, self._pinned).astype(np.int64)
        assembler = NonlinearAssembler([pressure], ScalarForm(diffusion=1.0))
        if len(self._pressures) > 0:
            # complete: it carries the values given on the boundary to the inner points
            self._K = assembler.jacobian(np.zeros((pressure.size(), 1)))._matrix
        assembler.set_fixed_dofs(held)
        values    = assembler.jacobian_values(np.zeros((pressure.size(), 1)))
        precond   = AMGPrecond({'dtype': tf.float64})
        precond.build_preconditioner(*assembler.pattern(), values.numpy(), pressure.size())
        self._Poisson = ConjGrad({'precond': precond, 'maxiter': self._linear_maxiter, 'toll': self._toll, 'toll_rel': self._poisson_toll})
        self._Poisson.set_matrix(assembler.matrix(values))
        mask       = np.ones((pressure.size(), 1))
        mask[held] = 0.0
        self._free_pressure = tf.constant(mask)

    def set_initial_condition(self, velocity, time: float = 0.0, pressure=None):
        """ set_initial_condition(velocity,time,pressure): as in NavierStokesSolver, with
            the pressure at the mesh points, an array (npt,) or a function of their
            position. Unlike there the pressure matters: the first step starts from it. """
        p     = None
        given = self._drop_given_state()
        try:
            if pressure is not None:
                # before the velocity: a pressure that fails left the new velocity at the
                # new time with no pressure
                self._require_ready()
                p = pressure(self._spaces[1].coordinates()) if callable(pressure) else pressure
                p = np.asarray(p, dtype=np.float64).reshape(-1, 1)
                if p.shape[0] != self._spaces[1].size():
                    raise ValueError('PressureCorrectionSolver: {} pressures for {} points'.format(p.shape[0], self._spaces[1].size()))
            super().set_initial_condition(velocity, time)
        except BaseException:
            self._give_back_state(given)
            raise
        self._psi       = []
        self._projected = []
        self._applied   = None
        self._given_before = None
        if p is not None:
            n       = self._spaces[0].size()
            self._U = tf.concat([self._U[:n], p], axis=0)
            if self._rotational_coefficient() > 0.0:
                # a pressure of a flow: at the given points its viscous part is what it
                # holds beyond the given value. Without this the first step took all of it
                # as given, and a restart from the steady flow moved it by 6.8e-3. With no
                # given pressure yet it is the pressure itself: a pressure given later in
                # the run then finds its viscous part (all of p was taken as given, 1.7e-2)
                self._set_time(time)
                self._applied = self._U[n:] + self._given_correction(self._U[:n], self._U[n:])

    # ---- run ----------------------------------------------------------------
    def solve_steady(self) -> bool:
        """ not available: the method is one for the time steps """
        raise NotImplementedError('PressureCorrectionSolver: advance in time with step(), or use NavierStokesSolver')

    def _step(self, equations: tuple) -> bool:
        """ the step of step(): False, with the present state kept, if a linear solver
            does not converge """
        if self._given_before is not None and self._applied is not None:
            # the points given since the last step were open: a given part of 0
            new     = np.setdiff1d(self._given_nodes(), self._given_before)
            applied = self._applied.numpy().copy()
            applied[new] = 0.0
            self._applied = tf.constant(applied)
        self._given_before = None
        order = 1 if self._Uold is None else self._time_order
        n     = self._spaces[0].size()
        self._Form.set_time_scheme(self._dt, order)
        self._set_time(self._time + self._dt)
        old   = [self._U] if order == 1 else [self._U, self._Uold]
        a     = self._Form.time_coefficients()
        guess = self._U if self._Uold is None else 2.0 * self._U - self._Uold
        # the old velocities of the method are the projected ones: the gradients that
        # make the difference are moved to the pressure
        past  = tf.add_n([c * state[:n] for c, state in zip(a[1:], old)])
        shift = sum(c * psi for c, psi in zip(a[1:], self._psi))
        p     = self._U[n:] - shift
        u     = self._with_imposed(guess, self._time + self._dt)[:n]
        w     = self._projected[0] if len(self._projected) > 0 else self._U[:n]
        if len(self._projected) == 2:
            w = 2.0 * self._projected[0] - self._projected[1]
        # at the start all the pressure at the given points is the given part
        applied = self._U[n:] if self._applied is None else self._applied
        for _ in range(self._sweeps):
            result = self._sweep(u, p, w, past, a[0], shift, applied)
            if result is None:
                return(self._failed(equations))
            u, p, phi, applied = result
            w         = self._project(u, phi / a[0])
            if not self._VelocityMass.converged():
                return(self._failed(equations))
        p = p + shift
        if self._pinned.shape[0] > 0:
            p = p - p[int(self._pinned[0])]
        # for reaction(), which evaluates the whole momentum equation
        self._Assembler.set_old_states(old)
        self._psi           = [phi / a[0]] + self._psi[:1]
        self._projected     = [w] + self._projected[:1]
        self._applied       = applied
        self._Uold, self._U = self._U, tf.concat([u, p], axis=0)
        self._time         += self._dt
        return(True)

    def _kinetic_pressure(self, u: tf.Tensor) -> tf.Tensor:
        """ rho |u|^2 / 2 at the mesh points, the first nodes of the velocity """
        u = tf.reshape(u, (-1, self._spaces[0].ncomp()))[:self._spaces[1].size()]
        return(0.5 * self._rho * tf.reduce_sum(u * u, axis=1, keepdims=True))

    def _given_correction(self, u: tf.Tensor, p: tf.Tensor) -> tf.Tensor:
        """ the correction that brings p, at the points of the given pressures, to their
            value; zero at the other points """
        given = np.zeros((self._spaces[1].size(), 1))
        p     = p.numpy()
        speed = self._kinetic_pressure(u).numpy()
        for form, nodes in zip(self._PressureForms, self._pressure_nodes):
            given[nodes] = form.value() - (speed[nodes] if form.total() else 0.0) - p[nodes]
        return(tf.constant(given))

    def _sweep(self, u: tf.Tensor, p: tf.Tensor, w: tf.Tensor, past: tf.Tensor, a0: float, shift, applied: tf.Tensor) -> tuple:
        """ one velocity and one pressure problem; returns u, p, phi and the given part of
            the pressure (see _viscous_pressure), or None if a linear solver does not converge """
        self._Velocity.set_old_states([w, past])
        force      = self._Velocity.residual(u) + self._Velocity.free_mask() * tf.raw_ops.SparseMatrixMatMul(a=self._G, b=p)
        if self._Gtotal is not None:
            # the pressure knows rho |u|^2 / 2 at the mesh points only, and a velocity that
            # is zero there would bring in energy without limit: in a nozzle the flow left
            # the exact solution after t = 10. DynamicPressure has the exact value; the one
            # of the mesh points, already in p, is taken away
            known  = self._kinetic_pressure(w)
            force  = force + self._Velocity.free_mask() * (tf.raw_ops.SparseMatrixMatMul(a=self._G, b=known)
                                                           - tf.raw_ops.SparseMatrixMatMul(a=self._Gtotal, b=known))
        if self._Gweak is not None:
            # the force -q n of the viscous part of the pressure at the given points
            q      = p + shift - applied
            force  = force + self._Velocity.free_mask() * (tf.raw_ops.SparseMatrixMatMul(a=self._Gweak, b=q)
                                                           - tf.raw_ops.SparseMatrixMatMul(a=self._G, b=q))
        # nothing to solve in a steady flow: a relative tolerance would never be met
        self._velocity_iterations = 0
        if float(tf.norm(force)) > self._toll:
            u      = u + self._Momentum.linear_correction(u, force)
            # all the tries (a failed one is tried again with a new preconditioner)
            self._velocity_iterations = int(sum(self._Momentum.linear_history()))
            if not self._LinearSolver.converged() and not self._LinearSolver.residual() <= self._toll:
                return(None)
        divergence = tf.raw_ops.SparseMatrixMatMul(a=self._D, b=u)
        rhs        = self._rho * a0 * divergence
        given      = tf.zeros_like(divergence)
        if len(self._pressures) > 0:
            # with viscosity the viscous part of the pressure at the points is kept
            given   = self._given_correction(u, applied if self._Gweak is not None else p + shift)
            rhs     = rhs - tf.raw_ops.SparseMatrixMatMul(a=self._K, b=given)
            applied = applied + given
        self._Poisson.set_RHS(self._free_pressure * rhs + given)
        self._Poisson.set_X0(given)
        self._Poisson.solve()
        phi        = tf.identity(self._Poisson.X())
        if not self._Poisson.converged() or not np.isfinite(float(tf.norm(phi))):
            return(None)
        p          = p + phi
        if self._rotational:
            p = p + self._rotational_coefficient() * self._Mass.solve_mass(divergence)
        return(u, p, phi, applied)

    def _rotational_coefficient(self) -> float:
        """ the factor of div u in the rotational term: the part of the viscous force that is
            a gradient of div u. With the stress mu grad u it is mu (mu laplacian u =
            -mu curl curl u + mu grad div u); with 2 mu eps(u) it is 2 mu (div 2 mu eps(u) =
            -mu curl curl u + 2 mu grad div u), and the grad-div term adds rho graddiv. The
            eddy viscosity of a Smagorinsky model (cs > 0) is not in it: its part of the
            correction is left out, small as nu_t goes down as h^2 """
        return((2.0 if self._Form.symmetric_stress() else 1.0) * self._mu + self._rho * self._graddiv)

    def iterations(self) -> tuple:
        """ iterations() returns the linear iterations of the last sweep: velocity, pressure """
        return(self._velocity_iterations, self._Poisson.niters())

    def divergence(self) -> float:
        """ divergence() returns the L2 norm of div u: the error of the splitting on the mass """
        return(np.sqrt(self._Assembler.integrate(lambda fields: tf.linalg.trace(fields[0][1])**2, self._U)))
