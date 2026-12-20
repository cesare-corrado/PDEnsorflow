#!/usr/bin/env python
"""
    ElasticitySolver: equilibrium of a hyperelastic solid in large deformations.

    Copyright 2022-2023 Cesare Corrado (c.corrado@imperial.ac.uk)
"""
import numpy as np
import tensorflow as tf
from gpuSolve.entities.functionspace import FunctionSpace
from gpuSolve.linearsolvers import AbstractPrecond, AMGPrecond, BlockPrecond, LUPrecond, MassSchur
from gpuSolve.matrices.nonlinearAssembler import NonlinearAssembler
from gpuSolve.physics.mechanics import AbstractMaterial, ActiveStress, HyperelasticForm, PressureLoad
from gpuSolve.physics.nonlinearPhysics import NonlinearPhysics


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

    A contraction: advance(dt,calcium) follows the active stress in time, with one
    equilibrium per step (no inertia)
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
        self._body_force : tuple     = None
        # the first increment of the load factor, and the smallest before solve
        # gives up
        self._load_step : float      = 1.0
        self._min_load_step : float  = 1.0e-3
        # NonlinearPhysics._configure sees the attributes of this class too
        super().__init__(config)

        self._Material : AbstractMaterial = None
        self._Active : ActiveStress       = None
        self._Form : HyperelasticForm     = None
        self._pressures : list            = []
        self._load : float                = 0.0
        self._load_history : list         = []
        # the solution whose stretch the active tension has received
        self._settled : tf.Tensor         = None

    def set_material(self, material: AbstractMaterial):
        """ set_material(material) assigns the material """
        self._Material      = material
        self._ready_for_run = False

    def set_active_stress(self, active: ActiveStress):
        """ set_active_stress(active) adds the stress of the contracting fibres """
        self._Active        = active
        self._settled       = None
        self._ready_for_run = False

    def add_pressure(self, select, pressure: float) -> PressureLoad:
        """ add_pressure(select,pressure) adds a pressure on the facets chosen by
            select; it follows the deformed surface. Returns the PressureLoad """
        load = PressureLoad(pressure)
        self._pressures.append((select, load))
        self._ready_for_run = False
        return(load)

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
                                                            'body_force': self._body_force})
        if self._Active is not None:
            # at rest, without calcium, until the first call of advance
            if self._settled is None:
                one = np.ones((self._Active.nelem(), 1))
                self._Active.Tension().start(0.0 * one, one)
            self._Form.set_active_stress(self._Active)
        self._Assembler = NonlinearAssembler(self._spaces, self._Form, {'quad_degree': self._quad_degree, 'batch_mb': self._batch_mb})
        for select, load in self._pressures:
            self._Assembler.add_boundary_form(load, select)
        self._set_load(self._load)

    def _new_preconditioner(self, fixed: np.ndarray) -> AbstractPrecond:
        if self._preconditioner == 'lu':
            primal = LUPrecond()
        else:
            primal = AMGPrecond({'dtype': tf.float64, 'block_size': self._spaces[0].ncomp(),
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

    def _guess(self, dofs: np.ndarray, values: np.ndarray) -> tf.Tensor:
        """ initial guess with the new imposed displacements. Written in the nodes of
            the boundary alone they would crush the elements behind it: the first
            correction, linear in the displacement, carries them inside. """
        jump = np.zeros((self._Assembler.size(), 1))
        jump[dofs, 0] = values - self._U.numpy()[dofs, 0]
        top  = np.max(np.abs(jump)) if jump.shape[0] > 0 else 0.0
        if top == 0.0:
            return(self._U)
        # J jump, by a difference: the columns of the imposed unknowns are not in
        # the matrix
        h      = 1.0e-7 * float(np.max(np.ptp(self._spaces[0].coordinates(), axis=0))) / top
        R      = self._Assembler.residual(self._U)
        Jjump  = (self._Assembler.residual(self._U + h * jump) - R) / h
        return(self._U + jump + self._NonlinearSolver.linear_correction(self._U, R + Jjump))

    def solve(self, load: float = 1.0) -> bool:
        """ solve(load) brings the solid to the equilibrium under load times the
            loads; returns False, with the last equilibrium found, if it cannot """
        self._require_ready()
        solver = self._NonlinearSolver
        step   = float(np.copysign(min(abs(self._load_step), abs(load - self._load)), load - self._load))
        again  = self._load == load
        while again or self._load != load:
            again  = False
            target = self._load + step
            if abs(load - target) < 1.0e-9 * max(abs(load), 1.0) or (load - target) * step < 0.0:
                target = load
            self._set_load(target)
            new    = solver.solve(self._guess(*self._imposed_values(target, target)))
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
                step *= 0.5
                if abs(step) < self._min_load_step:
                    print('WARNING: ElasticitySolver stopped at load {:.5f} of {:.5f}'.format(self._load, load))
                    return(False)
        return(True)

    def advance(self, dt: float, calcium: np.ndarray = None, load: float = None) -> bool:
        """ advance(dt,calcium,load) advances the active tension by dt (ms) and finds the
            new equilibrium. calcium (uM) is the one at the end of the step: a number, or
            one value per point of the mesh. load changes the load factor. The first call
            starts the tension at rest with that calcium. Returns False, with everything
            back at the beginning of the step, if there is no equilibrium: try a smaller dt.
        """
        self._require_ready()
        if self._Active is None:
            raise ValueError('ElasticitySolver: no active stress; call set_active_stress')
        tension = self._Active.Tension()
        npt     = np.asarray(self._Domain.Pts()).shape[0]
        points  = self._Assembler.interpolate(np.broadcast_to(np.asarray(0.0 if calcium is None else calcium).reshape(-1), npt))
        if self._settled is None:
            tension.start(points, self.stretch())
        elif self._settled is not self._U:
            # solve() was called in between
            tension.settle(self.stretch())
        self._settled = self._U
        before  = (tension.state(), self._U, self._load)
        tension.advance(dt, points)
        self._Assembler.update_element_data()
        if not self.solve(self._load if load is None else load):
            state, self._U, self._load = before
            tension.set_state(state)
            self._Assembler.update_element_data()
            self._set_load(self._load)
            return(False)
        tension.settle(self.stretch())
        self._Assembler.update_element_data()
        self._settled = self._U
        return(True)

    # ---- results ------------------------------------------------------------
    def load(self) -> float:
        """ load() returns the load factor of the present solution """
        return(self._load)

    def stretch(self) -> np.ndarray:
        """ stretch() returns the stretch of the contracting fibres at the quadrature
            points, shape (nelements,npoints) """
        return(self._Assembler.evaluate(lambda fields, data: self._Form.stretch(fields[0][1], data), self._U))

    def load_history(self) -> list:
        """ load_history() returns (load, nonlinear iterations, linear iterations)
            of every converged step """
        return(self._load_history)

    def displacement(self) -> np.ndarray:
        """ displacement() returns the displacement of the nodes of space() """
        return(self.field(0))

    def pressure(self) -> np.ndarray:
        """ pressure() returns the mean Cauchy stress at the mesh points, positive in
            tension (mixed formulation) """
        if not self._mixed:
            raise ValueError('ElasticitySolver: the pressure is an unknown of the mixed formulation only')
        return(self.field(1)[:, 0])

    def deformed_points(self) -> np.ndarray:
        """ deformed_points() returns the position of the mesh points, shape (npt,3) """
        x        = np.array(self._Domain.Pts(), dtype=np.float64)
        u        = self.displacement()[:x.shape[0]]
        x[:, :u.shape[1]] += u
        return(x)
