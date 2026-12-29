#!/usr/bin/env python
"""
    PCDSchur: pressure convection-diffusion approximation of the Schur complement
    of the Navier-Stokes equations.

    H.C. Elman, D.J. Silvester, A.J. Wathen, "Finite elements and fast iterative
    solvers", Oxford (2014), chapter 9. J. Cahouet, J.-P. Chabard, "Some fast 3D
    finite element solvers for the generalized Stokes problem", IJNMF 8 (1988).

    Copyright 2022-2023 Cesare Corrado (c.corrado@imperial.ac.uk)
"""
import numpy as np
import tensorflow as tf
from tensorflow.python.ops.linalg.sparse.sparse_csr_matrix_ops import CSRSparseMatrix
from gpuSolve.entities.functionspace import FunctionSpace
from gpuSolve.linearsolvers.abstract_precond import AbstractPrecond
from gpuSolve.linearsolvers.amg_precond import AMGPrecond
from gpuSolve.linearsolvers.mass_schur import MassSchur
from gpuSolve.matrices.nonlinearAssembler import NonlinearAssembler
from gpuSolve.matrices.scalarForm import ScalarForm
from gpuSolve.physics.fluids.inflow_form import InflowForm
from gpuSolve.physics.fluids.navierstokes_form import NavierStokesForm


class PCDSchur(AbstractPrecond):
    """
    Class PCDSchur
        S^-1 = -(mu M^-1 + (rho a0 + M^-1 N) K^-1)
    with M, K and N the mass, stiffness and convection matrix of the pressure
    space and a0 the coefficient of the velocity in du/dt. Without convection it
    is the preconditioner of Cahouet and Chabard. The convection uses the velocity
    given to set_state.

    N includes the term of InflowForm. Without it the operator can be singular when
    the fluid enters the domain, and GMRES stops: on the flow around a cylinder at
    Reynolds 20, more than 200 iterations against 75. Imposing the pressure at the
    inlet instead takes 48 there, but 60 against 8 for a small time step.

    outflow: the pressure nodes on the boundaries with no condition on the
    velocity, where the pressure is imposed by the stress; K^-1 is zero there.
    """

    def __init__(self, velocity: FunctionSpace, pressure: FunctionSpace, form: NavierStokesForm,
                 outflow: np.ndarray = None, poisson: AbstractPrecond = None):
        self._Form : NavierStokesForm   = form
        self._nvel : int                = velocity.size()
        self._npre : int                = pressure.size()
        self._Mass : MassSchur          = MassSchur(pressure, 1.0)
        self._Poisson : AbstractPrecond = AMGPrecond({'dtype': tf.float64}) if poisson is None else poisson
        self._outflow : np.ndarray      = np.zeros(0, dtype=np.int64) if outflow is None else np.asarray(outflow)
        self._Convection                = NonlinearAssembler([pressure, velocity], ScalarForm(convection=form.rho()),
                                                             {'quad_degree': 4})
        self._Convection.add_boundary_form(InflowForm(form.rho()))
        self._N                         = None
        self._velocity : tf.Tensor      = None
        self._fixed : tf.Tensor         = None
        self._build_poisson(pressure)

    def _build_poisson(self, pressure: FunctionSpace):
        assembler    = NonlinearAssembler([pressure], ScalarForm(diffusion=1.0))
        if self._outflow.shape[0] > 0:
            assembler.set_fixed_dofs(self._outflow)
        values       = assembler.jacobian_values(np.zeros((self._npre, 1))).numpy()
        rows, cols   = assembler.pattern()
        self._Poisson.build_preconditioner(rows, cols, values, self._npre)
        mask         = np.ones((self._npre, 1))
        mask[self._outflow] = 0.0
        self._inside = tf.constant(mask, dtype=tf.float64)

    def set_fixed(self, fixed: np.ndarray):
        """ set_fixed(fixed): the pressure unknowns with an imposed value """
        # a mask, floats or -1 fixed other unknowns with no word
        fixed       = NonlinearAssembler.indices(fixed, self._npre, 'PCDSchur')
        mask        = np.zeros((self._npre, 1))
        mask[fixed] = 1.0
        self._fixed = tf.constant(mask, dtype=tf.float64) if fixed.shape[0] > 0 else None

    def set_state(self, U: tf.Tensor):
        """ set_state(U): velocity (first) and pressure at which the matrix is assembled """
        self._velocity = tf.cast(U[:self._nvel], tf.float64)

    def build_preconditioner(self, I: np.ndarray, J: np.ndarray, V: np.ndarray, msize: int):
        """ build_preconditioner(I,J,V,msize): assembles the convection matrix """
        self._count_setup()
        # a build that fails keeps no convection matrix of the last state (it stayed, and
        # the preconditioner said it was ready)
        self._N = None
        if msize != self._npre:
            raise ValueError('PCDSchur: {} pressure unknowns, {} in the space'.format(msize, self._npre))
        if self._velocity is None:
            raise ValueError('PCDSchur: call set_state with the solution first')
        state   = tf.concat([tf.zeros((self._npre, 1), dtype=tf.float64), self._velocity], axis=0)
        values  = self._Convection.jacobian_values(state)
        N       = np.stack(self._Convection.pattern(), axis=1).astype(np.int64)
        self._N = CSRSparseMatrix(tf.sparse.SparseTensor(N, values, (self._npre, self._npre)))._matrix

    def ready(self) -> bool:
        """ ready() returns False with no convection matrix (none yet, or the last build
            failed) """
        return(self._N is not None)

    def solve_precond_system(self, residual: tf.constant) -> tf.constant:
        """ solve_precond_system(residual) returns S^-1 residual """
        r  = residual if self._fixed is None else (1.0 - self._fixed) * residual
        z  = self._inside * self._Poisson.solve_precond_system(self._inside * r)
        Nz = tf.raw_ops.SparseMatrixMatMul(a=self._N, b=z)
        mu = self._Form.mu() + self._Form.rho() * self._Form.graddiv()
        p  = -(self._Mass.solve_mass(mu * r + Nz) + self._Form.rho() * self._Form.a0() * z)
        return(p if self._fixed is None else (1.0 - self._fixed) * p + self._fixed * residual)
