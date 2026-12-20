"""
fluids submodule of gpuSolve.physics.
This module contains the flow of an incompressible fluid
Contains:
  * navierstokes_form: Navier-Stokes equations, and Euler equations for zero viscosity
  * slip_wall:         wall that the fluid follows without friction
  * pressure_boundary: given pressure, static or total, on an open boundary
  * dynamic_pressure:  the part of pressure_boundary for momentum_form
  * momentum_form:     momentum equation alone, linear in the velocity
  * slip_momentum:     the part of slip_wall for momentum_form
  * inflow_form:       boundary term of the operator of pcd_schur
  * pcd_schur:         preconditioner of the pressure, for BlockPrecond

"""
from gpuSolve.physics.fluids.navierstokes_form import NavierStokesForm
from gpuSolve.physics.fluids.slip_wall import SlipWall
from gpuSolve.physics.fluids.pressure_boundary import PressureBoundary
from gpuSolve.physics.fluids.dynamic_pressure import DynamicPressure
from gpuSolve.physics.fluids.momentum_form import MomentumForm
from gpuSolve.physics.fluids.slip_momentum import SlipMomentum
from gpuSolve.physics.fluids.pcd_schur import PCDSchur
