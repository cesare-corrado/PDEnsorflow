"""
fluids submodule of gpuSolve.physics.
This module contains the flow of an incompressible fluid
Contains:
  * navierstokes_form: Navier-Stokes equations, and Euler equations for zero viscosity
  * slip_wall:         wall that the fluid follows without friction
  * inflow_form:       boundary term of the operator of pcd_schur
  * pcd_schur:         preconditioner of the pressure, for BlockPrecond

"""
from gpuSolve.physics.fluids.navierstokes_form import NavierStokesForm
from gpuSolve.physics.fluids.slip_wall import SlipWall
from gpuSolve.physics.fluids.pcd_schur import PCDSchur
