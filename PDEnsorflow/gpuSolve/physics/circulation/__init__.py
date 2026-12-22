"""
circulation submodule of gpuSolve.physics.
This module contains models of zero dimension of the blood outside the cavities of a
solid, and their coupling to the solid
Contains:
  * abstract_circulation: the interface of a model
  * windkessel:           an atrium at a given pressure and a three-element Windkessel,
                          through two valves that open and close
  * cavity_border:        the cavity pressures as unknowns of BorderedNewton

"""
from gpuSolve.physics.circulation.abstract_circulation import AbstractCirculation
from gpuSolve.physics.circulation.windkessel import Windkessel
from gpuSolve.physics.circulation.cavity_border import CavityBorder
