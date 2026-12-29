#!/usr/bin/env python
"""
    LoadsMeshAfterInit: the metaclass of NonlinearPhysics, which reads the mesh of
    mesh_file_name once the whole __init__ has run.

    Copyright 2022-2023 Cesare Corrado (c.corrado@imperial.ac.uk)
"""
from abc import ABCMeta


class LoadsMeshAfterInit(ABCMeta):
    """
    class LoadsMeshAfterInit
    The mesh of mesh_file_name is read when the object is built, after the __init__ of
    the class built, whichever it is: set_mesh of a derived class needs its attributes.
    Read at the end of each __init__ of the library, a derived class with an __init__ of
    its own either failed (its set_mesh before its attributes) or read it at the first
    set-up, where set_mesh dropped a state given with set_U before it.
    """

    def __call__(cls, *args, **kwargs):
        """ builds the object, then reads its mesh """
        solver = super().__call__(*args, **kwargs)
        solver._load_given_mesh()
        return(solver)
