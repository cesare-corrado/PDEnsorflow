#!/usr/bin/env python
"""
    SurfReader: reads a `.surf` surface file, a list of the triangles of a part of the
    boundary of a mesh (the lining of a cavity, the epicardium), on which a load or a
    spring acts.
    The file is:
        n                 the number of faces that follow (more words may follow it)
        Tr a b c          one triangle, with 0-based indices into the `.pts` node list
        ...
    A file may hold more than one such block, each with its own count; the faces of all
    of them are read. A line that is neither a count nor a face (a comment) is skipped.
    Quadrilaterals (`Qd`) are the faces of hexahedra, which gpuSolve's mechanics does
    not use: they are refused rather than dropped.
    Copyright 2022-2023 Cesare Corrado (c.corrado@imperial.ac.uk)
"""
import numpy as np


class SurfReader:
    """
    class SurfReader: utility to read a `.surf` surface file.
    Provided a file name, this class returns its triangles, shape (n,3).
    """

    def __init__(self):
        self.__fname : str        = None
        self.__faces : np.ndarray = None

    def fname(self) -> str:
        """ fname() returns the name of the file that was read """
        return(self.__fname)

    def faces(self) -> np.ndarray:
        """ faces() returns the triangles of the last read, shape (n,3) of int; None if
            nothing was read yet """
        return(self.__faces)

    def read(self, fname: str) -> np.ndarray:
        """ read(fname) reads the surface file fname and returns its triangles, shape (n,3) """
        try:
            with open(fname, 'r') as fsurf:
                lines = fsurf.readlines()
            self.__fname = fname
            self.__parse(lines, fname)
            return(self.__faces)
        except Exception as err:
            print(f"Unexpected {err=}, {type(err)=}")
            raise

    def __parse(self, lines: list, fname: str):
        """ collects the faces of every block, and checks each count """
        faces : list   = []
        expected : int = 0
        block : int    = 0
        for line in lines:
            fields = line.split()
            if len(fields) == 0 or fields[0][0] == '#':
                continue
            if fields[0] == 'Tr':
                if len(fields) < 4:
                    raise ValueError('{}: "{}" is not a triangle'.format(fname, line.strip()))
                faces.append([int(value) for value in fields[1:4]])
                block += 1
                continue
            if fields[0] == 'Qd':
                raise ValueError('{}: quadrilateral faces are not read; the mechanics of gpuSolve '
                                 'uses tetrahedra'.format(fname))
            try:
                count = int(fields[0])
            except ValueError:
                continue
            if block != expected:
                raise ValueError('{}: a block announces {} faces and holds {}'.format(fname, expected, block))
            expected, block = count, 0
        if block != expected:
            raise ValueError('{}: the last block announces {} faces and holds {}'.format(fname, expected, block))
        self.__faces = np.array(faces, dtype=np.int64).reshape(-1, 3)
