#!/usr/bin/env python
"""
    NonlinearPhysics: what the solvers of the nonlinear problems share.

    Copyright 2022-2023 Cesare Corrado (c.corrado@imperial.ac.uk)
"""
from abc import abstractmethod
import numpy as np
import tensorflow as tf
from gpuSolve.entities.functionspace import FunctionSpace
from gpuSolve.entities.triangulation import Triangulation
from gpuSolve.linearsolvers import AbstractPrecond, GMRES
from gpuSolve.matrices.nonlinearAssembler import NonlinearAssembler
from gpuSolve.nonlinearsolvers import AbstractNonlinearSolver, Broyden, Newton
from gpuSolve.physics.loads_mesh_after_init import LoadsMeshAfterInit


class NonlinearPhysics(metaclass=LoadsMeshAfterInit):
    """
    class NonlinearPhysics
    This class holds the mesh, the imposed values of field 0 (displacement or
    velocity), the global vector of the unknowns and the solvers. Order of use:
        1. the mesh (loadMesh or set_mesh) and the physical data,
        2. the conditions on the boundary,
        3. finalize_for_run(),
        4. the solve or step of the derived class.
    """

    # criterion of the line search, see AbstractNonlinearSolver
    _LINE_SEARCH = 'residual'

    def __init__(self, config: dict = None):
        self._mesh_file_name : str    = None
        # 'newton' or 'broyden'
        self._nonlinear_solver : str  = 'newton'
        # 'amg' (multigrid) or 'lu' (exact factorisation, on the host: for 2D and
        # small 3D problems)
        self._preconditioner : str    = 'amg'
        # tolerances and limits of the nonlinear and of the linear solver
        self._toll : float            = 1.0e-10
        self._toll_rel : float        = 1.0e-8
        self._linear_toll : float     = 1.0e-4
        # True: the Newton method chooses the tolerance of each linear solve (second
        # choice of Eisenstat and Walker, from 0.1 down to linear_toll), as the reference
        # simulator does by default (newton_adaptive_tol_mech = 1); False keeps every
        # solve at linear_toll
        self._adaptive_toll : bool    = False
        self._maxiter : int           = 25
        self._linear_maxiter : int    = 600
        self._restart : int           = 100
        self._quad_degree : int       = None
        # device memory, in MiB, of a batch of elements during the assembly
        self._batch_mb : float        = 256.0
        self._verbose : bool          = False
        self._configure(config)

        self._Domain : Triangulation  = None
        self._spaces : list           = None
        self._Assembler : NonlinearAssembler       = None
        self._Precond : AbstractPrecond            = None
        self._LinearSolver : GMRES                 = None
        self._NonlinearSolver : AbstractNonlinearSolver = None
        self._U : tf.Tensor           = None
        self._conditions : list       = []
        self._boundary_forms : list   = []
        self._imposed : list          = []
        self._ready_for_run : bool    = False

    def _load_given_mesh(self):
        """ reads the mesh of mesh_file_name, once the object is built (LoadsMeshAfterInit):
            set_mesh of a derived class needs its attributes (read here, the __init__ of
            ElasticitySolver failed, and the rest of it gave back the defaults) """
        if self._mesh_file_name is not None and self._Domain is None:
            self.loadMesh(self._mesh_file_name)

    def _configure(self, config: dict):
        if config is not None:
            for attribute in self.__dict__.keys():
                if attribute[1:] in config.keys():
                    setattr(self, attribute, config[attribute[1:]])

    # ---- set-up -------------------------------------------------------------
    def loadMesh(self, fname: str):
        """ loadMesh(fname) reads the mesh from a file """
        mesh = Triangulation()
        mesh.readMesh('{}'.format(fname))
        self.set_mesh(mesh)

    def set_mesh(self, mesh: Triangulation):
        """ set_mesh(mesh) assigns the mesh; the conditions given as nodes of another mesh
            are dropped (with a warning): their numbers are not those of the new one, which
            failed every set-up when it had fewer nodes, and took other nodes otherwise """
        if self._Domain is not None and mesh is not self._Domain:
            kept = [condition for condition in self._conditions if callable(condition[0])]
            if len(kept) < len(self._conditions):
                print('WARNING: {}: {} conditions given as nodes of the old mesh are dropped'.format(
                    type(self).__name__, len(self._conditions) - len(kept)))
            self._conditions = kept
        self._Domain        = mesh
        self._ready_for_run = False

    def impose(self, select, value=0.0, components=None):
        """ impose(select,value,components) imposes field 0 on a part of the boundary
        Input:
            select:     function of the facet centres (n,3) -> facets to take, or an
                        array of nodes of the space of field 0
            value:      a number, one number per component, or a function
                        (x (n,3), t) -> (n,ncomponents); the load factor of a solid
                        multiplies it
            components: the components to impose, all of them by default
        Where two conditions meet, the last one wins.
        """
        if components is not None:
            chosen = np.atleast_1d(np.asarray(components))
            if not np.issubdtype(chosen.dtype, np.integer) or np.any(chosen < 0):
                # -1 took the last component of the node before, 2.5 the component 2
                raise ValueError('{}: components {}; give their indices'.format(type(self).__name__, components))
        self._conditions.append((select, value, components))
        self._ready_for_run = False

    def finalize_for_run(self):
        """ finalize_for_run() builds the spaces, the assembler and the solvers """
        try:
            # a derived class with an __init__ of its own that does not read it (a subclass
            # of NavierStokesSolver: no mesh, with no word)
            self._load_given_mesh()
            if self._Domain is None:
                raise ValueError('{}: no mesh; call loadMesh or set_mesh'.format(type(self).__name__))
            self._setup_problem()
            field         = self._spaces[0]
            wrong         = [condition for condition in self._conditions if condition[2] is not None
                             and np.any(np.atleast_1d(condition[2]) >= field.ncomp())]
            if len(wrong) > 0:
                # a component of a mesh of more dimensions: node*ncomp + 2 is component 0 of
                # the next node in 2D, and other nodes took the value with no word. Dropped,
                # so that the next set-up can run
                self._conditions = [condition for condition in self._conditions if not any(condition is w for w in wrong)]
                raise ValueError('{}: {} conditions on a component above {} are dropped'.format(
                    type(self).__name__, len(wrong), field.ncomp() - 1))
            self._imposed = []
            fixed         = []
            for select, value, components in self._conditions:
                nodes = field.boundary_nodes(select) if callable(select) else np.unique(np.asarray(select))
                if nodes.shape[0] == 0:
                    raise ValueError('{}: a boundary condition selects no node'.format(type(self).__name__))
                components = np.arange(field.ncomp()) if components is None else np.atleast_1d(components)
                dofs       = field.dofs(nodes, components)
                self._imposed.append((dofs, field.coordinates()[nodes], value, components.shape[0]))
                fixed.append(dofs)
            fixed = np.unique(np.concatenate(fixed)) if len(fixed) > 0 else np.zeros(0, dtype=np.int64)
            fixed = self._complete_conditions(fixed)
            if fixed.shape[0] > 0:
                self._Assembler.set_fixed_dofs(fixed)
            self._Precond      = self._new_preconditioner(fixed)
            self._LinearSolver = GMRES({'precond': self._Precond, 'maxiter': self._linear_maxiter, 'restart': self._restart})
            self._NonlinearSolver = {'newton': Newton, 'broyden': Broyden}[self._nonlinear_solver](
                self._Assembler, self._LinearSolver,
                {'toll': self._toll, 'toll_rel': self._toll_rel, 'linear_toll': self._linear_toll,
                 'adaptive_toll': self._adaptive_toll,
                 'maxiter': self._maxiter, 'line_search_on': self._LINE_SEARCH, 'verbose': self._verbose})
            if self._U is None or self._U.shape[0] != self._Assembler.size():
                self._U = tf.zeros((self._Assembler.size(), 1), dtype=self._Assembler.dtype())
            self._ready_for_run = True
        except Exception as err:
            print(f"Unexpected {err=}, {type(err)=}")
            raise

    @abstractmethod
    def _setup_problem(self):
        """ creates the spaces, the form and the assembler with its boundary forms """
        pass

    @abstractmethod
    def _new_preconditioner(self, fixed: np.ndarray) -> AbstractPrecond:
        """ the preconditioner of the Jacobian; fixed holds the imposed unknowns """
        pass

    def _complete_conditions(self, fixed: np.ndarray) -> np.ndarray:
        """ hook: the imposed unknowns, with those that the derived class adds """
        return(fixed)

    def _imposed_values(self, time: float, factor: float) -> tuple:
        """ the imposed unknowns and their values """
        values = np.full(self._Assembler.size(), np.nan)
        for dofs, x, value, ncomp in self._imposed:
            v            = value(x, time) if callable(value) else value
            values[dofs] = factor * np.broadcast_to(np.asarray(v, dtype=np.float64), (x.shape[0], ncomp)).ravel()
        dofs = np.flatnonzero(~np.isnan(values))
        return(dofs, values[dofs])

    def _require_ready(self):
        if not self._ready_for_run:
            self.finalize_for_run()

    # ---- accessors ----------------------------------------------------------
    def Domain(self) -> Triangulation:
        """ Domain() returns the mesh """
        return(self._Domain)

    def spaces(self) -> list:
        """ spaces() returns the function spaces of the fields """
        return(self._spaces)

    def space(self) -> FunctionSpace:
        """ space() returns the space of field 0, with its nodes in coordinates() """
        return(self._spaces[0])

    def quad_degree(self) -> int:
        """ quad_degree() returns the degree of the quadrature, None for the default one """
        return(self._quad_degree)

    def Assembler(self) -> NonlinearAssembler:
        """ Assembler() returns the assembler of the residual and of the Jacobian """
        return(self._Assembler)

    def NonlinearSolver(self) -> AbstractNonlinearSolver:
        """ NonlinearSolver() returns the Newton or the Broyden solver """
        return(self._NonlinearSolver)

    def U(self) -> tf.Tensor:
        """ U() returns the vector of all the unknowns """
        return(self._U)

    def set_U(self, U: tf.Tensor):
        """ set_U(U) assigns the vector of all the unknowns (an initial guess) """
        self._U = tf.reshape(tf.cast(tf.convert_to_tensor(U), tf.float64), (-1, 1))

    def reaction(self, select) -> np.ndarray:
        """ reaction(select) returns the total force, one value per component, that the
            conditions imposed on a part of the boundary exert on the domain (the
            opposite of the force of the fluid on an obstacle) """
        nodes = self._spaces[0].boundary_nodes(select)
        R     = self._Assembler.reactions(self._U)[:self._spaces[0].size()].numpy()
        return(np.sum(R.reshape(-1, self._spaces[0].ncomp())[nodes], axis=0))

    def field(self, number: int) -> np.ndarray:
        """ field(number) returns the values of a field, shape (nnodes,ncomp) """
        first, last = self._Assembler.offsets()[number:number + 2]
        return(self._U[first:last].numpy().reshape(-1, self._spaces[number].ncomp()))
