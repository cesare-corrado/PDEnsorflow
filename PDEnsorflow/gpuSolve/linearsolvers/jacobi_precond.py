from gpuSolve.linearsolvers.abstract_precond import AbstractPrecond
import numpy as np
import tensorflow as tf

class JacobiPrecond(AbstractPrecond):
    """
    class Jacobi_precond
    This class implements the Jacobi preconditioner
    
    """

    def __init__(self, config : dict = None):
        # precision of the stored inverse diagonal; it must be the one of the
        # system. float32 by default, as every linear problem of the library.
        self._dtype : tf.DType   = tf.float32
        if config is not None:
            for attribute in self.__dict__.keys():
                if attribute[1:] in config.keys():
                    setattr(self, attribute, config[attribute[1:]])
        self._I : tf.constant    = None
        self._J : tf.constant    = None 
        self._V : tf.constant    = None
        # _V in the precision of the last residual of another precision
        self._V_other : tf.constant = None
        self._dim : int          = None


    def build_preconditioner(self,I0: np.ndarray, J0: np.ndarray, V0: np.ndarray,msize: int):
        """
        build_preconditioner(I0,J0,V0,msize): builds the Jacobi preconditioner in sparse form
        Since the preconditioner is diagonal, we do not convert I0 and J0
        to tf.constant and we evaluate the inverse directly
        """
        self._count_setup()
        # a set-up that fails for any reason (entries of different lengths, no memory on the
        # device) keeps no preconditioner of the last matrix: it stayed, ready
        self._V, self._V_other = None, None
        self._dim = msize
        # vectorised diagonal extraction replaces the Python
        # loop over all non-zeros (was O(nnz) with per-entry python overhead).
        V0         = np.asarray(V0)
        diag_mask  = (I0 == J0)
        # the sum of the entries of each diagonal place: a place missing from the pattern
        # is a zero (a pressure with no point fixed has none, and its rows were set to 0
        # with no word), and of entries given twice the last one was taken
        diagonal   = np.bincount(np.asarray(I0)[diag_mask], weights=V0[diag_mask], minlength=self._dim)
        if np.any(diagonal == 0.0):
            # an infinite inverse: GMRES stopped at once with no word (a field with no
            # diagonal block, e.g. the pressure, has explicit zeros there). No preconditioner
            # of the last matrix is kept
            raise ValueError('JacobiPrecond: zero on the diagonal; a saddle-point matrix needs a '
                             'block preconditioner')
        # in the precision of the values: the inverse is the one of before
        V          = (1.0 / diagonal.astype(V0.dtype)).astype(float).reshape(-1, 1)
        self._V = tf.constant(V, name="Vprecond", dtype=self._dtype)
        self._V_other = None

    def ready(self) -> bool:
        """ ready() returns False with no preconditioner (none yet, or the last set-up failed) """
        return(self._V is not None)

    # Not a tf.function: a single multiply, which the graph CG loop inlines
    # and the per-iteration path runs faster eagerly than through a call.
    def solve_precond_system(self, residual : tf.constant) -> tf.constant:
        """solve_precond_system(residual) computes the preconditioned residual 
        solving z = M^-1 r.
        For a jacobi preconditioner, N^1 is easily evaluated.
        """
        if self._V is None:
            # an AttributeError of None before, after a set-up that failed
            raise RuntimeError('JacobiPrecond: no preconditioner (the last set-up failed, or none was made)')
        if residual.dtype != self._V.dtype:
            # the default float32 met a float64 problem (the default of NonlinearAssembler)
            # and the product raised; the residual keeps its precision
            # cast once: at every application it took 0.34 ms against 0.13 ms. Only when
            # eager: a cast made while the graph loop of ConjGrad traces is a tensor of
            # that graph, out of scope in the next trace and in an eager solve
            if not tf.executing_eagerly():
                return(tf.multiply(tf.cast(self._V, residual.dtype), residual))
            if self._V_other is None or self._V_other.dtype != residual.dtype:
                self._V_other = tf.cast(self._V, residual.dtype)
            return(tf.multiply(self._V_other, residual))
        Z = tf.multiply(self._V,residual)
        return (Z)
        
        
        
        
        
        
        
        
        
