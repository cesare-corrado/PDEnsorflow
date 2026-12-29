from abc import ABCMeta, abstractmethod
import numpy as np
import tensorflow as tf


class AbstractPrecond(metaclass=ABCMeta):
    """
    class AbstractPrecond
    This class implements the abstract class for a generic preconditioner.
    Each derived preconditioners must implement:
    * build_preconditioner(I,J,V,msize): to build the preconditioner from the system matrix (in coo format)
    It can also implement:
    * update_preconditioner(I,J,V,msize): to adapt it to new values of the same matrix pattern
    and it must implement:
    * solve_precond_system(residual) to apply the preconditioner to the residual and return the preconditioned residual
    
    """
    @abstractmethod
    def build_preconditioner(self, I: np.ndarray, J: np.ndarray, V: np.ndarray, msize: int):
        """
        build_preconditioner(I,V,V,msize): builds the preconditioner from the matrix in sparse coo form
        """
        pass

    def update_preconditioner(self, I: np.ndarray, J: np.ndarray, V: np.ndarray, msize: int):
        """
        update_preconditioner(I,J,V,msize): adapts the preconditioner to new values of a matrix
        with the same sparsity pattern, as a Newton iteration produces. By default it is built
        again; a preconditioner with an expensive set-up can keep the part that depends on the
        pattern only.
        """
        self.build_preconditioner(I, J, V, msize)

    def update_is_build(self) -> bool:
        """ update_is_build() returns True when update_preconditioner builds the
            preconditioner again (the default): then an update for a matrix and a build
            for it are the same """
        return(type(self).update_preconditioner is AbstractPrecond.update_preconditioner)

    def ready(self) -> bool:
        """ ready() returns False when the preconditioner is not set up (none yet, or the
            last set-up failed); a solver refuses it """
        return(True)

    def setups(self) -> int:
        """ setups() returns the number of set-ups (builds and updates) begun: the graph
            loop of ConjGrad traces again when it changes """
        return(getattr(self, '_setups', 0))

    def _count_setup(self):
        """ one more set-up (the derived classes call it; their __init__ need not call
            this one) """
        self._setups = self.setups() + 1

    def set_state(self, U: tf.Tensor):
        """
        set_state(U): receives the solution at which a nonlinear solver assembled the matrix,
        before the preconditioner is built or updated. Only a preconditioner that assembles
        an operator of its own needs it.
        """
        pass

    @abstractmethod
    def solve_precond_system(self, residual : tf.constant) -> tf.constant:
        """solve_precond_system(residual) computes the preconditioned residual 
        solving z = M^-1 r
        """
        pass

