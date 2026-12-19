#!/usr/bin/env python
"""
    Cost of the GMRES solver on a non-symmetric system, by hand, no assertions.

    The matrix is a finite-difference convection-diffusion operator on a square
    grid, -Lap(u) + peclet (u_x + u_y), solved with the Jacobi preconditioner.
    For every size and precision it prints the number of iterations, the time of
    one solve and of one iteration, and the true relative residual. SciPy's
    GMRES on the CPU, with the same restart and tolerance, is the reference; it
    is skipped above --scipy-max unknowns.

    It needs an IDLE GPU. Usage:
        python gmres_convection_diffusion.py [--sides 250 1000] [--nrep 5]

    Copyright 2022-2023 Cesare Corrado (c.corrado@imperial.ac.uk)
"""
import argparse
from time import perf_counter

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

import gpuSolve                      # noqa: F401  (sets the GPU library path)
import tensorflow as tf
from gpuSolve.linearsolvers import GMRES, JacobiPrecond


def convection_diffusion(n: int, peclet: float) -> sp.csr_matrix:
    """ convection_diffusion(n,peclet) returns the operator on an n x n grid """
    h   = 1.0 / (n + 1)
    e   = np.ones(n)
    D   = sp.diags([-e[:-1], 2 * e, -e[:-1]], [-1, 0, 1])
    C   = 0.5 * h * peclet * sp.diags([-e[:-1], e[:-1]], [-1, 1])
    eye = sp.eye(n)
    return((sp.kron(eye, D + C) + sp.kron(D + C, eye)).tocsr())


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--sides', type=int, nargs='+', default=[250, 1000])
    parser.add_argument('--peclet', type=float, default=200.0)
    parser.add_argument('--restart', type=int, default=50)
    parser.add_argument('--toll_rel', type=float, default=1.0e-4)
    parser.add_argument('--maxiter', type=int, default=3000)
    parser.add_argument('--nrep', type=int, default=5)
    parser.add_argument('--scipy-max', type=int, default=100000)
    args = parser.parse_args()
    print('devices:', [d.name for d in tf.config.list_physical_devices()], flush=True)

    for side in args.sides:
        A     = convection_diffusion(side, args.peclet)
        coo   = A.tocoo()
        b     = np.random.default_rng(0).standard_normal((A.shape[0], 1))
        for dtype in (tf.float32, tf.float64):
            precond = JacobiPrecond({'dtype': dtype})
            precond.build_preconditioner(coo.row, coo.col, coo.data, A.shape[0])
            solver  = GMRES({'restart': args.restart, 'maxiter': args.maxiter, 'toll': 0.0,
                             'toll_rel': args.toll_rel, 'precond': precond})
            solver.set_matrix(tf.sparse.SparseTensor(
                np.stack([coo.row, coo.col], axis=1).astype(np.int64),
                tf.constant(coo.data, dtype=dtype), A.shape))
            solver.set_RHS(tf.constant(b, dtype=dtype))
            times = []
            for _ in range(args.nrep + 1):
                solver.set_X0(tf.zeros(b.shape, dtype=dtype))
                t0 = perf_counter()
                solver.solve()
                times.append(perf_counter() - t0)
            # the first solve includes the start-up of the kernels
            times = np.array(times[1:])
            res   = np.linalg.norm(b - A @ solver.X().numpy().astype(np.float64)) / np.linalg.norm(b)
            print('n={:8d} {} GMRES({}) {:5d} iterations {:8.3f} s [{:.3f},{:.3f}] {:6.2f} ms/it  true rel. residual {:.2e} converged {}'.format(
                A.shape[0], dtype.name, args.restart, solver.niters(), np.median(times), times.min(), times.max(),
                1.0e3 * np.median(times) / max(solver.niters(), 1), res, solver.converged()), flush=True)
        if A.shape[0] <= args.scipy_max:
            count = []
            D     = sp.diags(1.0 / A.diagonal())
            t0    = perf_counter()
            x, _  = spla.gmres(A @ D, b[:, 0], rtol=args.toll_rel, restart=args.restart,
                               maxiter=args.maxiter // args.restart, callback=count.append, callback_type='pr_norm')
            print('n={:8d} float64 SciPy CPU {:5d} iterations {:8.3f} s'.format(
                A.shape[0], len(count), perf_counter() - t0), flush=True)
