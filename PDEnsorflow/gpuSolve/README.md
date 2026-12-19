# gpuSolve

This is the main directory of the PDEnsorflow library and contains the submodules that define:

* The space differential operators in 2D and 3D (`diffop2D`,  `diffop3D`)
* the entities to collect informations, such as the domain (`entities`)
* The functions to compute local and global sparse matrices for Finite Elements (`matrices`)
* The forcing terms (`force_terms`)
* the data  input/output (`IO`)
* The ionic models (`ionic`)
* The linear solvers and their preconditioners (`linearsolvers`)
* The nonlinear solvers, Newton and Broyden (`nonlinearsolvers`)
* The physics: heat, monodomain, nonlinear elasticity, incompressible flow (`physics`)


