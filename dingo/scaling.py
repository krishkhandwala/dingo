# dingo : a python library for metabolic networks sampling and analysis
# dingo is part of GeomScale project

# Copyright (c) 2021 Apostolos Chalkis
# Copyright (c) 2021 Haris Zafeiropoulos

# Licensed under GNU LGPL.3, see LICENCE file

import numpy as np


def gmscale(A, scltol):
    """This function is a python translation of the matlab cobra script you may find here:
    https://github.com/opencobra/cobratoolbox/blob/master/src/analysis/subspaces/gmscale.m
    Computes a scaling qA for the matrix A such that the computations in the polytope P = {x | qAx <= b}
    are numerically more stable

    Keyword arguments:
    A -- a mxn matrix
    scltol -- should be in the range (0.0, 1.0) to declare the desired accuracy. The maximum accuracy corresponds to 1.
    """

    A = np.abs(np.asarray(A, dtype=float))
    m, n = A.shape
    maxpass = 10
    aratio = 1e50
    damp = 1e-4
    eps = 2.2204e-16
    rscale = np.ones(m, dtype=float)
    cscale = np.ones(n, dtype=float)

    # Main loop
    for npass in range(maxpass):
        rscale[rscale == 0] = 1.0
        SA = A / rscale[:, np.newaxis]

        with np.errstate(divide="ignore"):
            inv_SA = np.where(SA > 0, 1.0 / SA, 0.0)

        cmax = np.max(SA, axis=0)
        cmin = 1.0 / (np.max(inv_SA, axis=0) + eps)

        sratio = np.max(cmax / cmin)

        if npass > 0:
            c_product = np.maximum(cmin, damp * cmax) * cmax
            cscale = np.sqrt(c_product)

        check = aratio * scltol

        if npass >= 2 and sratio >= check:
            break

        aratio = sratio

        # Set new row scales for the next pass.
        cscale[cscale == 0] = 1.0
        SA = A / cscale[np.newaxis, :]

        with np.errstate(divide="ignore"):
            inv_SA = np.where(SA > 0, 1.0 / SA, 0.0)

        rmax = np.max(SA, axis=1)
        rmin = 1.0 / (np.max(inv_SA, axis=1) + eps)

        r_product = np.maximum(rmin, damp * rmax) * rmax
        rscale = np.sqrt(r_product)

    # End of main loop

    # Reset column scales so the biggest element in each scaled column will be 1.
    # Again, allow for empty rows and columns.
    rscale[rscale == 0] = 1.0
    SA = A / rscale[:, np.newaxis]

    cscale = np.max(SA, axis=0)
    cscale[cscale == 0] = 1.0

    return cscale, rscale
