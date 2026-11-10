"""
Python equivalent of MATLAB test_paper2.m.

This test/driver imports the CTIMC implementation from ctimc.py and runs the
same Example 2 setup used in test_paper2.m.

Run from this directory with:
    python test_paper2_python.py
"""

from __future__ import annotations
from tabnanny import verbose

import numpy as np
from shapely import bounds

from core.functionals import FunctionalSet, to_upper_bounded_functionals
from core.ctimc import CTIMCResult, ctimc1



def run_test_paper2(fnals: FunctionalSet, bounds: np.ndarray, h: np.ndarray, t=1.0, verbose: bool = True) -> tuple[CTIMCResult, CTIMCResult]:

    mx=2.0 * np.max(np.abs(bounds))
    if verbose:
        print("starting")

    lht = ctimc1(fnals.matrix, bounds, -h, t, 0.001, mx, verbose=verbose)
    uht = ctimc1(fnals.matrix, bounds, h, t, 0.001, mx, verbose=verbose)
    return lht, uht


if __name__ == "__main__":
    n=4
    Lq = np.array(
            [
                [-0.98, 0.32, 0.32, 0.19],
                [730.0, -1460.61, 0.0, 0.51],
                [730.0, 0.0, -1460.61, 0.51],
                [0.0, 730.0, 730.0, -2920.0],
            ],
            dtype=float,
        )

    Uq = np.array(
            [
                [-0.83, 0.37, 0.37, 0.24],
                [1460.0, -730.51, 0.0, 0.61],
                [1460.0, 0.0, -730.51, 0.61],
                [0.0, 1460.0, 1460.0, -1460.0],
            ],
            dtype=float,
        )

    h = np.array([-1.0 / 3.0, -1.0 / 3.0, -1.0 / 3.0, 1.0], dtype=float)
    lfnals = FunctionalSet.singleton_indicators(n)
    ufnals = FunctionalSet.singleton_indicators(n)  
    fnals, bounds = to_upper_bounded_functionals(lower_functionals=lfnals, lower_bounds=Lq, upper_functionals=ufnals, upper_bounds=Uq)          

    fnals = fnals.centered()

    lht, uht = run_test_paper2(fnals, bounds, h, verbose=False)
    np.set_printoptions(precision=12, suppress=False)

    print("lht:", lht.ht)
    print("lht maxErr:", lht.max_err)
    print("lht uniform ops:", lht.n_uniform_ops)
    print("lht adaptive ops:", lht.n_adaptive_ops)

    print("uht:", uht.ht)
    print("uht maxErr:", uht.max_err)
    print("uht uniform ops:", uht.n_uniform_ops)
    print("uht adaptive ops:", uht.n_adaptive_ops)
