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
    n=3
    lfnals = np.array(
        [
            [-1.0, 0.5, 0.5],
            [0.5, -1.0, 0.5],
            [-0.5, -0.5, 1.0],
            [0.5, 0.5, -1.0],
            [-0.5, 1.0, -0.5],
            [1.0, -0.5, -0.5],
        ],
        dtype=float,
    )

    lb = np.array(
        [
            [0.76, -0.69, 0.15, -0.24, 0.60, -0.92],
            [-0.99, 1.21, 0.30, -0.39, -1.37, 0.90],
            [-0.24, -0.54, -0.76, 0.61, 0.45, 0.15],
        ],
        dtype=float,
    )

    # Initial gamble h from Example 1.
    h = np.array([-0.7, 1.7, -1.0], dtype=float)
      
    fnals, bounds = to_upper_bounded_functionals(lower_functionals=lfnals, lower_bounds=lb)          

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
