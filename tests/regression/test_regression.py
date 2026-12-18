"""Fixed-parameter regression: qvarnet must keep computing the same numbers for the real use cases.

Fails if any quantity of any case moves by more than `golden.tolerance` (relative to max(1, |reference|)). The
golden files are in tests/data/regression; see golden.py for what is stored and how to regenerate.
"""

import numpy as np
import pytest

from . import cases as C
from . import golden as G

CASES = {c.name: c for c in C.all_cases()}


@pytest.mark.parametrize("name", list(CASES))
def test_case_matches_golden(name):
    case = CASES[name]
    samples, named, ref = G.read(case)
    np.testing.assert_array_equal(samples, case.samples)  # the case itself did not change
    got = G.compute(case, named)
    assert set(got) == set(ref), f"quantities added/removed: {set(got) ^ set(ref)}"
    bad = []
    for k in sorted(ref):
        scale = max(1.0, float(np.max(np.abs(ref[k])))) if ref[k].size else 1.0
        err = float(np.max(np.abs(got[k] - ref[k]))) / scale if ref[k].size else 0.0
        if not err <= G.tolerance(k):  # also catches NaN
            bad.append(f"{k}: rel err {err:.2e} > {G.tolerance(k):.0e}")
    assert not bad, f"{name}:\n  " + "\n  ".join(bad)
