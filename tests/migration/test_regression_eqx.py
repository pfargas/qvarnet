"""The Equinox models reproduce the regression goldens recorded with Linen, through the current engine.

Same golden files, same tolerances as tests/regression. Parameters go in through the Linen -> Equinox name mapping
(core/linen_names.py + each case's slots), which is the checkpoint converter exercised end to end.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from regression import cases as C
from regression import cases_eqx as CE
from regression import golden as G

from qvarnet.ansatz._eqx import EqxApply, check_shapes
from qvarnet.core.linen_names import linen_to_eqx_name
from qvarnet.core.named import from_named, to_named

CASES = {c.name: c for c in C.all_cases()}


def eqx_name(golden_name, slots):
    """'network/CustomDense_0/kernel' -> 'terms[0].layers[0].kernel' (Linen slot -> Equinox path)."""
    slot, rest = golden_name.split("/", 1)
    return f"{slots[slot]}.{linen_to_eqx_name('params.' + rest.replace('/', '.'))}"


@pytest.mark.parametrize("name", list(CASES))
def test_eqx_model_matches_golden(name):
    case = CASES[name]
    samples, named, ref = G.read(case)
    with jax.enable_x64(True):
        model, slots = CE.build(name)
        check_shapes(model, samples.shape[1], jnp.float64)
        bridge = EqxApply(model)
        to_eqx = {k: eqx_name(k, slots) for k in named}
        like = jax.tree.map(lambda a: a.astype(jnp.float64), bridge.params)
        params = from_named(like, {to_eqx[k]: v for k, v in named.items()})
        back = {v: k for k, v in to_eqx.items()}
        got = G.quantities(
            case, bridge.apply, params, lambda t: {back[k]: v for k, v in to_named(t).items()}
        )
    assert set(got) == set(ref), set(got) ^ set(ref)
    bad = []
    for k in sorted(ref):
        scale = max(1.0, float(np.max(np.abs(ref[k])))) if ref[k].size else 1.0
        err = float(np.max(np.abs(got[k] - ref[k]))) / scale if ref[k].size else 0.0
        if not err <= G.tolerance(k):
            bad.append(f"{k}: rel err {err:.2e} > {G.tolerance(k):.0e}")
    assert not bad, f"{name}:\n  " + "\n  ".join(bad)
