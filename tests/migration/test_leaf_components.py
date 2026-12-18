"""Linen -> Equinox migration: each parameter-only component computes exactly the same numbers in both frameworks.

Same parameter values in, bit-identical out: the value, d/dx, the parameter gradient and, for splines, the closed-form
derivatives. In float32 and float64. ``LINEN_TO_EQX`` is the name mapping that old checkpoints will be converted with.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from flax import linen as nn

import qvarnet.ansatz._eqx as E
from qvarnet.ansatz import analytic as LA
from qvarnet.ansatz import envelopes as LE
from qvarnet.ansatz import jastrow as LJ
from qvarnet.core.component import combine, partition
from qvarnet.core.named import from_named, to_named

N = 5

# name of each Linen parameter -> name of the Equinox field
LINEN_TO_EQX = {"alpha": "alpha", "lambda": "lam", "lam": "lam", "coeffs": "coeffs"}


def _sorted_x(key, shape, dtype):  # ordered, separated walkers: valid for every component here
    gaps = jax.random.uniform(key, shape, dtype, 0.05, 0.9)
    return jnp.cumsum(gaps, axis=-1) - 1.5


CASES = {
    "polynomial4": (
        lambda: LE.PolynomialEnvelope(power=4),
        lambda: E.PolynomialEnvelope(power=4),
        None,
    ),
    "gaussian": (LE.GaussianEnvelope, E.GaussianEnvelope, None),
    "logjastrow_open": (lambda: LJ.LogJastrow(n_particles=N), lambda: E.LogJastrow(N), None),
    "logjastrow_pbc": (
        lambda: LJ.LogJastrow(n_particles=N, L=6.0),
        lambda: E.LogJastrow(N, L=6.0),
        None,
    ),
    "ordered_rods": (
        lambda: LJ.OrderedLinear1DJastrow(n_particles=N, a_rod=0.3),
        lambda: E.OrderedLinear1DJastrow(N, a_rod=0.3),
        None,
    ),
    "bspline_open": (
        lambda: LJ.BSplineJastrow(n_particles=N, r_cut=2.0, n_knots=10, cusp=0.3),
        lambda: E.BSplineJastrow(N, 2.0, n_knots=10, cusp=0.3),
        "derivs",
    ),
    "bspline_pbc": (
        lambda: LJ.BSplineJastrow(n_particles=N, r_cut=3.0, n_knots=12, cusp=0.2, L=6.0),
        lambda: E.BSplineJastrow(N, 3.0, n_knots=12, cusp=0.2, L=6.0),
        "derivs",
    ),
    "bspline_mirror": (
        lambda: LJ.BSplineJastrow(
            n_particles=N, r_cut=3.0, n_knots=12, cusp=0.2, L=6.0, mirror_end=True
        ),
        lambda: E.BSplineJastrow(N, 3.0, n_knots=12, cusp=0.2, L=6.0, mirror_end=True),
        "derivs",
    ),
    "calogero_exact": (LA.CalogeroSutherlandAnalyticModel, E.CalogeroSutherlandAnalyticModel, None),
}


def _pair(name, dtype):
    make_linen, make_eqx, method = CASES[name]
    linen, eqx_model = make_linen(), make_eqx()
    x = _sorted_x(jax.random.PRNGKey(0), (16, N), dtype)
    # nn.Module.init, not linen.init: the Linen envelopes have a field named `init` that shadows the method
    tmpl = nn.Module.init(linen, jax.random.PRNGKey(1), x)
    keys = iter(jax.random.split(jax.random.PRNGKey(2), 8))
    p_linen = jax.tree.map(lambda a: 0.4 * jax.random.normal(next(keys), a.shape, dtype), tmpl)
    trainable, rest = partition(eqx_model)
    named = {LINEN_TO_EQX[k]: v for k, v in to_named(p_linen.get("params", {})).items()}
    p_eqx = from_named(jax.tree.map(lambda a: a.astype(dtype), trainable), named)
    return linen, p_linen, (lambda p: combine(p, rest)), p_eqx, x, method


@pytest.mark.parametrize("dtype", ["float32", "float64"])
@pytest.mark.parametrize("name", list(CASES))
def test_same_numbers(name, dtype):
    with jax.enable_x64(dtype == "float64"):
        dtype = jnp.dtype(dtype)
        # the Linen Calogero and ordered-rods models broadcast (N, N) against (B, N, N) implicitly (finding 20);
        # the Equinox versions below run under "raise"
        linen_promotion = "allow" if name in ("calogero_exact", "ordered_rods") else "raise"
        with jax.numpy_rank_promotion(linen_promotion):
            linen, P_l, model_of, P_e, x, method = _pair(name, dtype)
        with jax.numpy_rank_promotion(linen_promotion):
            f_l = lambda P, x: linen.apply(P, x)  # noqa: E731
            single_l = lambda P, xi: jnp.sum(f_l(P, xi[None]))  # noqa: E731
            out_l = f_l(P_l, x)
            gx_l = jax.vmap(jax.grad(single_l, 1), (None, 0))(P_l, x)
            gp_l = to_named(jax.grad(lambda P: jnp.sum(f_l(P, x)))(P_l).get("params", {}))
            d_l = linen.apply(P_l, x, method=method) if method else None

        f_e = lambda P, x: model_of(P)(x)  # noqa: E731
        single_e = lambda P, xi: jnp.sum(f_e(P, xi[None]))  # noqa: E731
        out_e = f_e(P_e, x)
        gx_e = jax.vmap(jax.grad(single_e, 1), (None, 0))(P_e, x)
        gp_e = to_named(jax.grad(lambda P: jnp.sum(f_e(P, x)))(P_e))
        d_e = getattr(model_of(P_e), method)(x) if method else None

        assert out_e.dtype == dtype and out_e.shape == out_l.shape
        np.testing.assert_array_equal(out_e, out_l)
        np.testing.assert_array_equal(gx_e, gx_l)
        assert set(gp_e) == {LINEN_TO_EQX[k] for k in gp_l}
        for k, v in gp_l.items():
            np.testing.assert_array_equal(gp_e[LINEN_TO_EQX[k]], v)
        if method:
            for a, b in zip(d_e, d_l):
                np.testing.assert_array_equal(a, b)
