"""Linen -> Equinox: each parameter-only component computes exactly the same numbers in both frameworks.

Value, d/dx, parameter gradient and, for splines, the closed-form derivatives; float32 and float64.
"""

import jax
import jax.numpy as jnp
import pytest
from compare import assert_same_numbers

import qvarnet.ansatz._eqx as E
from qvarnet.ansatz import analytic as LA
from qvarnet.ansatz import envelopes as LE
from qvarnet.ansatz import jastrow as LJ

N = 5


def _sorted_x(dtype):  # ordered, separated walkers: valid for every component here
    gaps = jax.random.uniform(jax.random.PRNGKey(0), (16, N), dtype, 0.05, 0.9)
    return jnp.cumsum(gaps, axis=-1) - 1.5


# name: (Linen model, Equinox model, method to compare, Linen rank promotion)
CASES = {
    "polynomial4": (
        lambda: LE.PolynomialEnvelope(power=4),
        lambda: E.PolynomialEnvelope(power=4),
        None,
        "raise",
    ),
    "gaussian": (LE.GaussianEnvelope, E.GaussianEnvelope, None, "raise"),
    "logjastrow_open": (
        lambda: LJ.LogJastrow(n_particles=N),
        lambda: E.LogJastrow(N),
        None,
        "raise",
    ),
    "logjastrow_pbc": (
        lambda: LJ.LogJastrow(n_particles=N, L=6.0),
        lambda: E.LogJastrow(N, L=6.0),
        None,
        "raise",
    ),
    # the Linen ordered-rods and Calogero models broadcast (N, N) against (B, N, N) implicitly (finding 20)
    "ordered_rods": (
        lambda: LJ.OrderedLinear1DJastrow(n_particles=N, a_rod=0.3),
        lambda: E.OrderedLinear1DJastrow(N, a_rod=0.3),
        None,
        "allow",
    ),
    "bspline_open": (
        lambda: LJ.BSplineJastrow(n_particles=N, r_cut=2.0, n_knots=10, cusp=0.3),
        lambda: E.BSplineJastrow(N, 2.0, n_knots=10, cusp=0.3),
        "derivs",
        "raise",
    ),
    "bspline_pbc": (
        lambda: LJ.BSplineJastrow(n_particles=N, r_cut=3.0, n_knots=12, cusp=0.2, L=6.0),
        lambda: E.BSplineJastrow(N, 3.0, n_knots=12, cusp=0.2, L=6.0),
        "derivs",
        "raise",
    ),
    "bspline_mirror": (
        lambda: LJ.BSplineJastrow(
            n_particles=N, r_cut=3.0, n_knots=12, cusp=0.2, L=6.0, mirror_end=True
        ),
        lambda: E.BSplineJastrow(N, 3.0, n_knots=12, cusp=0.2, L=6.0, mirror_end=True),
        "derivs",
        "raise",
    ),
    "calogero_exact": (
        LA.CalogeroSutherlandAnalyticModel,
        E.CalogeroSutherlandAnalyticModel,
        None,
        "allow",
    ),
}


@pytest.mark.parametrize("dtype", ["float32", "float64"])
@pytest.mark.parametrize("name", list(CASES))
def test_same_numbers(name, dtype):
    make_linen, make_eqx, method, promotion = CASES[name]
    with jax.enable_x64(dtype == "float64"):
        assert_same_numbers(
            make_linen(),
            make_eqx(),
            _sorted_x(jnp.dtype(dtype)),
            method=method,
            linen_promotion=promotion,
        )
