"""Shape and dtype contracts of the local energy that no other test exercised.

Known bugs are written as strict xfails: the test states the intended behaviour, and starts failing (XPASS) the moment
a fix lands, so the marker has to be removed in the same commit. See docs/dev/release-0.1.md for the finding numbers.
"""

import jax
import jax.numpy as jnp
import pytest
from conftest import make_ho_model

from qvarnet.physics.hamiltonian.continuous import HarmonicOscillatorHamiltonian

METHODS = [
    "forward_ad",
    "full_hessian",
    "central_difference",
    "folx",
    pytest.param(
        "hutchinson",
        marks=pytest.mark.xfail(
            strict=True, raises=TypeError, reason="finding 1, won't fix for now: Hutchinson is float32-only by decision"
        ),
    ),
]


@pytest.mark.parametrize("method", METHODS)
def test_local_energy_float64(method):
    """Every Laplacian method runs in float64 and returns float64 (B,)."""
    with jax.enable_x64(True):
        model = make_ho_model()
        x = jax.random.normal(jax.random.PRNGKey(0), (8, 2), jnp.float64)
        params = model.init(jax.random.PRNGKey(1), x)
        ham = HarmonicOscillatorHamiltonian(omega=1.0, laplacian_method=method)
        e = ham.local_energy(params, x, model.apply, key=jax.random.PRNGKey(2))
        assert e.shape == (8,)
        assert e.dtype == jnp.float64
        assert bool(jnp.all(jnp.isfinite(e)))


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="finding 5: local_energy squeezes the batch axis away when B = 1",
)
def test_local_energy_batch_of_one_keeps_batch_axis():
    model = make_ho_model()
    x = jax.random.normal(jax.random.PRNGKey(0), (1, 2))
    params = model.init(jax.random.PRNGKey(1), x)
    e = HarmonicOscillatorHamiltonian(omega=1.0).local_energy(params, x, model.apply)
    assert e.shape == (1,)
