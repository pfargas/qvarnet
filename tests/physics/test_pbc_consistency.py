"""Periodicity checks of LogWavefunction: a periodic component on a ring is fine, a trap on a ring is not.

Today periodicity is guessed from the slot ("envelope" + PeriodicBoundary => warn), so a genuinely periodic envelope
is flagged (finding 7). After the Component redesign the components declare their periodicity, the false positive
goes, and the true positive becomes an error instead of a warning.
"""

import warnings

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from flax import linen as nn

from qvarnet.ansatz.compose import LogWavefunction
from qvarnet.ansatz.envelopes import GaussianEnvelope
from qvarnet.ansatz.mlp import MLP
from qvarnet.physics.boundaries import PeriodicBoundary

L = 6.0


class CosineOneBody(nn.Module):
    """sum_i a cos(2 pi x_i / L): exactly L-periodic."""

    @nn.compact
    def __call__(self, x):
        a = self.param("a", nn.initializers.constant(0.3), ())
        return jnp.sum(a * jnp.cos(2 * np.pi * x / L), axis=-1, keepdims=True)


def _apply(envelope):
    model = LogWavefunction(
        network=MLP(hidden=[4], output_dim=1), transform=PeriodicBoundary(L), envelope=envelope
    )
    x = jax.random.uniform(jax.random.PRNGKey(0), (3, 4), maxval=L)
    params = model.init(jax.random.PRNGKey(1), x)
    return model, params, x


@pytest.mark.xfail(
    strict=True,
    raises=UserWarning,
    reason="finding 7: periodicity is guessed from the slot, not declared",
)
def test_periodic_envelope_on_ring_is_not_flagged():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        _apply(CosineOneBody())


def test_periodic_envelope_really_is_periodic():
    """Guards the fixture of the test above: the envelope it uses must be periodic, or the xfail proves nothing."""
    model, params, x = _apply_quiet(CosineOneBody())
    np.testing.assert_allclose(model.apply(params, x)[0], model.apply(params, x + L)[0], atol=1e-5)


def test_trap_on_ring_is_flagged():
    with pytest.warns(UserWarning, match="not L-periodic"):
        _apply(GaussianEnvelope())


def _apply_quiet(envelope):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return _apply(envelope)
