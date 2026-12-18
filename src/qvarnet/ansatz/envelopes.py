"""Log-space envelopes: confining one-body terms on raw coordinates (not periodic)."""

import jax
from jax import numpy as jnp

from qvarnet.core.component import Component, param, static


class PolynomialEnvelope(Component):
    """Log-space polynomial envelope: -α² · Σᵢ xᵢᵖ, on raw coordinates. Returns (..., 1)."""

    alpha: jax.Array = param(default=0.1)
    power: int = static(default=4)
    period = None  # confining: not periodic

    def __call__(self, x):
        return -(self.alpha**2) * jnp.sum(x**self.power, axis=-1, keepdims=True)


class GaussianEnvelope(Component):
    """Log-space Gaussian envelope: -α² · Σᵢ xᵢ². Returns (..., 1)."""

    alpha: jax.Array = param(default=0.1)
    period = None  # confining: not periodic

    def __call__(self, x):
        return -(self.alpha**2) * jnp.sum(x**2, axis=-1, keepdims=True)
