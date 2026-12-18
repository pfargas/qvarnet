"""Exact analytic states, for testing the machinery against known energies."""

import jax
from jax import numpy as jnp

from qvarnet.core.component import Component, param


class CalogeroSutherlandAnalyticModel(Component):
    """log|ψ₀| = λ Σ_{i<j} log|x_i - x_j| - ½ Σ_i x_i² (Calogero, ω = 1). x: (..., N). Returns (...,), not (..., 1).

    Exact ground-state energy E₀ = N/2 + λ N (N - 1) / 2.
    """

    lam: jax.Array = param(default=0.5)
    period = None

    def __call__(self, x):
        n = x.shape[-1]
        diffs = jnp.abs(x[..., :, None] - x[..., None, :]) + 1e-6
        mask = jnp.triu(jnp.ones((n, n)), k=1).reshape(
            (1,) * (x.ndim - 1) + (n, n)
        )  # explicit batch axes
        log_jastrow = self.lam * jnp.sum(mask * jnp.log(diffs), axis=(-1, -2))
        return log_jastrow - 0.5 * jnp.sum(x**2, axis=-1)


class LogAnalyticWavefunction(Component):
    """log ψ = -α Σ x², α trained (default 1). x: (..., dof) -> (...,)."""

    alpha: jax.Array = param(default=1.0)
    period = None

    def __call__(self, x):
        return -self.alpha * jnp.sum(x**2, axis=-1)
