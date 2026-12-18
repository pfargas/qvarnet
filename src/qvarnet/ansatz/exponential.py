"""Log-space MLP + analytic-envelope ansätze (the paper's ``mlp-*-decay`` family).

All models here output **log|ψ|** = MLP(x) − α·(envelope), with a trainable envelope
strength α. The psi-space originals from before the log-only engine migration were
removed 2026-07-02 (git history has them).
"""


from flax import linen as nn
from jax import numpy as jnp


class LogAnalyticWavefunction(nn.Module):
    @nn.compact
    def __call__(self, x):
        alpha = self.param("alpha", nn.initializers.constant(1.0), ())
        return -alpha * jnp.sum(x**2, axis=-1)
