"""Dense layers, MLP and DeepSet (Equinox). Same maths as ansatz/layers/custom_dense.py, ansatz/mlp.py and
ansatz/deep_set.py, checked bit for bit in tests/migration.

Networks are built with their input size and a random key. Take the input size from the boundary object, so that
switching between open and periodic boundaries rescales it:

    bc = PeriodicBoundary(L)                                   # or NoBoundary()
    MLP(in_size=bc.feature_dim(N * d), hidden=[16, 16], key=k)  # N d -> 2 N d with PBC
    DeepSet(in_size=bc.per_particle_dim(d), ..., key=k)          # d -> 2 d per particle
"""

from collections.abc import Callable

import jax
from jax import numpy as jnp

from qvarnet.core.component import Component, param, static

lecun_normal = jax.nn.initializers.lecun_normal()


class Dense(Component):
    """y = x @ (β W) + b over any leading axes. x: (..., in_size) -> (..., out_size)."""

    kernel: jax.Array = param()  # (in_size, out_size)
    bias: jax.Array = param()  # (out_size,)
    beta: float = static(default=1.0)
    period = None  # on raw coordinates; use Pipe(PeriodicBoundary(L), ...) for a periodic network

    def __init__(self, in_size, out_size, *, key, beta=1.0, kernel_init=lecun_normal):
        self.kernel = kernel_init(key, (in_size, out_size))
        self.bias = jnp.zeros(out_size)
        self.beta = beta

    @property
    def in_size(self):
        return self.kernel.shape[0]

    def __call__(self, x):
        if x.shape[-1] != self.in_size:
            raise ValueError(
                f"Dense expects {self.in_size} inputs on the last axis, got shape {x.shape}"
            )
        y = jnp.dot(x, self.beta * self.kernel)
        return y + self.bias.reshape((1,) * (y.ndim - 1) + (-1,))


class MLP(Component):
    """Dense layers with an activation between them. x: (..., in_size) -> (..., output_dim)."""

    layers: tuple
    activation: Callable = static(default=jnp.tanh)
    has_output_activation: bool = static(default=False)
    period = None

    def __init__(
        self,
        in_size,
        hidden,
        output_dim=1,
        *,
        key,
        activation=jnp.tanh,
        has_output_activation=False,
        beta=1.0,
        kernel_init=lecun_normal,
    ):
        sizes = [in_size, *hidden, output_dim]
        keys = jax.random.split(key, len(sizes) - 1)
        self.layers = tuple(
            Dense(a, b, key=k, beta=beta, kernel_init=kernel_init)
            for a, b, k in zip(sizes[:-1], sizes[1:], keys)
        )
        self.activation = activation
        self.has_output_activation = has_output_activation

    @property
    def in_size(self):
        return self.layers[0].in_size

    def __call__(self, x):
        for i, layer in enumerate(self.layers):
            x = layer(x)
            if i < len(self.layers) - 1:
                x = self.activation(x)
        return self.activation(x) if self.has_output_activation else x


class DeepSet(Component):
    """Permutation-invariant log|ψ| = F(mean_i φ(r_i)). x: (..., n_particles, in_size) -> (..., 1).

    ``in_size`` is the number of features per particle (``boundary.per_particle_dim(n_dim)``).
    """

    phi: MLP
    F: MLP
    period = None

    def __init__(
        self,
        in_size,
        phi_hidden,
        F_hidden,
        hidden_internal_dim=20,
        *,
        key,
        phi_activation=jnp.tanh,
        F_activation=jnp.tanh,
        kernel_init=lecun_normal,
    ):
        k_phi, k_F = jax.random.split(key)
        self.phi = MLP(
            in_size,
            phi_hidden,
            hidden_internal_dim,
            key=k_phi,
            activation=phi_activation,
            has_output_activation=True,
            kernel_init=kernel_init,
        )
        self.F = MLP(
            hidden_internal_dim,
            F_hidden,
            1,
            key=k_F,
            activation=F_activation,
            kernel_init=kernel_init,
        )

    @property
    def in_size(self):
        return self.phi.in_size

    def __call__(self, x):
        return self.F(jnp.mean(self.phi(x), axis=-2))
