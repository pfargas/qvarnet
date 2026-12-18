"""Fermionic networks (Equinox). Same maths as ansatz/mlp_fermions.py::FermionicMLP."""

from collections.abc import Callable

import jax
from jax import numpy as jnp

from qvarnet.ansatz._eqx.networks import Dense, lecun_normal
from qvarnet.core.component import Component, static


class FermionicMLP(Component):
    """Single Slater determinant of a shared orbital network: Φ_ij = φ_j(x_i), log|ψ| + phase from slogdet.

    x: (..., n_fermions * n_dim) -> (log_abs, phase), each (...,); phase ∈ {0, π}. Spin-polarised. The orbitals are
    bounded (tanh), so combine with an envelope for a trap. ``hidden``: hidden layer widths; the orbital layer has
    n_fermions outputs (square orbital matrix).
    """

    hidden: tuple
    orbital_output: Dense
    n_fermions: int = static()
    n_dim: int = static(default=1)
    activation: Callable = static(default=jnp.tanh)
    period = None

    def __init__(
        self, n_fermions, hidden, *, key, n_dim=1, activation=jnp.tanh, kernel_init=lecun_normal
    ):
        sizes = [n_dim, *hidden]
        keys = jax.random.split(key, len(hidden) + 1)
        self.hidden = tuple(
            Dense(a, b, key=k, kernel_init=kernel_init)
            for a, b, k in zip(sizes[:-1], sizes[1:], keys[:-1])
        )
        self.orbital_output = Dense(sizes[-1], n_fermions, key=keys[-1], kernel_init=kernel_init)
        self.n_fermions, self.n_dim, self.activation = n_fermions, n_dim, activation

    def orbitals(self, x):
        """Φ_ij = φ_j(x_i): (..., n_fermions * n_dim) -> (..., n_fermions, n_fermions)."""
        h = x.reshape(*x.shape[:-1], self.n_fermions, self.n_dim)
        for layer in self.hidden:
            h = self.activation(layer(h))
        return self.orbital_output(h)

    def __call__(self, x):
        sign, log_abs = jnp.linalg.slogdet(self.orbitals(x))
        return log_abs, jnp.where(sign < 0, jnp.pi, 0.0)
