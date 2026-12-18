from collections.abc import Callable

import jax.numpy as jnp
from flax import linen as nn

from qvarnet.ansatz.layers import CustomDense


class FermionicMLP(nn.Module):
    """Slater determinant wavefunction using a shared orbital network.

    Dimension contract:

        __call__ input:  (..., n_fermions * n_dim)
        After reshape:   (..., n_fermions, n_dim)
        After hidden:    (..., n_fermions, architecture[-1])
        After output:    (..., n_fermions, n_fermions)   ← orbital matrix Φ_ij = φ_j(x_i)
        After slogdet:   (log_abs, phase), each (...,)    ← phase ∈ {0, π}

    Spin-polarised (one determinant). Orbitals are bounded (tanh), so wrap it in
    ``LogWavefunction(network=..., envelope=GaussianEnvelope())`` for a trap.

    architecture: hidden layer widths only (NOT including input/output sizes).
    output_layer always has features=n_fermions to form square orbital matrix.
    """

    architecture: list
    n_fermions: int
    hidden_activation: Callable = nn.tanh
    kernel_init: Callable = nn.initializers.lecun_normal()
    bias_init: Callable = nn.initializers.zeros_init()
    n_dim: int = 1

    def setup(self):
        # 1. DEFINITION PHASE
        # We create the layers here. They are assigned to 'self',
        # so Flax knows these are the parameters of the model.

        self.hidden_layers = [
            CustomDense(
                features=feat,
                kernel_init=self.kernel_init,
                bias_init=self.bias_init,
                name=f"hidden_{i}",  # Optional, but good for debugging
            )
            for i, feat in enumerate(self.architecture)
        ]

        self.output_layer = CustomDense(
            features=self.n_fermions,
            kernel_init=self.kernel_init,
            bias_init=self.bias_init,
            name="orbital_output",
        )

    def orbitals(self, x):
        """Orbital matrix Φ_ij = φ_j(x_i): (..., n_fermions * n_dim) → (..., n_fermions, n_fermions)."""
        h = x.reshape(*x.shape[:-1], self.n_fermions, self.n_dim)
        for layer in self.hidden_layers:
            h = self.hidden_activation(layer(h))
        return self.output_layer(h)

    def __call__(self, x):
        sign, log_abs = jnp.linalg.slogdet(self.orbitals(x))  # (...,) each
        phase = jnp.where(sign < 0, jnp.pi, 0.0)
        return log_abs, phase
