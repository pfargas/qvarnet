"""Minimal example: define a new Hamiltonian and use it.

A new physical system is one class:
  1. subclass ``qv.ContinuousHamiltonian`` (an Equinox module: no decorator needed);
  2. declare its parameters as fields (non-numeric configuration: ``eqx.field(static=True, default=...)``);
  3. implement ``potential_energy(samples)``: (batch, dof) -> (batch,).

``potential_energy`` always receives lab coordinates, whatever the coordinate mode; the kinetic energy is
inherited. The run is checked against the exact ground-state energy from diagonalising H on a grid.

Run it:

    uv run python examples/custom_hamiltonian.py
"""

import tempfile

import jax
import jax.numpy as jnp
import numpy as np
import optax

import qvarnet as qv

jax.config.update("jax_numpy_rank_promotion", "raise")


class DoubleWellHamiltonian(qv.ContinuousHamiltonian):
    """1-D double well: V(x) = a x⁴ - b x², minima at x = ±√(b / 2a)."""

    a: float = 1.0
    b: float = 4.0

    def potential_energy(self, samples):
        # samples: (batch, dof), lab coordinates -> (batch,)
        return jnp.sum(self.a * samples**4 - self.b * samples**2, axis=-1)


def exact_ground_energy(a, b, x_max=5.0, n=4000):
    """Lowest eigenvalue of -½ d²/dx² + a x⁴ - b x² by second-order finite differences (error ~1e-5 here)."""
    x, h = np.linspace(-x_max, x_max, n, retstep=True)
    main = 1.0 / h**2 + a * x**4 - b * x**2
    off = np.full(n - 1, -0.5 / h**2)
    return float(np.linalg.eigvalsh(np.diag(main) + np.diag(off, 1) + np.diag(off, -1))[0])


if __name__ == "__main__":
    hamiltonian = DoubleWellHamiltonian(a=1.0, b=4.0)
    psi = qv.LogWavefunction(
        (
            qv.MLP(in_size=1, hidden=[16, 16], key=jax.random.PRNGKey(0)),  # free shape (two wells)
            qv.PolynomialEnvelope(alpha=0.5, power=4),  # -α² x⁴: confines like the potential
        )
    )

    with tempfile.TemporaryDirectory() as tmpdir:
        result = qv.train(
            shape=(256, 1),
            model=psi,
            optimizer=optax.adam(1e-2),  # 3e-3 is still 0.04 above E0 after 500 epochs
            hamiltonian=hamiltonian,
            training_config=qv.TrainingConfig(n_epochs=500, checkpoint_path=tmpdir, rng_seed=0),
            sampler_params=qv.SamplingConfig(
                step_size=0.3, chain_length=200, thermalization_steps=20, thinning_factor=1
            ),
        )

    tail = result.history.get("energy")[-50:]
    e_exact = exact_ground_energy(1.0, 4.0)
    print(
        f"VMC, mean of the last 50 epochs: {np.mean(tail):.4f} ± {np.std(tail) / np.sqrt(50):.4f} "
        f"(naive error, epochs correlated)   exact (grid): {e_exact:.4f}"
    )
