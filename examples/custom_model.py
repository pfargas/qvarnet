"""Minimal example: define your own ansatz piece, train it, reload it.

A piece of an ansatz is a ``qv.Component``:
  1. declare its fields: ``qv.param`` (trained), ``qv.const`` (fixed arrays), ``qv.static`` (configuration);
  2. declare its ``period`` (``None`` if not periodic);
  3. implement ``__call__(x)``, x: (..., dof) -> log|ψ| as (..., 1) or (...,), or a pair (log|ψ|, phase)
     if the piece has a sign or phase (as ``qv.FermionicMLP`` does).

Nothing is registered: build the object and pass it to ``train()``, as you pass an optax optimizer.
More in docs/explainers/wavefunctions.md.

Run it:

    uv run python examples/custom_model.py
"""

import tempfile

import jax
import jax.numpy as jnp
import optax

import qvarnet as qv

jax.config.update("jax_numpy_rank_promotion", "raise")


class GaussianAnsatz(qv.Component):
    """log|ψ(x)| = -|α| Σ_i x_i². The 1-D harmonic oscillator (ω = 1) ground state has α = 0.5."""

    alpha: jax.Array = qv.param(default=1.0)
    period = None  # a trap: not periodic

    def __call__(self, x):
        return -jnp.abs(self.alpha) * jnp.sum(x**2, axis=-1, keepdims=True)


if __name__ == "__main__":
    model = qv.LogWavefunction((GaussianAnsatz(),))

    with tempfile.TemporaryDirectory() as tmpdir:
        result = qv.train(
            shape=(256, 1),
            model=model,
            optimizer=optax.adam(1e-2),
            hamiltonian=qv.HarmonicOscillatorHamiltonian(omega=1.0),
            training_config=qv.TrainingConfig(n_epochs=300, checkpoint_path=tmpdir, rng_seed=0),
            sampler_params=qv.SamplingConfig(
                step_size=0.5,
                chain_length=100,
                thermalization_steps=10,
                thinning_factor=5,
            ),
            model_name="gaussian-ansatz",  # provenance label, written to run_config.json
            model_args={},
        )

        best = result.best(n=1)[0]
        print(f"Best energy: {float(best.energy):.6f}  (exact: 0.5)")

        # Reloading needs the ansatz object: build the same one you trained. The parameters are read by name.
        run = qv.load_run(tmpdir, qv.LogWavefunction((GaussianAnsatz(),)))
        print(f"Loaded alpha = {float(run.params.terms[0].alpha):.4f}  (exact: 0.5000)")
