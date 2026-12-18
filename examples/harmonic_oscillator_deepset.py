"""N = 10 bosons in a 1-D harmonic trap with a permutation-invariant DeepSet ansatz.

    log ψ(x) = F( Σ_i φ(x_i) ) - α² Σ_i x_i²

Non-interacting, so the exact answer is known: E₀ = N/2 and the density is
n(x) = N exp(-x²) / √π. The script trains, compares both, and saves a figure.

Run it:

    uv run python examples/harmonic_oscillator_deepset.py      # ~30 s on CPU
"""

import tempfile

import jax
import matplotlib.pyplot as plt
import numpy as np
import optax

import qvarnet as qv
from qvarnet.analysis.estimators import TrainedWavefunction

jax.config.update("jax_numpy_rank_promotion", "raise")

N = 10

if __name__ == "__main__":
    k_net = jax.random.PRNGKey(0)
    deepset = qv.DeepSet(
        in_size=1, phi_hidden=[16], F_hidden=[16], hidden_internal_dim=16, key=k_net
    )
    psi = qv.LogWavefunction(
        (
            qv.Pipe(qv.PerParticle(N), deepset),  # (..., N) -> (..., N, 1): one row per particle
            qv.GaussianEnvelope(alpha=0.5),
        )
    )

    with tempfile.TemporaryDirectory() as tmpdir:
        result = qv.train(
            shape=(512, N),
            model=psi,
            optimizer=optax.adam(1e-2),
            hamiltonian=qv.HarmonicOscillatorHamiltonian(omega=1.0),
            training_config=qv.TrainingConfig(n_epochs=150, checkpoint_path=tmpdir, rng_seed=0),
            sampler_params=qv.SamplingConfig(
                step_size=0.5, chain_length=40, thermalization_steps=20, thinning_factor=2
            ),
        )

    energy = np.asarray(result.history.get("energy"))
    tail = energy[-50:]
    print(
        f"E (last 50 epochs) = {tail.mean():.4f} ± {tail.std() / np.sqrt(len(tail)):.4f} "
        f"(naive error)   exact E₀ = {N / 2}"
    )

    wf = TrainedWavefunction.from_result(psi, result, n_particles=N, seed=1)
    wf.sample(n_chains=512, n_steps=400, burn_in=100)
    x, n = wf.density(bins=60, value_range=(-3.5, 3.5))
    n_exact = N * np.exp(-(x**2)) / np.sqrt(np.pi)
    print(
        f"density: max |n - n_exact| = {np.max(np.abs(n - n_exact)):.3f}   (peak n_exact = {n_exact.max():.3f})"
    )

    fig, (a, b) = plt.subplots(1, 2, figsize=(9, 3.5))
    a.plot(energy, lw=0.8)
    a.axhline(N / 2, color="k", ls="--", label="exact")
    a.set(xlabel="epoch", ylabel="E", ylim=(N / 2 - 0.5, N / 2 + 3), title="energy")
    a.legend()
    b.plot(x, n, ".", label="VMC")
    b.plot(x, n_exact, "k-", lw=1, label="exact")
    b.set(xlabel="x", ylabel="n(x)", title="density")
    b.legend()
    fig.tight_layout()
    fig.savefig("harmonic_oscillator_deepset.png", dpi=120)
    print("figure: harmonic_oscillator_deepset.png")
