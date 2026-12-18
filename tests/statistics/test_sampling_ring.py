"""The sampler draws the right multi-particle, periodic |psi|^2.

psi = prod_{i<j} |sin(pi (x_i - x_j) / L)| (LogJastrow, lambda = 1) on a ring of length L. Then |psi|^2 is the
circular unitary ensemble: a determinantal process whose pair correlation is known exactly for any N,

    g(r) = 1 - [ sin(N theta / 2) / (N sin(theta / 2)) ]^2,   theta = 2 pi r / L.

The minimum-image distance of an uncorrelated pair is uniform on [0, L/2]. g is normalised to the density rho = N/L,
and rho_2 integrates to N(N-1), not N^2, so the distribution of one pair's distance is (2/L) g(r) N/(N-1): the
expected histogram is n_pairs * (2/L) * g(r) * N/(N-1) * dr per sample.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from flax import linen as nn

from qvarnet.analysis.estimators.trained_wavefunction import TrainedWavefunction
from qvarnet.ansatz.compose import LogWavefunction
from qvarnet.ansatz.jastrow import LogJastrow
from qvarnet.physics.boundaries import PeriodicBoundary

N, L = 5, 5.0


class Zero(nn.Module):
    @nn.compact
    def __call__(self, x):
        return jnp.zeros(x.shape[:-1] + (1,), x.dtype)


def g_exact(r):
    th = 2 * np.pi * r / L
    return 1.0 - (np.sin(N * th / 2) / (N * np.sin(th / 2))) ** 2


@pytest.fixture(scope="module")
def cue_samples():
    model = LogWavefunction(
        network=Zero(), transform=PeriodicBoundary(L), jastrow=LogJastrow(n_particles=N, L=L)
    )
    params = model.init(jax.random.PRNGKey(0), jnp.zeros((1, N)))
    assert float(params["params"]["jastrow"]["lambda"]) == 1.0
    wf = TrainedWavefunction(model, params, n_particles=N, box_L=L, seed=3)
    return np.asarray(
        wf.sample(n_chains=512, n_steps=1600, burn_in=200, step_size=0.6, diagnose=False)
    )


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="finding 15: x - L floor(x/L) gives exactly L in float32 for x = -tiny",
)
def test_wrapped_samples_in_half_open_box(cue_samples):
    assert cue_samples.min() >= 0.0 and cue_samples.max() < L


def test_cue_pair_correlation(cue_samples):
    s = cue_samples
    assert s.min() >= 0.0 and s.max() <= L  # closed: see the xfail above

    i, j = np.triu_indices(N, k=1)
    d = np.abs(s[:, i] - s[:, j])
    d = np.minimum(d, L - d)
    bins = 20
    counts, edges = np.histogram(d.ravel(), bins=bins, range=(0.0, L / 2))
    centers, dr = 0.5 * (edges[:-1] + edges[1:]), edges[1] - edges[0]
    g_est = counts / (s.shape[0] * len(i) * (2 / L) * dr) * (N - 1) / N
    # Measured (2026-12-18): max |g_est - g| = 0.007 here, 0.005 with 4x more chains, 0.025 with 4x fewer steps, and
    # the worst bin moves: statistical noise, no bias above ~0.005. atol = 0.02 is ~3x the noise, far below the O(1)
    # structure of g (g(0) = 0, peak ~1.1); a sampler that ignored the Jastrow would give g = 1 and fail by ~1.
    np.testing.assert_allclose(g_est, g_exact(centers), atol=0.02)
