"""Pytest config: pin to single-thread CPU so tests are fast and deterministic
(GPU atomic reductions are non-deterministic). Must run before JAX is imported."""

import os

os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("XLA_FLAGS", "--xla_force_host_platform_device_count=1")
# Implicit rank promotion is forbidden in qvarnet (docs/dev/release-0.1.md). Set once, for the whole suite.
os.environ["JAX_NUMPY_RANK_PROMOTION"] = "raise"

import jax  # noqa: E402

from qvarnet.ansatz import MLP, GaussianEnvelope, LogWavefunction  # noqa: E402
from qvarnet.ansatz.functional import Functional  # noqa: E402


def make_ho_model(dof, seed=0):
    """Small log-wavefunction (tanh MLP [16, 16] + Gaussian envelope) on ``dof`` coordinates, for HO tests.

    The envelope is required for a *normalizable* |ψ|²: a bare tanh-MLP saturates to a
    constant log|ψ| at large |x|, so its |ψ|² has flat tails and warm-walker chains
    random-walk to infinity (energies diverge monotonically). The envelope makes the
    model physical under both warm and cold walker modes.
    """
    return LogWavefunction(
        (MLP(dof, [16, 16], 1, key=jax.random.PRNGKey(seed)), GaussianEnvelope())
    )


def fn(model):
    """``(params, apply)`` of a model: what the engine-level functions (energy_and_grads, QGT, ...) take."""
    f = Functional(model)
    return f.params, f.apply
