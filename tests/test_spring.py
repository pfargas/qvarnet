"""SPRING (minSR with momentum towards the previous step) guards:

1. The Gram-dual closed form equals the parameter-space optimality condition
   (ÕᵀÕ/M + εI)u = 2Õᵀē/M + εμu_prev, u = D^{1/2}δ, and reduces to minSR at u_prev = 0.
2. It trains end-to-end, carries sr_prev in VMCState, and the carry survives a
   checkpoint round-trip.
"""

import flax
import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest
from conftest import make_ho_model
from jax.flatten_util import ravel_pytree

from qvarnet import TrainingConfig, train
from qvarnet.optim.qgt import QGTConfig, compute_natural_gradient_minsr
from qvarnet.physics.hamiltonian.continuous import HarmonicOscillatorHamiltonian
from qvarnet.vmc.training_step import compute_local_energy


def _problem():
    model = make_ho_model()
    key = jax.random.PRNGKey(0)
    batch = jax.random.normal(key, (12, 3)) * 0.5
    params = model.init(key, jnp.ones((1, 3)))
    e_loc = compute_local_energy(HarmonicOscillatorHamiltonian(omega=1.0), params, batch, model.apply)
    return model, params, batch, e_loc


def test_spring_closed_form():
    model, params, batch, e_loc = _problem()
    flat, unravel = ravel_pytree(params)
    P, M, eps, mu = flat.size, batch.shape[0], 1e-2, 0.9
    no_tr = dict(regularization=eps, max_state_change=None)
    prev = jax.random.normal(jax.random.PRNGKey(1), (P,)) * 1e-2

    spring, _, _ = compute_natural_gradient_minsr(
        params, batch, e_loc, model.apply, QGTConfig(spring_mu=mu, **no_tr), prev
    )
    assert spring.shape == (P,)

    # Reference: build Õ and solve the P×P normal equations directly.
    O = jax.vmap(jax.grad(lambda p, x: model.apply(unravel(p), x[None])[0].squeeze()), (None, 0))(
        flat, batch
    )
    assert O.shape == (M, P)
    Ob = O - O.mean(0)
    diag = jnp.mean(Ob**2, 0)
    cutoff = 1e-9 * jnp.max(diag) + 1e-30
    d_inv = jnp.where(diag > cutoff, 1.0 / jnp.sqrt(diag + cutoff), 0.0)
    Ot = Ob * d_inv
    u_prev = jnp.sqrt(diag) * prev
    A = Ot.T @ Ot / M + eps * jnp.eye(P)
    b = 2 * Ot.T @ (e_loc - e_loc.mean()) / M + eps * mu * u_prev
    ref = jnp.linalg.solve(A, b) * d_inv
    np.testing.assert_allclose(spring, ref, rtol=1e-2, atol=1e-3 * float(jnp.abs(ref).max()))

    # u_prev = 0 → plain minSR.
    zero, _, _ = compute_natural_gradient_minsr(
        params, batch, e_loc, model.apply, QGTConfig(spring_mu=mu, **no_tr), jnp.zeros(P)
    )
    plain, _, _ = compute_natural_gradient_minsr(params, batch, e_loc, model.apply, QGTConfig(**no_tr))
    np.testing.assert_allclose(zero, plain, rtol=1e-5, atol=1e-7)


def test_spring_rejects_bad_mu():
    with pytest.raises(ValueError, match="spring_mu"):
        QGTConfig(spring_mu=1.0)


def test_spring_trains_and_checkpoints(tmp_path):
    result = train(
        shape=(64, 1),
        model=make_ho_model(),
        optimizer=optax.sgd(0.02),
        hamiltonian=HarmonicOscillatorHamiltonian(omega=1.0),
        training_config=TrainingConfig(
            n_epochs=150, rng_seed=0, use_qgt=True, checkpoint_path=str(tmp_path),
            warm_walkers=False,
        ),
        qgt_config=QGTConfig(solver="minsr", learning_rate=0.02, regularization=1e-2, spring_mu=0.9),
        sampler_params={"step_size": 0.6, "chain_length": 200, "thermalization_steps": 50,
                        "thinning_factor": 2},
    )
    energies = np.array([s.energy for s in result.history])
    tail = float(np.mean(energies[-20:]))
    assert energies[0] > tail and np.isfinite(tail) and tail < 5.0, tail

    # The training checkpoint carries sr_prev; it restores into a zeros template
    # (SPRING resume) and into an sr_prev=None template (old-style VMCState).
    import glob
    import os

    from qvarnet.core.serialization import load_checkpoint
    from qvarnet.vmc.state import VMCState

    ckpts = glob.glob(os.path.join(str(tmp_path), "checkpoints", "*.msgpack"))
    assert ckpts, "no checkpoint written"
    raw = flax.serialization.msgpack_restore(open(ckpts[0], "rb").read())
    assert "sr_prev" in raw and float(np.abs(raw["sr_prev"]).max()) > 0

    params = make_ho_model().init(jax.random.PRNGKey(0), jnp.ones((1, 1)))
    tmpl = VMCState.create(apply_fn=None, params=params, tx=optax.sgd(0.02))
    name = os.path.basename(ckpts[0])
    zeros = tmpl.replace(sr_prev=jnp.zeros_like(ravel_pytree(params)[0]))
    np.testing.assert_allclose(load_checkpoint(zeros, str(tmp_path), name).sr_prev, raw["sr_prev"])
    assert load_checkpoint(tmpl, str(tmp_path), name).sr_prev is not None
