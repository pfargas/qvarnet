"""Checkpoints: what is written, and whether reading it back gives the same thing.

The format today is Flax msgpack of the whole VMCState (step, params, opt_state). Walker positions, the RNG key and
the MCMC step size are NOT in it. These tests pin the round trip before a converter to the Equinox format is
written. Known bugs are strict xfails (docs/dev/release-0.1.md).
"""

import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest
from conftest import make_ho_model

from qvarnet import TrainingConfig, train
from qvarnet.core.serialization import load_checkpoint, save_checkpoint
from qvarnet.physics.hamiltonian.continuous import HarmonicOscillatorHamiltonian
from qvarnet.vmc.run_io import load_run
from qvarnet.vmc.state import VMCState


def _trees_equal(a, b):
    la, ta = jax.tree.flatten(a)
    lb, tb = jax.tree.flatten(b)
    return ta == tb and all(np.array_equal(np.asarray(x), np.asarray(y)) for x, y in zip(la, lb))


def _stepped_state():
    """A VMCState one Adam step in, so opt_state and step are not at their initial values."""
    model = make_ho_model()
    params = model.init(jax.random.PRNGKey(0), jnp.ones((4, 2)))
    state = VMCState.create(apply_fn=model.apply, params=params, tx=optax.adam(1e-2))
    grads = jax.tree.map(jnp.ones_like, params)
    return model, params, state.apply_gradients(grads=grads)


def test_state_round_trip(tmp_path):
    model, params, state = _stepped_state()
    save_checkpoint(state, str(tmp_path), filename="checkpoint.msgpack")
    fresh = VMCState.create(apply_fn=model.apply, params=params, tx=optax.adam(1e-2))
    loaded = load_checkpoint(fresh, str(tmp_path), filename="checkpoint.msgpack")
    assert int(loaded.step) == int(state.step) == 1
    assert _trees_equal(loaded.params, state.params)
    assert _trees_equal(loaded.opt_state, state.opt_state)


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="finding 14: load_checkpoint defaults to 'vmc_last_state.msgpack', a name nothing writes",
)
def test_default_filenames_match(tmp_path):
    model, params, state = _stepped_state()
    save_checkpoint(state, str(tmp_path))
    fresh = VMCState.create(apply_fn=model.apply, params=params, tx=optax.adam(1e-2))
    assert int(load_checkpoint(fresh, str(tmp_path)).step) == 1


@pytest.fixture(scope="module")
def finished_run(tmp_path_factory):
    path = str(tmp_path_factory.mktemp("run"))
    model = make_ho_model()
    result = train(
        shape=(32, 2),
        model=model,
        optimizer=optax.adam(1e-2),
        hamiltonian=HarmonicOscillatorHamiltonian(omega=1.0),
        training_config=TrainingConfig(
            n_epochs=3, rng_seed=0, checkpoint_path=path, print_summary=False
        ),
        sampler_params={
            "step_size": 0.5,
            "chain_length": 10,
            "thermalization_steps": 5,
            "thinning_factor": 1,
        },
        model_name="ho_mlp",
        model_args={},
    )
    return path, model, result


def test_load_run_final_state_gives_final_params(finished_run):
    path, model, result = finished_run
    run = load_run(path, model, checkpoint_filename="final_state.msgpack")
    assert _trees_equal(run.params, result.final_params)
    assert run.training_config.n_epochs == 3


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="finding 14: load_run reads 'checkpoint.msgpack' by default, written only with save_checkpoints=True; "
    "otherwise it silently returns freshly initialised parameters",
)
def test_load_run_default_gives_final_params(finished_run):
    path, model, result = finished_run
    assert _trees_equal(load_run(path, model).params, result.final_params)
