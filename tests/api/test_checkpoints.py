"""Checkpoints (core/serialization.py): the state saved by name, read back exactly, refused when it does not fit.

Also the converter from the pre-0.1 format (Flax msgpack of a Linen TrainState), on a file written by Flax itself.
"""

import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest
from conftest import make_ho_model

import qvarnet.ansatz as E
from qvarnet import TrainingConfig, train
from qvarnet.ansatz.functional import Functional
from qvarnet.core.named import to_named
from qvarnet.core.serialization import CHECKPOINT, FINAL, load_checkpoint, save_checkpoint
from qvarnet.physics.hamiltonian.continuous import HarmonicOscillatorHamiltonian
from qvarnet.vmc.convert import convert_checkpoint
from qvarnet.vmc.run_io import load_run
from qvarnet.vmc.state import VMCState

K = jax.random.PRNGKey(0)


def _trees_equal(a, b):
    la, ta = jax.tree.flatten(a)
    lb, tb = jax.tree.flatten(b)
    return ta == tb and all(np.array_equal(np.asarray(x), np.asarray(y)) for x, y in zip(la, lb))


def _model(hidden=8):
    return E.LogWavefunction((E.MLP(2, [hidden], 1, key=K), E.GaussianEnvelope()))


def _stepped_state(model, tx=None):
    """One optimizer step in, so opt_state and step are not at their initial values."""
    b = Functional(model)
    state = VMCState.create(apply_fn=b.apply, params=b.params, tx=tx or optax.adam(1e-2))
    return state.apply_gradients(grads=jax.tree.map(jnp.ones_like, b.params))


def _fresh(model, tx=None):
    b = Functional(model)
    return VMCState.create(apply_fn=b.apply, params=b.params, tx=tx or optax.adam(1e-2))


def test_state_round_trip(tmp_path):
    model = _model()
    state = _stepped_state(model)
    save_checkpoint(state, str(tmp_path))
    loaded = load_checkpoint(_fresh(model), str(tmp_path))
    assert int(loaded.step) == int(state.step) == 1
    assert _trees_equal(loaded.params, state.params)
    assert _trees_equal(loaded.opt_state, state.opt_state)


def test_file_is_named_and_readable_without_qvarnet(tmp_path):
    save_checkpoint(_stepped_state(_model()), str(tmp_path))
    with np.load(tmp_path / "checkpoints" / CHECKPOINT, allow_pickle=False) as f:
        names = set(f.files)
        assert str(f["format"]) == "qvarnet-checkpoint-1" and int(f["step"]) == 1
    assert {"params:terms[0].layers[0].kernel", "params:terms[1].alpha"} <= names
    assert "opt_state:[0].mu.terms[1].alpha" in names


def test_other_model_is_refused(tmp_path):
    save_checkpoint(_stepped_state(_model(hidden=8)), str(tmp_path))
    with pytest.raises(ValueError, match="terms\\[0\\].layers\\[0\\].kernel"):
        load_checkpoint(_fresh(_model(hidden=16)), str(tmp_path))  # same names, other shape


def test_other_optimizer_is_refused(tmp_path):
    save_checkpoint(_stepped_state(_model()), str(tmp_path))
    with pytest.raises(KeyError):
        load_checkpoint(
            _fresh(_model(), optax.chain(optax.clip_by_global_norm(1.0), optax.adam(1e-2))),
            str(tmp_path),
        )


def test_no_file_leaves_state_unchanged(tmp_path):
    fresh = _fresh(_model())
    assert load_checkpoint(fresh, str(tmp_path)) is fresh


def test_old_msgpack_next_to_missing_npz_raises(tmp_path):
    (tmp_path / "checkpoints").mkdir()
    (tmp_path / "checkpoints" / "checkpoint.msgpack").write_bytes(b"old")
    with pytest.raises(FileNotFoundError, match="pre-0.1 format"):
        load_checkpoint(_fresh(_model()), str(tmp_path))


@pytest.fixture(scope="module")
def finished_run(tmp_path_factory):
    path = str(tmp_path_factory.mktemp("run"))
    model = make_ho_model(2)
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


def test_load_run_default_gives_final_params(finished_run):
    path, model, result = finished_run
    run = load_run(path, model)
    assert _trees_equal(run.params, result.final_params)
    assert run.training_config.n_epochs == 3


def test_load_run_missing_file_raises(finished_run):
    path, model, _ = finished_run
    with pytest.raises(FileNotFoundError, match=FINAL):
        load_run(path, model, checkpoint_filename="nope.npz")


def test_convert_pre_01_checkpoint(tmp_path):
    """A pre-0.1 file (Flax TrainState with Linen-named parameters, chain(clip, adam) state), written by Flax as
    the old code did, converted to the 0.1 format for the same ansatz built from qvarnet components."""
    flax = pytest.importorskip("flax")
    from flax.training import train_state

    new = _model()  # MLP(2 -> 8 -> 1) + Gaussian envelope
    k = iter(jax.random.split(K, 8))
    linen_params = {  # how the Linen LogWavefunction(network=MLP([8]), envelope=GaussianEnvelope()) named them
        "params": {
            "network": {
                "CustomDense_0": {
                    "kernel": jax.random.normal(next(k), (2, 8)),
                    "bias": jax.random.normal(next(k), (8,)),
                },
                "CustomDense_1": {
                    "kernel": jax.random.normal(next(k), (8, 1)),
                    "bias": jax.random.normal(next(k), (1,)),
                },
            },
            "envelope": {"alpha": jax.random.normal(next(k), ())},
        }
    }
    tx = optax.chain(optax.clip_by_global_norm(1.0), optax.adam(1e-2))
    old = train_state.TrainState.create(apply_fn=None, params=linen_params, tx=tx)
    old = old.apply_gradients(grads=jax.tree.map(lambda a: 0.1 * jnp.ones_like(a), linen_params))
    old_file = tmp_path / "old" / "checkpoints" / "final_state.msgpack"
    old_file.parent.mkdir(parents=True)
    old_file.write_bytes(flax.serialization.to_bytes(old))

    out = tmp_path / "new" / "checkpoints" / "final_state.npz"
    convert_checkpoint(
        old_file, out, new, tx, slots={"network": "terms[0]", "envelope": "terms[1]"}
    )

    loaded = load_checkpoint(_fresh(new, tx), str(tmp_path / "new"), filename="final_state.npz")
    assert int(loaded.step) == 1
    p, o = to_named(loaded.params), to_named(loaded.opt_state)
    lp = old.params["params"]
    np.testing.assert_array_equal(
        p["terms[0].layers[1].kernel"], lp["network"]["CustomDense_1"]["kernel"]
    )
    np.testing.assert_array_equal(p["terms[1].alpha"], lp["envelope"]["alpha"])
    mu = old.opt_state[1][0].mu["params"]["network"]["CustomDense_0"][
        "kernel"
    ]  # Adam's first moment, renamed
    np.testing.assert_array_equal(o["[1][0].mu.terms[0].layers[0].kernel"], mu)
    assert int(o["[1][0].count"]) == 1


def test_convert_refuses_an_unknown_slot(tmp_path):
    flax = pytest.importorskip("flax")
    from flax.training import train_state

    tx = optax.adam(1e-2)
    linen_params = {"params": {"jastrow": {"lambda": jnp.ones(())}}}
    old = train_state.TrainState.create(apply_fn=None, params=linen_params, tx=tx)
    f = tmp_path / "checkpoints" / "x.msgpack"
    f.parent.mkdir()
    f.write_bytes(flax.serialization.to_bytes(old))
    with pytest.raises(KeyError, match="jastrow"):
        convert_checkpoint(
            f,
            tmp_path / "new" / "checkpoints" / "x.npz",
            _model(),
            tx,
            slots={"network": "terms[0]"},
        )
