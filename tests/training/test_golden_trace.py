"""Bit-identical regression net for the restructure.

Every phase of the restructure must reproduce these traces *exactly*. Statistical
agreement is not enough: this is a numerical code, and an exact match is the only
check that distinguishes a refactor bug from a legitimate change.

The scenarios are chosen to cover all three sampler call sites in ``train()``,
which are precisely what the sampler-protocol and ``train()`` decomposition phases
rewrite:

  ho_adam           plain MH  + adaptive step size + block-adaptive warmup
  rods_ordered      1d-ordered MH + particle-subset proposal + plain warmup
  rods_ordered_warm 1d-ordered MH + block-adaptive warmup (the ordered branch)

The starting parameters are stored by name in ``data/golden_<scenario>_params.npz`` and passed as
``init_params``, instead of being drawn from ``rng_seed`` by the framework's ``init``. That keeps the traces valid
across a change of framework (Linen -> Equinox): only ``params_from_named`` has to follow. The stored parameters are
exactly what Linen's ``model.init(PRNGKey(0), ...)`` drew when the traces were first recorded.

Regenerate ONLY when a trace change is deliberate and understood:

    PYTHONPATH=tests uv run python tests/training/test_golden_trace.py --update
"""

from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np
import optax
import pytest
from conftest import make_ho_model
from regression.cases import named_from_params, params_from_named

from qvarnet import ChainInitAndWarmupConfig, TrainingConfig, train
from qvarnet.ansatz.compose import LogWavefunction
from qvarnet.ansatz.envelopes import GaussianEnvelope
from qvarnet.ansatz.mlp import MLP
from qvarnet.core.coords import LabCoords
from qvarnet.physics.boundaries import NoBoundary
from qvarnet.physics.hamiltonian.continuous import HarmonicOscillatorHamiltonian
from qvarnet.sampling import OrderedMetropolis, ParticleSubsetMove

GOLDEN_DIR = Path(__file__).resolve().parents[1] / "data"
N_EPOCHS = 40
TRACKED = ("energy", "std", "error_of_mean", "step_size")


def _rods_model():
    return LogWavefunction(
        network=MLP(hidden=[32, 32], output_dim=1),
        transform=NoBoundary(),
        envelope=GaussianEnvelope(init=0.5),
        jastrow=None,
    )


SHAPES = {"ho_adam": (128, 1), "rods_ordered": (128, 5), "rods_ordered_warm": (128, 5)}


def _model(scenario: str):
    return make_ho_model() if scenario == "ho_adam" else _rods_model()


def _params_path(scenario: str) -> Path:
    return GOLDEN_DIR / f"golden_{scenario}_params.npz"


def initial_params(scenario: str):
    """The run's starting parameters, read by name (framework-independent)."""
    z = np.load(_params_path(scenario))
    return params_from_named({k: z[k] for k in z.files})


def _record_initial_params(scenario: str):
    """One-off: store what Linen's init draws from rng_seed=0, as the driver did before init_params was passed."""
    import jax
    import jax.numpy as jnp

    params = _model(scenario).init(jax.random.PRNGKey(0), jnp.ones(SHAPES[scenario]))
    np.savez(_params_path(scenario), **named_from_params(params))


def _eqx_model_and_params(scenario: str):
    """The same ansatz built from Equinox components, with the stored parameters put in by name."""
    import jax

    import qvarnet.ansatz._eqx as E
    from qvarnet.core.linen_names import linen_to_eqx_name
    from qvarnet.core.named import from_named

    k = jax.random.PRNGKey(0)  # irrelevant: every parameter is overwritten below
    if scenario == "ho_adam":
        model = E.LogWavefunction((E.MLP(1, [16, 16], 1, key=k), E.GaussianEnvelope()))
    else:
        model = E.LogWavefunction((E.MLP(5, [32, 32], 1, key=k), E.GaussianEnvelope()))
    slots = {"network": "terms[0]", "envelope": "terms[1]"}
    z = np.load(_params_path(scenario))
    named = {}
    for name in z.files:
        slot, rest = name.split("/", 1)
        named[f"{slots[slot]}.{linen_to_eqx_name('params.' + rest.replace('/', '.'))}"] = z[name]
    bridge = E.EqxApply(model)
    return model, from_named(bridge.params, named)


def _run(scenario: str, tmpdir: str, framework: str = "linen"):
    """One fixed-seed training run from stored initial parameters. Must stay byte-stable."""
    if framework == "eqx":
        model, init = _eqx_model_and_params(scenario)
    else:
        model, init = _model(scenario), initial_params(scenario)
    if scenario == "ho_adam":
        return train(
            shape=SHAPES[scenario],
            model=model,
            init_params=init,
            optimizer=optax.adam(1e-2),
            hamiltonian=HarmonicOscillatorHamiltonian(omega=1.0),
            training_config=TrainingConfig(
                n_epochs=N_EPOCHS,
                rng_seed=0,
                checkpoint_path=tmpdir,
                is_update_step_size=True,
                print_summary=False,
            ),
            initial_chain_config=ChainInitAndWarmupConfig(
                warmup_steps=50,
                warmup_step_size=0.5,
                warmup_adapt_step_size=True,
                warmup_n_blocks=5,
            ),
            sampler_params={
                "step_size": 0.6,
                "chain_length": 21,
                "thermalization_steps": 20,
                "thinning_factor": 1,
            },
            coord_mode=LabCoords(),
        )

    if scenario in ("rods_ordered", "rods_ordered_warm"):
        return train(
            shape=SHAPES[scenario],
            model=model,
            init_params=init,
            # lr 3e-4, not the notebook's 3e-3: at 3e-3 this ansatz runs away to
            # E ~ -29 within 40 epochs (jastrow=None has no impenetrability node,
            # so the wedge-restricted energy has no lower bound). A golden trace
            # must not sit on a numerical cliff -- see docs/notes/.
            optimizer=optax.adam(3e-4),
            hamiltonian=HarmonicOscillatorHamiltonian(omega=1.0),
            training_config=TrainingConfig(
                n_epochs=N_EPOCHS,
                rng_seed=0,
                checkpoint_path=tmpdir,
                print_summary=False,
            ),
            initial_chain_config=ChainInitAndWarmupConfig(
                warmup_steps=50,
                warmup_step_size=0.2,
                warmup_adapt_step_size=(scenario == "rods_ordered_warm"),
                warmup_n_blocks=5,
            ),
            sampler_params={
                "step_size": 0.2,
                "chain_length": 21,
                "thermalization_steps": 20,
                "thinning_factor": 1,
            },
            sampler=OrderedMetropolis(proposal=ParticleSubsetMove(n_move=1, n_dim=1)),
            coord_mode=LabCoords(),
        )

    raise ValueError(f"unknown scenario {scenario!r}")


def trace_of(scenario: str, framework: str = "linen") -> dict:
    with tempfile.TemporaryDirectory() as tmpdir:
        result = _run(scenario, tmpdir, framework)
    h = result.history
    out = {name: np.asarray(h.get(name), dtype=np.float64) for name in TRACKED}
    out["acceptance_rate"] = np.asarray(
        [float(np.mean(np.asarray(r["acceptance_rate"]))) for r in result.history],
        dtype=np.float64,
    )
    out["final_positions"] = np.asarray(result.final_positions, dtype=np.float64)
    out["final_step_size"] = np.asarray([result.final_step_size], dtype=np.float64)
    return out


SCENARIOS = ("ho_adam", "rods_ordered", "rods_ordered_warm")


@pytest.mark.parametrize("framework", ["linen", "eqx"])
@pytest.mark.parametrize("scenario", SCENARIOS)
def test_trace_is_bit_identical(scenario, framework):
    """Also for the same ansatz built from Equinox components: the driver must not care which it trains."""
    path = GOLDEN_DIR / f"golden_{scenario}.npz"
    if not path.is_file():
        pytest.skip(f"no golden for {scenario}; generate with --update")

    golden = np.load(path)
    actual = trace_of(scenario, framework)

    assert set(golden.files) == set(actual), (
        f"{scenario}: tracked quantities changed "
        f"(golden {sorted(golden.files)} vs {sorted(actual)})"
    )
    for name in sorted(actual):
        want, got = golden[name], actual[name]
        assert want.shape == got.shape, f"{scenario}/{name}: shape {got.shape} != {want.shape}"
        if np.array_equal(want, got):
            continue
        bad = int(np.sum(want != got))
        first = int(np.argmax((want != got).ravel()))
        raise AssertionError(
            f"{scenario}/{name}: trace diverged from the golden run.\n"
            f"  {bad}/{want.size} values differ; first at flat index {first}: "
            f"{want.ravel()[first]!r} -> {got.ravel()[first]!r}\n"
            f"  max |delta| = {np.max(np.abs(got - want)):.3e}\n"
            f"  A refactor must not change the numerics. If this change IS "
            f"intended, regenerate with `PYTHONPATH=tests uv run python "
            f"tests/training/test_golden_trace.py --update` and say why in the commit."
        )


def test_ho_golden_is_physically_sane():
    """Guards the golden itself: a corrupt baseline would silently bless a bug."""
    golden = np.load(GOLDEN_DIR / "golden_ho_adam.npz")
    energy = golden["energy"]
    assert np.all(np.isfinite(energy)), "golden HO trace contains non-finite energies"
    assert energy[-1] < energy[0], "golden HO run did not descend"
    assert 0.4 < float(np.mean(energy[-10:])) < 1.2, "golden HO tail is far from E0 = 0.5"


def test_rods_golden_stays_ordered():
    """The ordered sampler's whole purpose: x0 < x1 < ... < x4 in every chain."""
    for scenario in ("rods_ordered", "rods_ordered_warm"):
        pos = np.load(GOLDEN_DIR / f"golden_{scenario}.npz")["final_positions"]
        assert np.all(np.diff(pos, axis=-1) >= 0), f"{scenario}: final walkers not ordered"


def test_rods_golden_is_bounded():
    """The golden must not be a runaway trace: FP noise near a divergence would make
    bit-identity impossible to hold across honest refactors."""
    for scenario in ("rods_ordered", "rods_ordered_warm"):
        energy = np.load(GOLDEN_DIR / f"golden_{scenario}.npz")["energy"]
        assert np.all(np.isfinite(energy)), f"{scenario}: non-finite energy in golden"
        assert energy.min() > -5.0, (
            f"{scenario}: golden trace is diverging (min E = {energy.min():.3f}). "
            "Pick a stable configuration before freezing it as a baseline."
        )


if __name__ == "__main__":
    import sys

    if "--update" not in sys.argv:
        print(__doc__)
        raise SystemExit(1)

    GOLDEN_DIR.mkdir(parents=True, exist_ok=True)
    for scenario in SCENARIOS:
        if not _params_path(
            scenario
        ).is_file():  # never overwritten: the starting point is part of the golden
            _record_initial_params(scenario)
        trace = trace_of(scenario)
        path = GOLDEN_DIR / f"golden_{scenario}.npz"
        np.savez(path, **trace)
        e = trace["energy"]
        print(
            f"{scenario:20s} E: {e[0]:.6f} -> {e[-1]:.6f}  "
            f"acc {trace['acceptance_rate'][-1]:.3f}  "
            f"step {trace['final_step_size'][0]:.4f}  -> {path.name}"
        )
