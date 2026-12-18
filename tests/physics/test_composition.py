"""Rules of the Equinox composition (ansatz/_eqx/compose.py): pipes, nesting, declared periods, the box check."""

import warnings

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import qvarnet.ansatz as E
from qvarnet.core.component import Component, param
from qvarnet.physics.boundaries import NoBoundary, PeriodicBoundary

N, L = 4, 6.0
K = jax.random.PRNGKey(0)
bc = PeriodicBoundary(L)


class CosineOneBody(Component):
    a: jax.Array = param(default=0.3)

    @property
    def period(self):
        return L

    def __call__(self, x):
        return jnp.sum(self.a * jnp.cos(2 * np.pi * x / L), axis=-1, keepdims=True)


class Undeclared(Component):
    a: jax.Array = param(default=0.3)

    def __call__(self, x):
        return jnp.sum(self.a * x, axis=-1, keepdims=True)


def _x():
    return jax.random.uniform(jax.random.PRNGKey(1), (3, N), maxval=L)


def test_nested_pipes_equal_flat_pipe():
    features = E.Pipe(bc, E.PerParticle(N))
    assert features.is_map and features.period == L
    net = E.DeepSet(bc.per_particle_dim(1), [8], [8], 4, key=K)
    nested, flat = E.Pipe(features, net), E.Pipe(bc, E.PerParticle(N), net)
    assert not nested.is_map
    np.testing.assert_array_equal(nested(_x()), flat(_x()))
    assert features.per_particle_dim(1) == 2 and features.feature_dim(N) == 2 * N


def test_term_in_the_middle_of_a_pipe_raises():
    with pytest.raises(TypeError, match="nothing can follow it"):
        E.Pipe(E.MLP(N, [4], 1, key=K), bc)


def test_pipe_of_maps_is_not_a_term():
    with pytest.raises(TypeError, match="is a map, not a term"):
        E.LogWavefunction((E.Pipe(bc, E.PerParticle(N)),))


def test_periodic_model_in_box_builds_and_is_periodic():
    # float64: in float32, x + L loses bits and log|sin| near a coincidence amplifies them (~1e-5 relative)
    with jax.enable_x64(True):
        psi = E.LogWavefunction(
            (
                E.Pipe(bc, E.MLP(bc.feature_dim(N), [8], 1, key=K)),
                CosineOneBody(),
                E.LogJastrow(N, L=L),
            ),
            box=L,
        )
        x = jax.random.uniform(jax.random.PRNGKey(1), (3, N), jnp.float64, maxval=L)
        np.testing.assert_allclose(psi(x)[0], psi(x + L)[0], rtol=1e-12)


def test_trap_in_box_raises():
    with pytest.raises(ValueError, match="GaussianEnvelope"):
        E.LogWavefunction((CosineOneBody(), E.GaussianEnvelope()), box=L)


def test_network_on_raw_coordinates_in_box_raises():
    with pytest.raises(ValueError, match="MLP"):
        E.LogWavefunction((E.MLP(N, [4], 1, key=K),), box=L)


def test_period_must_divide_box():
    E.LogWavefunction((E.LogJastrow(N, L=L / 2),), box=L)  # L/2-periodic is L-periodic
    with pytest.raises(ValueError, match="period"):
        E.LogWavefunction((E.LogJastrow(N, L=4.0),), box=L)


def test_undeclared_period_raises_only_in_a_box():
    E.LogWavefunction((Undeclared(),))  # open system: no check
    with pytest.raises(TypeError, match="does not declare its periodicity"):
        E.LogWavefunction((Undeclared(),), box=L)


def test_open_boundary_map_is_transparent():
    p = E.Pipe(NoBoundary(), E.MLP(N, [4], 1, key=K))
    assert p.period is None


def test_phase_and_log_abs_shapes():
    psi = E.LogWavefunction((E.FermionicMLP(N, [8], key=K), E.GaussianEnvelope()))
    log_abs, phase = psi(jax.random.normal(K, (5, N)))
    assert log_abs.shape == phase.shape == (5,)


def test_check_shapes_reports_size_mismatch():
    psi = E.LogWavefunction(
        (E.Pipe(bc, E.MLP(N, [4], 1, key=K)),), box=L
    )  # forgot feature_dim: N, not 2N
    with pytest.raises(ValueError, match="expects 4 inputs"):
        E.check_shapes(psi, N)


def test_driver_warns_when_model_and_sampler_boxes_differ():
    from qvarnet.sampling.config import SamplingConfig
    from qvarnet.vmc.setup import _warn_on_pbc_mismatch

    psi = E.LogWavefunction((E.LogJastrow(N, L=L),), box=L)
    cfg = dict(step_size=0.5, chain_length=11, thermalization_steps=10, thinning_factor=1)
    with pytest.warns(UserWarning, match="differ"):
        _warn_on_pbc_mismatch(psi, SamplingConfig(box_L=L + 1.0, **cfg))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        _warn_on_pbc_mismatch(psi, SamplingConfig(box_L=L, **cfg))  # same box: silent
