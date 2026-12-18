"""Linen -> Equinox: dense layers, MLP and DeepSet compute exactly the same numbers in both frameworks."""

import jax
import jax.numpy as jnp
import pytest
from compare import assert_same_numbers
from flax import linen as nn

from qvarnet.ansatz import _eqx as E
from qvarnet.ansatz._eqx.networks import Dense
from qvarnet.ansatz.deep_set import DeepSet
from qvarnet.ansatz.exponential import LogAnalyticWavefunction
from qvarnet.ansatz.layers import CustomDense
from qvarnet.ansatz.mlp import MLP
from qvarnet.ansatz.mlp_fermions import FermionicMLP

K = jax.random.PRNGKey(
    9
)  # Equinox init key: irrelevant, the parameters are overwritten by the Linen ones

CASES = {
    "dense": (lambda: CustomDense(features=7), lambda: Dense(5, 7, key=K), (16, 5)),
    "dense_beta": (
        lambda: CustomDense(features=7, beta=0.5),
        lambda: Dense(5, 7, key=K, beta=0.5),
        (16, 5),
    ),
    "mlp": (lambda: MLP(hidden=[8, 8], output_dim=1), lambda: E.MLP(5, [8, 8], 1, key=K), (16, 5)),
    "mlp_leading_axes": (
        lambda: MLP(hidden=[8], output_dim=3),
        lambda: E.MLP(4, [8], 3, key=K),
        (6, 5, 4),
    ),
    "mlp_relu_out_act": (
        lambda: MLP(
            hidden=[8],
            output_dim=2,
            hidden_activation=nn.relu,
            has_output_activation=True,
            beta=0.7,
        ),
        lambda: E.MLP(
            5, [8], 2, key=K, activation=jax.nn.relu, has_output_activation=True, beta=0.7
        ),
        (16, 5),
    ),
    "deepset": (
        lambda: DeepSet(phi_hidden=[8], F_hidden=[8], hidden_internal_dim=6),
        lambda: E.DeepSet(2, [8], [8], 6, key=K),
        (16, 5, 2),
    ),
    "fermions_1d": (
        lambda: FermionicMLP(architecture=[8, 8], n_fermions=3),
        lambda: E.FermionicMLP(3, [8, 8], key=K),
        (16, 3),
    ),
    "fermions_2d": (
        lambda: FermionicMLP(architecture=[16], n_fermions=3, n_dim=2),
        lambda: E.FermionicMLP(3, [16], key=K, n_dim=2),
        (16, 6),
    ),
    "log_analytic": (LogAnalyticWavefunction, E.LogAnalyticWavefunction, (16, 4)),
}


@pytest.mark.parametrize("dtype", ["float32", "float64"])
@pytest.mark.parametrize("name", list(CASES))
def test_same_numbers(name, dtype):
    make_linen, make_eqx, shape = CASES[name]
    with jax.enable_x64(dtype == "float64"):
        x = jax.random.normal(jax.random.PRNGKey(0), shape, jnp.dtype(dtype))
        assert_same_numbers(make_linen(), make_eqx(), x)


def test_dense_rejects_wrong_input_size():
    with pytest.raises(ValueError, match="expects 5 inputs"):
        Dense(5, 7, key=K)(jnp.ones((3, 4)))
