"""qv.Component labelling rules and the named-array round trip (core/component.py, core/named.py)."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from qvarnet.core.component import (
    Component,
    combine,
    const,
    freeze,
    n_trainable,
    param,
    partition,
    static,
)
from qvarnet.core.named import from_named, to_named


class Leaf(Component):
    w: jax.Array = param(default=0.5)
    table: jax.Array = const(default_factory=lambda: jnp.linspace(0.0, 1.0, 4))
    n: int = static(default=3)

    def __call__(self, x):
        return self.w * jnp.sum(x, axis=-1) + jnp.sum(self.table) * self.n


class Tree(Component):
    a: Leaf
    parts: tuple
    frozen: Component = None


def _tree():
    return Tree(a=Leaf(), parts=(Leaf(w=1.0), Leaf(w=2.0)), frozen=freeze(Leaf(w=3.0)))


def test_only_param_fields_are_trained():
    trainable, rest = partition(_tree())
    names = sorted(to_named(trainable))
    assert names == ["a.w", "parts[0].w", "parts[1].w"]  # not the tables, not the frozen leaf
    assert n_trainable(_tree()) == 3
    assert "frozen.inner.w" in to_named(rest) and "a.table" in to_named(rest)


def test_combine_restores_the_model():
    m = _tree()
    x = jnp.ones((2, 3))
    np.testing.assert_array_equal(combine(*partition(m)).a(x), m.a(x))


def test_gradient_reaches_params_only():
    m = Leaf()
    trainable, rest = partition(m)
    g = jax.grad(lambda t: combine(t, rest)(jnp.ones((1, 2)))[0])(trainable)
    assert to_named(g) == {"w": np.asarray(2.0, np.float32)}


def test_frozen_passes_calls_and_attributes_through():
    f = freeze(Leaf(w=3.0))
    x = jnp.ones((2, 3))
    np.testing.assert_array_equal(f(x), Leaf(w=3.0)(x))
    assert f.n == 3


def test_unlabelled_field_raises():
    class Bad(Component):
        w: jax.Array

    with pytest.raises(TypeError, match="not labelled"):
        Bad(w=jnp.zeros(3))


def test_unlabelled_python_number_raises():
    class Bad(Component):
        L: float

    with pytest.raises(TypeError, match="not labelled"):
        Bad(L=2.0)


def test_integer_param_raises():
    class Bad(Component):
        k: jax.Array = param()

    with pytest.raises(TypeError, match="never have a gradient"):
        Bad(k=1)
    with pytest.raises(TypeError, match="never have a gradient"):
        Bad(k=jnp.arange(3))


def test_array_in_static_raises():
    class Bad(Component):
        grid: tuple = static()

    with pytest.raises(TypeError, match="use const"):
        Bad(grid=jnp.zeros(3))


def test_python_float_param_follows_x64():
    assert Leaf().w.dtype == jnp.float32
    with jax.enable_x64(True):
        assert Leaf().w.dtype == jnp.float64


def test_named_round_trip_is_exact_and_by_name():
    m = _tree()
    named = to_named(m)
    named["parts[1].w"] = np.asarray(7.0, np.float32)
    back = from_named(m, named)
    assert float(back.parts[1].w) == 7.0 and float(back.parts[0].w) == 1.0


def test_from_named_refuses_mismatches():
    m = Leaf()
    named = to_named(m)
    with pytest.raises(KeyError, match="missing"):
        from_named(m, {k: v for k, v in named.items() if k != "w"})
    with pytest.raises(KeyError, match="unexpected"):
        from_named(m, {**named, "extra": np.zeros(1)})
    with pytest.raises(ValueError, match="table"):
        from_named(m, {**named, "table": np.zeros(5, np.float32)})


def test_params_are_never_weakly_typed():
    """A weak param turns strong after one optax update -> new jit signature -> the training step recompiles."""
    import jax.numpy as jnp

    from qvarnet.ansatz import GaussianEnvelope, LogJastrow

    for m in (
        GaussianEnvelope(),
        GaussianEnvelope(alpha=0.3),
        GaussianEnvelope(alpha=jnp.asarray(0.3)),
        LogJastrow(3),
    ):
        for leaf in jax.tree.leaves(m):
            assert not leaf.weak_type, m


def test_trainable_and_with_params_round_trip():
    import qvarnet as qv

    psi = qv.LogWavefunction(
        (qv.MLP(2, [4], key=jax.random.PRNGKey(0)), qv.GaussianEnvelope(alpha=0.3))
    )
    p = qv.trainable(psi)
    p2 = jax.tree.map(lambda a: a + 1.0, p)
    psi2 = qv.with_params(psi, p2)
    assert float(psi2.terms[1].alpha) == pytest.approx(1.3)
    x = jnp.ones((3, 2))
    assert jnp.array_equal(qv.with_params(psi, p)(x)[0], psi(x)[0])
