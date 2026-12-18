"""Run a Linen model and its Equinox twin on the same parameters and assert bit-identical results.

Compared: the output (or each output of a tuple), d(sum of outputs)/dx per sample, the parameter gradient of the
sum of outputs (matched by name through core/linen_names.py), and optionally a named method (closed-form derivs).
"""

import jax
import jax.numpy as jnp
import numpy as np
from flax import linen as nn

from qvarnet.core.component import combine, partition
from qvarnet.core.linen_names import linen_to_eqx
from qvarnet.core.named import from_named, to_named


def _total(out):
    return sum(jnp.sum(o) for o in out) if isinstance(out, tuple) else jnp.sum(out)


def assert_same_numbers(
    linen, eqx_model, x, *, method=None, linen_promotion="raise", seed=2, scale=0.4
):
    """``linen_promotion``: rank-promotion mode for the Linen side only; the Equinox side always runs under raise."""
    dtype = x.dtype
    with jax.numpy_rank_promotion(linen_promotion):
        # nn.Module.init, not linen.init: some Linen modules have a field named `init` that shadows the method
        tmpl = nn.Module.init(linen, jax.random.PRNGKey(1), x)
        leaves, treedef = jax.tree.flatten(tmpl)
        keys = jax.random.split(jax.random.PRNGKey(seed), max(len(leaves), 1))
        P_l = jax.tree.unflatten(
            treedef, [scale * jax.random.normal(k, a.shape, dtype) for k, a in zip(keys, leaves)]
        )

        f_l = lambda P, x: linen.apply(P, x)  # noqa: E731
        out_l = f_l(P_l, x)
        gx_l = jax.vmap(jax.grad(lambda P, xi: _total(f_l(P, xi[None])), 1), (None, 0))(P_l, x)
        gp_l = linen_to_eqx(to_named(jax.grad(lambda P: _total(f_l(P, x)))(P_l)))
        d_l = linen.apply(P_l, x, method=method) if method else None

    trainable, rest = partition(eqx_model)
    P_e = from_named(
        jax.tree.map(lambda a: a.astype(dtype), trainable), linen_to_eqx(to_named(P_l))
    )
    f_e = lambda P, x: combine(P, rest)(x)  # noqa: E731
    out_e = f_e(P_e, x)
    gx_e = jax.vmap(jax.grad(lambda P, xi: _total(f_e(P, xi[None])), 1), (None, 0))(P_e, x)
    gp_e = to_named(jax.grad(lambda P: _total(f_e(P, x)))(P_e))
    d_e = getattr(combine(P_e, rest), method)(x) if method else None

    outs_l = out_l if isinstance(out_l, tuple) else (out_l,)
    outs_e = out_e if isinstance(out_e, tuple) else (out_e,)
    assert len(outs_l) == len(outs_e)
    for a, b in zip(outs_e, outs_l):
        assert a.dtype == dtype and a.shape == b.shape, (a.dtype, a.shape, b.shape)
        np.testing.assert_array_equal(a, b)
    np.testing.assert_array_equal(gx_e, gx_l)
    assert set(gp_e) == set(gp_l), (sorted(gp_e), sorted(gp_l))
    for k in gp_l:
        np.testing.assert_array_equal(gp_e[k], gp_l[k], err_msg=k)
    if method:
        for a, b in zip(d_e, d_l):
            np.testing.assert_array_equal(a, b)
