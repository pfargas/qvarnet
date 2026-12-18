"""A model as the engine's ``(params, apply)`` pair: trainable parameters + a pure function of them."""

import equinox as eqx
import jax.numpy as jnp

from qvarnet.ansatz._eqx.bridge import EqxApply


def apply_of(model):
    """``apply(params, x)`` for ``model``. One per call: build it once per run (jit caches on it)."""
    if isinstance(model, eqx.Module):
        return EqxApply(model).apply
    return model.apply  # Linen: removed with Linen


def functional(model, key, init_shape):
    """``(params, apply)``. Equinox: the model's trainable parameters (already initialised, ``key`` unused).
    Linen: ``model.init(key, ones(init_shape))``."""
    if isinstance(model, eqx.Module):
        bridge = EqxApply(model)
        return bridge.params, bridge.apply
    return model.init(key, jnp.ones(init_shape)), model.apply
