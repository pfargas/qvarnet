"""Component: the base class of every qvarnet model piece (Equinox), with trainability *declared* per field.

    import qvarnet as qv

    class GaussianEnvelope(qv.Component):
        alpha: Array = qv.param(default=0.1)   # trained
        power: int = qv.static(default=2)      # configuration: Python value, never traced

        def __call__(self, x):                 # x: (..., dof)
            return -(self.alpha**2) * jnp.sum(x**self.power, axis=-1, keepdims=True)

Rules, checked when the object is built:
- Every field is labelled ``param()`` (trained), ``const()`` (an array or sub-component that is never trained) or
  ``static()`` (Python configuration: ints, floats, strings, functions). Fields that hold Components, or tuples or
  lists of Components, need no label: their own fields carry the labels.
- A ``param()`` holds floating-point arrays only; Python numbers are converted, integers raise (they can never
  have a gradient). A ``static()`` field may not hold an array (Equinox hashes static fields).
- A leaf is trained if and only if its nearest labelled field is ``param()`` and no enclosing field is ``const()``.
  ``freeze(component)`` therefore makes every parameter inside ``component`` a constant.

Why not Equinox's usual ``eqx.is_inexact_array`` filter: it trains every float array it finds, so a stored grid,
box length or mass array would be optimised silently. Here nothing is trained unless a field says so.
"""

import dataclasses
from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jax.tree_util import DictKey, GetAttrKey, SequenceKey

__all__ = [
    "Component",
    "param",
    "const",
    "static",
    "freeze",
    "trainable",
    "with_params",
    "Frozen",
    "partition",
    "combine",
    "n_trainable",
]

_KEY = "qvarnet"


def _to_float_array(value):
    if (
        isinstance(value, (bool, np.bool_))
        or (hasattr(value, "dtype") and not jnp.issubdtype(value.dtype, jnp.inexact))
        or isinstance(value, int)
    ):
        raise TypeError(
            f"param() needs floating-point values, got {value!r}: an integer or boolean can never have a gradient. "
            "Write 1.0 instead of 1, or use static() if it is configuration."
        )
    if isinstance(value, float):
        # the default float dtype of the moment (float64 only under x64), *strongly* typed
        return jnp.asarray(value, dtype=jnp.result_type(float))
    if getattr(value, "weak_type", False):
        # a weakly typed array (jnp.asarray(0.3)) turns strong after the first optimizer update, which changes the
        # jit signature and recompiles the training step: store it strong from the start
        return jnp.asarray(value, dtype=value.dtype)
    return value


def param(*, converter=_to_float_array, **kwargs):
    """A trained field. ``default=`` and ``default_factory=`` work as for dataclasses."""
    return eqx.field(converter=converter, metadata={_KEY: "param"}, **kwargs)


def const(**kwargs):
    """A field that is never trained: an array (a grid, a table) or a frozen sub-component."""
    return eqx.field(metadata={_KEY: "const"}, **kwargs)


def static(**kwargs):
    """Python configuration (int, float, str, bool, function, tuple of those). Part of the compiled program."""
    return eqx.field(static=True, metadata={_KEY: "static"}, **kwargs)


def _is_array(v):
    return isinstance(v, (jax.Array, np.ndarray))


def _holds_components(v):
    if isinstance(v, Component):
        return True
    return isinstance(v, (tuple, list)) and len(v) > 0 and all(isinstance(c, Component) for c in v)


class Component(eqx.Module):
    """Base class of every model piece. See the module docstring for the labelling rules."""

    def __check_init__(self):
        for f in dataclasses.fields(self):
            label = f.metadata.get(_KEY)
            value = getattr(self, f.name, None)
            where = f"{type(self).__name__}.{f.name}"
            if label is None:
                if value is None or _holds_components(value):
                    continue
                raise TypeError(
                    f"{where} is not labelled. Use param() if it is trained, const() if it is a fixed array, or "
                    f"static() if it is configuration."
                )
            if label == "param":
                bad = [x for x in jax.tree.leaves(value) if not eqx.is_inexact_array(x)]
                if bad:
                    raise TypeError(f"{where} is a param() but holds non-float values: {bad[:3]}")
            if label == "static" and any(_is_array(x) for x in jax.tree.leaves(value)):
                raise TypeError(
                    f"{where} is static() but holds an array; use const() for a fixed array (static fields are hashed)."
                )


class Frozen(Component):
    """``inner`` with every parameter turned into a constant. Calls and attributes pass through to ``inner``."""

    inner: Any = const()

    def __call__(self, *args, **kwargs):
        return self.inner(*args, **kwargs)

    def __getattr__(self, name):
        if name == "inner":  # not yet set (during construction): no recursion
            raise AttributeError(name)
        return getattr(self.inner, name)


def freeze(component):
    """A copy of ``component`` that the optimiser cannot move."""
    return Frozen(component)


def _trainable_mask(model):
    """Bool pytree with the structure of ``model``: True on the leaves that are trained."""
    leaves, treedef = jax.tree_util.tree_flatten_with_path(model)
    mask = []
    for path, leaf in leaves:
        obj, label, frozen = model, None, False
        for key in path:
            if isinstance(key, GetAttrKey):
                if dataclasses.is_dataclass(obj):
                    fld = {f.name: f for f in dataclasses.fields(obj)}.get(key.name)
                    lab = fld.metadata.get(_KEY) if fld is not None else None
                    frozen = frozen or lab == "const"
                    label = lab if lab is not None else label
                obj = getattr(obj, key.name)
            elif isinstance(key, SequenceKey):
                obj = obj[key.idx]
            elif isinstance(key, DictKey):
                obj = obj[key.key]
            else:
                raise TypeError(f"unexpected pytree key {key!r} in a Component")
        mask.append(label == "param" and not frozen and eqx.is_inexact_array(leaf))
    return jax.tree_util.tree_unflatten(treedef, mask)


def partition(model):
    """Split ``model`` into ``(trainable, rest)``: two trees of its structure, with None where the other has a leaf."""
    return eqx.partition(model, _trainable_mask(model))


combine = eqx.combine


def trainable(model):
    """The trainable parameters of ``model`` (what the driver optimises and ``result.final_params`` holds)."""
    return partition(model)[0]


def with_params(model, params):
    """``model`` with its trainable parameters replaced by ``params`` (e.g. ``result.final_params``)."""
    return combine(params, partition(model)[1])


def n_trainable(model):
    """Number of trained scalars in ``model``."""
    return sum(x.size for x in jax.tree.leaves(partition(model)[0]))
