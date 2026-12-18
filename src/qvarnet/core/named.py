"""Pytrees <-> flat dicts of named arrays: the basis of checkpoints and of the regression goldens.

Names are the pytree paths (``"terms[1].coeffs"``), so a value is read back into the field it came from, whatever
the order of the fields. ``from_named`` refuses missing names, unexpected names and shape or dtype changes, instead
of filling fields by position.
"""

import jax
import numpy as np
from jax.tree_util import DictKey, GetAttrKey, SequenceKey

__all__ = ["to_named", "from_named"]


def _name(path):
    """Dotted path: attributes and dict keys joined by '.', sequence indices as [i] ("terms[1].coeffs")."""
    out = ""
    for k in path:
        if isinstance(k, SequenceKey):
            out += f"[{k.idx}]"
        elif isinstance(k, GetAttrKey):
            out += f".{k.name}"
        elif isinstance(k, DictKey):
            out += f".{k.key}"
        else:  # e.g. a NamedTuple field of an optimiser state
            out += f".{getattr(k, 'name', None) or getattr(k, 'key', None) or k}"
    return out.lstrip(".")


def to_named(tree):
    """``{name: np.ndarray}`` for every array leaf of ``tree`` (None leaves are skipped)."""
    return {_name(p): np.asarray(v) for p, v in jax.tree_util.tree_flatten_with_path(tree)[0]}


def from_named(like, named):
    """A copy of ``like`` with every leaf replaced by ``named[name]``. Raises on any mismatch."""
    leaves, treedef = jax.tree_util.tree_flatten_with_path(like)
    names = [_name(p) for p, _ in leaves]
    missing, extra = set(names) - set(named), set(named) - set(names)
    if missing or extra:
        raise KeyError(
            f"named arrays do not match the structure: missing {sorted(missing)}, unexpected {sorted(extra)}"
        )
    out = []
    for name, (_, ref) in zip(names, leaves):
        v = np.asarray(named[name])
        if v.shape != np.shape(ref) or v.dtype != np.asarray(ref).dtype:
            raise ValueError(
                f"{name}: stored {v.dtype}{list(v.shape)}, expected {np.asarray(ref).dtype}{list(np.shape(ref))}"
            )
        out.append(jax.numpy.asarray(v))
    return jax.tree_util.tree_unflatten(treedef, out)
