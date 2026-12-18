import dataclasses
from abc import abstractmethod

import equinox as eqx
import jax.numpy as jnp


class BaseHamiltonian(eqx.Module):
    """A Hamiltonian is an Equinox module: a frozen dataclass and a pytree.

    Subclass it and declare fields; no decorator. Fields that must not be traced by ``jit`` (strings, flags,
    integers used in Python control flow, objects) are ``eqx.field(static=True, default=...)``; plain numbers can be
    left as they are.
    """

    @abstractmethod
    def local_energy(self, model, samples, key=None):
        """E_loc(x) = Hψ(x)/ψ(x) for ``model`` (``model(x)`` -> log ψ) on ``samples`` (batch, dof). Returns (batch,)."""

    def replace(self, **changes):
        """A copy with some fields changed (as ``dataclasses.replace``)."""
        return dataclasses.replace(self, **changes)


def per_sample(e, batch, what):
    """``e`` as exactly (batch,): accepts (batch,), (batch, 1) or a scalar; anything else is a bug and raises."""
    if e.shape == (batch,):
        return e
    if e.shape == (batch, 1):
        return e[:, 0]
    if e.ndim == 0:
        return jnp.broadcast_to(e, (batch,))
    raise ValueError(
        f"{what} returned shape {e.shape}; expected ({batch},), ({batch}, 1) or a scalar"
    )
