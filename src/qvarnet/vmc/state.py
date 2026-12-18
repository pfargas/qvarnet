"""The live training state: parameters, optimizer state, step counter."""

import dataclasses
from collections.abc import Callable
from typing import Any

import equinox as eqx
import jax
import optax


class VMCState(eqx.Module):
    """Live VMC training state: ``step``, ``params``, ``opt_state``; ``apply_fn`` and ``tx`` ride along as static.

    Same update as Flax's ``TrainState`` (which it replaces): ``tx.update`` then ``optax.apply_updates``, step + 1.
    Per-epoch diagnostics live in ``MetricsHistory``, not here, so a snapshot of the state stays small.
    """

    step: jax.Array | int
    params: Any
    opt_state: Any
    apply_fn: Callable = eqx.field(static=True)
    tx: optax.GradientTransformation = eqx.field(static=True)

    @classmethod
    def create(cls, *, apply_fn, params, tx):
        """``step = 0`` and a freshly initialised optimizer state."""
        return cls(step=0, params=params, opt_state=tx.init(params), apply_fn=apply_fn, tx=tx)

    def apply_gradients(self, *, grads):
        updates, opt_state = self.tx.update(grads, self.opt_state, self.params)
        return self.replace(
            step=self.step + 1,
            params=optax.apply_updates(self.params, updates),
            opt_state=opt_state,
        )

    def replace(self, **changes):
        return dataclasses.replace(self, **changes)
