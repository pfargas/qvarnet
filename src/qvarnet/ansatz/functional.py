"""A model as the engine's ``(params, apply)`` pair: trainable parameters + a pure function of them.

The engine differentiates with respect to ``params`` only; everything else in the model (constants, static
configuration) is closed over. ``as_model`` goes the other way, back to a model ``m(x)`` for the Hamiltonians.
"""

from qvarnet.core.component import combine, partition

__all__ = ["Functional", "FunctionModel", "apply_of", "functional", "as_model"]


class Functional:
    """``model`` split into ``params`` (trainable) and the rest; ``apply(params, x)`` puts them back together."""

    def __init__(self, model):
        self.model = model
        self.params, self.rest = partition(model)

    def apply(self, params, x, method=None):
        m = combine(params, self.rest)
        return m(x) if method is None else getattr(m, method)(x)


class FunctionModel:
    """A plain function ``apply(params, x)`` as a model ``m(x)``: no closed-form parts, autodiff for everything.

    What the engine sees when ``apply`` is wrapped (e.g. by Jacobi coordinates)."""

    def __init__(self, params, apply):
        self.params, self.apply = params, apply

    def __call__(self, x):
        return self.apply(self.params, x)


def apply_of(model):
    """``apply(params, x)`` for ``model``. Build it once per run: jit caches on it."""
    return Functional(model).apply


def functional(model):
    """``(params, apply)``: the model's trainable parameters and the function that puts them back."""
    f = Functional(model)
    return f.params, f.apply


def as_model(params, apply):
    """The engine's ``(params, apply)`` as a model ``m(x)``: the original model rebuilt when ``apply`` comes from
    ``Functional`` (closed-form derivatives available), else a ``FunctionModel``."""
    owner = getattr(apply, "__self__", None)
    if isinstance(owner, Functional):
        return combine(params, owner.rest)
    return FunctionModel(params, apply)
