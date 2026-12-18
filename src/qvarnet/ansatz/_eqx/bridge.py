"""Run an Equinox model through the current (Linen-shaped) engine, during the migration.

The engine calls ``model_apply(params, x)`` and, for closed-form derivatives, ``model_apply(params, x, method=...)``
and ``model_apply.__self__.analytic_parts()``. ``EqxApply(model).apply`` provides exactly that. It goes away when
the engine takes Equinox models directly.
"""

from qvarnet.core.component import combine, partition


class EqxApply:
    def __init__(self, model):
        self.model = model
        self.params, self.rest = partition(model)

    def init(self, key=None, x=None):
        """The model's trainable parameters (already initialised when the model was built)."""
        return self.params

    def apply(self, params, x, method=None):
        m = combine(params, self.rest)
        return m(x) if method is None else getattr(m, method)(x)

    def analytic_parts(self):
        return self.model.analytic_parts() if hasattr(self.model, "analytic_parts") else []
