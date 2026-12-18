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


class LinenModel:
    """A Linen ``(params, apply)`` pair as a model ``m(x)``, the shape Hamiltonians now take. Removed with Linen.

    Closed-form derivatives are offered only when ``apply`` is a module's own ``apply`` (as before the port: a
    coordinate wrapper around it has no ``__self__`` and falls back to autodiff for everything).
    """

    def __init__(self, params, apply):
        self.params, self.apply = params, apply

    def __call__(self, x):
        return self.apply(self.params, x)

    def analytic_parts(self):
        owner = getattr(self.apply, "__self__", None)
        return (
            owner.analytic_parts() if owner is not None and hasattr(owner, "analytic_parts") else []
        )

    def analytic_derivs(self, x):
        return self.apply(self.params, x, method="analytic_derivs")

    def log_abs_ad(self, x):
        return self.apply(self.params, x, method="log_abs_ad")


def as_model(params, apply):
    """The engine's ``(params, apply)`` as a model: an Equinox model rebuilt from ``EqxApply``, else ``LinenModel``."""
    owner = getattr(apply, "__self__", None)
    if isinstance(owner, EqxApply):
        return combine(params, owner.rest)
    return LinenModel(params, apply)
