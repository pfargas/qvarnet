"""Composing a wavefunction: maps, pipes and terms (Equinox).

    log|ψ(x)| = Σ_k term_k(x),    phase(x) = Σ of the phases of the terms that return one

Two kinds of pieces:

- a **map** transforms coordinates: ``PeriodicBoundary(L)`` (x -> [sin, cos]), ``PerParticle(N)`` (flat -> per
  particle), later backflow. A map declares ``period`` (None, or L if everything computed from its output is
  L-periodic) or ``transparent = True`` (it neither creates nor destroys periodicity, e.g. a reshape).
- a **term** returns log|ψ| as ``(..., 1)`` or ``(...,)``, or a pair ``(log_abs, phase)``. A term declares
  ``period``: None (not periodic) or L. Terms with a ``derivs(x)`` method get closed-form derivatives.

``Pipe(step, ..., step)`` chains them: every step but the last is a map. A pipe of maps is a map; a pipe ending in a
term is a term; pipes nest. Its period is that of its first non-transparent step.

``LogWavefunction(terms, box=L)`` declares a periodic system: every term must have period L (or L/k), checked when it
is built. Without ``box`` nothing is checked.
"""

from typing import Any

import jax
from jax import numpy as jnp

from qvarnet.core.component import Component, static

__all__ = ["MapStep", "PerParticle", "Pipe", "LogWavefunction", "is_map", "period_of"]


def is_map(step) -> bool:
    """Components say so with ``is_map``; a plain object (a boundary) is a map if it speaks the map protocol."""
    if isinstance(step, Component):
        return bool(getattr(step, "is_map", False))
    return hasattr(step, "transparent") or hasattr(step, "feature_dim")


def period_of(piece):
    """Declared period of a map or term: None (not periodic), a float, or "transparent". Raises if undeclared."""
    if getattr(piece, "transparent", False):
        return "transparent"
    if not hasattr(piece, "period"):
        raise TypeError(
            f"{type(piece).__name__} does not declare its periodicity. Add a class attribute `period = None` if it is "
            f"not periodic, or a property returning L if it is L-periodic."
        )
    return piece.period


class MapStep(Component):
    """A non-Component map (e.g. ``PeriodicBoundary``, a frozen dataclass) inside a pipe."""

    fn: Any = static()
    is_map = True

    def __call__(self, x):
        return self.fn(x)

    @property
    def transparent(self):
        return getattr(self.fn, "transparent", False)

    @property
    def period(self):
        return period_of(self.fn) if not self.transparent else None

    def feature_dim(self, n):
        return self.fn.feature_dim(n)

    def per_particle_dim(self, d):
        return self.fn.per_particle_dim(d)


class PerParticle(Component):
    """(..., N * f) -> (..., N, f): group each particle's features, for permutation-invariant networks."""

    n_particles: int = static()
    is_map = True
    transparent = True
    period = None

    def __call__(self, x):
        return x.reshape(*x.shape[:-1], self.n_particles, x.shape[-1] // self.n_particles)

    def feature_dim(self, n):
        return n

    def per_particle_dim(self, d):
        return d


class Pipe(Component):
    """``Pipe(map, ..., map[, term])``: apply the steps in order. A pipe of maps is a map; pipes nest."""

    steps: tuple

    def __init__(self, *steps):
        if not steps:
            raise ValueError("Pipe needs at least one step")
        wrapped = tuple(s if isinstance(s, Component) else MapStep(s) for s in steps)
        for i, s in enumerate(wrapped[:-1]):
            if not is_map(s):
                raise TypeError(
                    f"Pipe step {i} ({type(s).__name__}) is a term, so nothing can follow it; only maps can precede "
                    f"another step."
                )
        self.steps = wrapped

    @property
    def is_map(self):
        return is_map(self.steps[-1])

    @property
    def transparent(self):
        return all(period_of(s) == "transparent" for s in self.steps)

    @property
    def period(self):
        for s in self.steps:
            p = period_of(s)
            if p != "transparent":
                return p
        return None

    def feature_dim(self, n):
        for s in self.steps:
            n = s.feature_dim(n)
        return n

    def per_particle_dim(self, d):
        for s in self.steps:
            d = s.per_particle_dim(d)
        return d

    def __call__(self, x):
        for s in self.steps:
            x = s(x)
        return x


def _split(out):
    """Term output -> (log_abs (...,), phase (...,) or None)."""
    if isinstance(out, tuple):
        log_abs, phase = out
        return log_abs, phase
    if out.ndim >= 1 and out.shape[-1] == 1:
        return out[..., 0], None
    return out, None


class LogWavefunction(Component):
    """log|ψ| = Σ terms, phase = Σ phases. Returns ``(log_abs, phase)``, each ``(...,)``. See the module docstring."""

    terms: tuple
    box: float | None = static(default=None)

    def __init__(self, terms, box=None):
        terms = tuple(terms)
        if not terms:
            raise ValueError("LogWavefunction needs at least one term")
        for i, t in enumerate(terms):
            if not isinstance(t, Component):
                raise TypeError(f"term {i} ({type(t).__name__}) is not a qvarnet Component")
            if is_map(t):
                raise TypeError(
                    f"term {i} ({type(t).__name__}) is a map, not a term: end its Pipe with a term"
                )
        self.terms, self.box = terms, box

    def __check_init__(self):
        if self.box is None:
            return
        bad = []
        for i, t in enumerate(self.terms):
            p = period_of(t)
            ok = p not in (None, "transparent") and abs(self.box / p - round(self.box / p)) < 1e-9
            if not ok:
                bad.append(f"term {i} ({type(t).__name__}): period {p}")
        if bad:
            raise ValueError(
                f"LogWavefunction(box={self.box}) needs every term to be periodic with period box/k:\n  "
                + "\n  ".join(bad)
                + "\nA confining envelope (e.g. a Gaussian) has no place in a periodic box; a network on raw "
                "coordinates needs Pipe(PeriodicBoundary(L), ...)."
            )

    def _sum(self, terms, x):
        log_abs, phase = None, None
        for t in terms:
            la, ph = _split(t(x))
            log_abs = la if log_abs is None else log_abs + la
            if ph is not None:
                phase = ph if phase is None else phase + ph
        return log_abs, phase

    def __call__(self, x):
        log_abs, phase = self._sum(self.terms, x)
        return log_abs, (jnp.zeros_like(log_abs) if phase is None else phase)

    # ---- split used by the kinetic energy: closed-form part + autodiff part ----
    def analytic_parts(self):
        """Terms with closed-form ``derivs`` (on raw coordinates)."""
        return [t for t in self.terms if hasattr(t, "derivs")]

    def log_abs_ad(self, x):
        """log|ψ| of the terms without ``derivs``: what autodiff must handle. (...,)"""
        rest = [t for t in self.terms if not hasattr(t, "derivs")]
        if not rest:
            return jnp.zeros(x.shape[:-1], x.dtype)
        return self._sum(rest, x)[0]

    def analytic_derivs(self, x):
        """Σ of the closed-form (∂_k log|ψ|, ∂²_k log|ψ|), each (..., dof); zeros if none."""
        g, d2 = jnp.zeros_like(x), jnp.zeros_like(x)
        for t in self.analytic_parts():
            gt, d2t = t.derivs(x)
            g, d2 = g + gt, d2 + d2t
        return g, d2


def check_shapes(model, dof, dtype=jnp.float32):
    """Trace ``model`` on a (2, dof) batch without computing: raises a clear error on any size mismatch."""
    x = jax.ShapeDtypeStruct((2, dof), dtype)
    out = jax.eval_shape(model, x)
    for o in out if isinstance(out, tuple) else (out,):
        if o.shape != (2,):
            raise ValueError(
                f"{type(model).__name__} returned shape {o.shape} for a (2, {dof}) batch; expected (2,)"
            )
