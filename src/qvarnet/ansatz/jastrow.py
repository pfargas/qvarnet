"""Jastrow factors in log space: pair functions u(|x_i - x_j|), summed over pairs.

``LogJastrow(n, lam=..., L=None)``: λ · Σ log|x_i - x_j| (minimum image with ``L``).
``BSplineJastrow``: a learnable cubic-spline u(r) with closed-form derivatives (``derivs``).
``OrderedLinear1DJastrow``: hard rods on the ordered sector.

A Jastrow with ``L`` is L-periodic (``period``); without it, it is not periodic.
"""

import jax
from jax import numpy as jnp

from qvarnet.core.component import Component, param, static


def _cubic_bspline(t):
    """Cardinal cubic B-spline centred at 0, support [-2, 2], C^2."""
    a = jnp.abs(t)
    inner = (4.0 - 6.0 * a**2 + 3.0 * a**3) / 6.0
    outer = jnp.clip(2.0 - a, 0.0) ** 3 / 6.0
    return jnp.where(a < 1.0, inner, outer)


class LogJastrow(Component):
    """log J = λ Σ_{i<j} log|x_i - x_j| (open), or λ Σ_{i<j} log|sin(π (x_i - x_j) / L)| (periodic box L).

    x: (..., n_particles), 1D raw coordinates. Returns (..., 1).
    """

    n_particles: int = static()
    lam: jax.Array = param(default=1.0)
    L: float | None = static(default=None)

    @property
    def period(self):
        return self.L

    def __call__(self, x):
        dx = x[..., :, None] - x[..., None, :]
        r = jnp.abs(dx) if self.L is None else jnp.abs(jnp.sin(jnp.pi * dx / self.L))
        mask = jnp.triu(jnp.ones((self.n_particles, self.n_particles), bool), k=1)
        log_r = jnp.where(mask, jnp.log(r + 1e-10), 0.0)
        return (self.lam * jnp.sum(log_r, axis=(-2, -1)))[..., None]


class OrderedLinear1DJastrow(Component):
    """Hard-rod ordering penalty, no parameters. x: (..., n_particles). Returns (..., 1)."""

    n_particles: int = static()
    a_rod: float = static(default=1.0)
    barrier: float = static(default=1e4)
    period = None

    def __call__(self, x):
        xi = x[..., :, None]
        xj = x[..., None, :]
        idx = jnp.arange(self.n_particles)
        min_gap = self.a_rod * (idx[None, :] - idx[:, None])  # [i, j] = (j - i) a_rod
        margin = (xj - xi) - min_gap.reshape(
            (1,) * (x.ndim - 1) + min_gap.shape
        )  # explicit batch axes
        legal = margin > 0
        safe_margin = jnp.where(legal, margin, 1.0)
        log_term = jnp.where(legal, jnp.log(safe_margin + 1e-10), -self.barrier + margin)
        mask = jnp.triu(jnp.ones((self.n_particles, self.n_particles), bool), k=1)
        log_term = jnp.where(mask, log_term, 0.0)
        return (jnp.sum(log_term, axis=(-2, -1)))[..., None]


class BSplineJastrow(Component):
    """Pair Jastrow log J = Σ_{i<j} u(|x_i - x_j|), u a cubic B-spline with built-in constraints.

    See ansatz/jastrow.py::BSplineJastrow for the constraints (cusp, end conditions, mirror_end). x: (..., n_particles),
    1D raw coordinates. Returns (..., 1). Closed-form derivatives in ``derivs``.
    """

    coeffs: jax.Array = param()
    n_particles: int = static()
    r_cut: float = static()
    n_knots: int = static(default=8)
    cusp: float = static(default=0.0)
    L: float | None = static(default=None)
    mirror_end: bool = static(default=False)

    def __init__(
        self, n_particles, r_cut, n_knots=8, cusp=0.0, L=None, mirror_end=False, coeffs=None
    ):
        self.n_particles, self.r_cut, self.n_knots = n_particles, r_cut, n_knots
        self.cusp, self.L, self.mirror_end = cusp, L, mirror_end
        self.coeffs = jnp.zeros(n_knots - 1 + mirror_end) if coeffs is None else coeffs

    @property
    def period(self):
        return self.L  # minimum-image distances with r_cut <= L/2: exactly L-periodic

    def __check_init__(self):
        if self.L is not None and self.r_cut > self.L / 2:
            raise ValueError(
                f"r_cut={self.r_cut} > L/2={self.L / 2}: periodic u(r) would not be smooth."
            )
        if self.mirror_end and (self.L is None or abs(self.r_cut - self.L / 2) > 1e-12 * self.L):
            raise ValueError(
                f"mirror_end needs a periodic box and r_cut = L/2 (r_cut={self.r_cut}, L={self.L})."
            )
        if self.coeffs.shape != (self.n_knots - 1 + self.mirror_end,):
            raise ValueError(
                f"coeffs has shape {self.coeffs.shape}, expected ({self.n_knots - 1 + self.mirror_end},)"
            )

    def __call__(self, x):
        M = self.n_knots
        dr = self.r_cut / M
        c = self._full_coeffs(self.coeffs)
        r = jnp.abs(self._pair_dx(x))
        t = r / dr
        i = jnp.clip(jnp.floor(t), 0, M).astype(jnp.int32)
        j = jnp.arange(4).reshape((1,) * t.ndim + (4,))
        w = _cubic_bspline((t - i)[..., None] + 1.0 - j)
        c_pad = jnp.concatenate([c, jnp.zeros(1, c.dtype)])
        G = 64  # copies of c to spread the scatter-add of the gradient (see ansatz/jastrow.py)
        g = (jnp.arange(t.size, dtype=jnp.int32).reshape(t.shape) % G)[..., None]
        c_rep = jnp.broadcast_to(c_pad, (G, M + 4))
        u = jnp.sum(w * c_rep[g, i[..., None] + j], axis=-1)
        u = jnp.where(t < M, u, 0.0)
        mask = jnp.triu(jnp.ones((self.n_particles, self.n_particles), bool), k=1)
        return jnp.sum(jnp.where(mask, u, 0.0), axis=(-2, -1))[..., None]

    def _full_coeffs(self, c_free):
        M, dr = self.n_knots, self.r_cut / self.n_knots
        c_m1 = c_free[1] - 2.0 * dr * self.cusp if M > 2 else -2.0 * dr * self.cusp
        if self.mirror_end:
            top = jnp.stack([-c_free[M - 1] / 2, c_free[M - 1]])
            return jnp.concatenate([c_m1[None], c_free, top])
        return jnp.concatenate([c_m1[None], c_free, jnp.zeros(3)])

    def _pair_dx(self, x):
        dx = x[..., :, None] - x[..., None, :]
        if self.L is not None:
            dx = dx - self.L * jnp.round(dx / self.L)
        return dx

    def derivs(self, x):
        """Closed-form ∂_a log J and ∂²_a log J, each (..., n_particles)."""
        M, dr = self.n_knots, self.r_cut / self.n_knots
        c = self._full_coeffs(jnp.asarray(self.coeffs, x.dtype))
        c = jnp.concatenate([c, jnp.zeros(1, c.dtype)])
        c0, c1, c2, c3 = c[: M + 1], c[1 : M + 2], c[2 : M + 3], c[3 : M + 4]
        b1, b2, b3 = (c2 - c0) / 2, (c0 - 2 * c1 + c2) / 2, (-c0 + 3 * c1 - 3 * c2 + c3) / 6
        dx = self._pair_dx(x)
        t = jnp.abs(dx) / dr
        i = jnp.clip(jnp.floor(t), 0, M).astype(jnp.int32)
        f = t - i
        a1, a2, a3 = b1[i], b2[i], b3[i]
        eye = jnp.eye(self.n_particles, dtype=bool).reshape((1,) * (t.ndim - 2) + t.shape[-2:])
        live = ((t <= M) if self.mirror_end else (t < M)) & ~eye
        up = jnp.where(live, a1 + f * (2 * a2 + 3 * f * a3), 0.0) / dr
        upp = jnp.where(live, 2 * a2 + 6 * f * a3, 0.0) / dr**2
        return jnp.sum(up * jnp.sign(dx), axis=-1), jnp.sum(upp, axis=-1)
