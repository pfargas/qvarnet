"""Regression cases: real uses of qvarnet, frozen at fixed parameters and samples.

Each case is a model, a Hamiltonian, a set of Laplacian methods to check, a sample batch and a parameter scale.
Parameters are stored by name in the golden file ("terms[0].layers[0].kernel"), so they are read back into the
right field whatever the order of the fields.

The golden values were recorded with the Flax/Linen implementation (before 0.1) and re-keyed to the Equinox names
without being recomputed: these cases check that 0.1 computes the numbers the pre-0.1 code computed.

The components defined here (HardRodJastrow, PeriodicSplineOneBody, the two Hamiltonians) are the ones in
projects/hard-rods and projects/quasiperiodic-bosons, ported, so the harness also covers user-written code.
"""

from dataclasses import dataclass, field
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

import qvarnet.ansatz as E
from qvarnet.ansatz.functional import Functional
from qvarnet.ansatz.jastrow import _cubic_bspline
from qvarnet.core.component import Component, param, static
from qvarnet.core.named import from_named, to_named
from qvarnet.physics.boundaries import PeriodicBoundary
from qvarnet.physics.hamiltonian.continuous import (
    ContinuousHamiltonian,
    HarmonicOscillatorHamiltonian,
)
from qvarnet.physics.hamiltonian.periodic import LatticeBoseHamiltonian
from qvarnet.physics.particles import Particles

B = 64  # samples per case
K = jax.random.PRNGKey(0)  # init key: irrelevant, parameters come from the golden files


# --------------------------------------------------------------------------- user-side components (ported)
class HardRodJastrow(Component):  # projects/hard-rods, ported
    n_particles: int = static()
    period = None

    def __call__(self, y):
        sep = y[..., None, :] - y[..., :, None]
        mask = jnp.triu(jnp.ones((self.n_particles,) * 2, bool), 1)
        return jnp.sum(jnp.log(jnp.where(mask, jnp.abs(sep), 1.0)), (-2, -1))[..., None]


class PeriodicSplineOneBody(Component):  # projects/quasiperiodic-bosons, ported
    coeffs: jax.Array = param()
    L: float = static()
    P: int = static(default=201)

    def __init__(self, L, P=201, coeffs=None):
        self.L, self.P = L, P
        self.coeffs = jnp.zeros(P) if coeffs is None else coeffs

    @property
    def period(self):
        return self.L

    def __call__(self, x):
        c = self.coeffs
        t = jnp.mod(x / (self.L / self.P), self.P)
        i = jnp.floor(t).astype(jnp.int32)
        j = jnp.arange(4).reshape((1,) * t.ndim + (4,))
        w = _cubic_bspline((t - i)[..., None] + 1.0 - j)
        u = jnp.sum(w * c[jnp.mod(i[..., None] - 1 + j, self.P)], axis=-1)
        return jnp.sum(u, axis=-1, keepdims=True)


class HardRodTrapHamiltonian(
    ContinuousHamiltonian
):  # projects/hard-rods/src/hard_rods/qmc.py (offset dropped)
    rod_length: float = 0.0

    def potential_energy(self, y):
        N = y.shape[-1]
        k = jnp.arange(1, N)
        # [None, :] added: the original in projects/hard-rods broadcasts (N-1,) against (B, N-1) implicitly
        linear = (
            0.5 * self.rod_length * jnp.sum((k * (N - k))[None, :] * (y[..., 1:] - y[..., :-1]), -1)
        )
        return 0.5 * jnp.sum(y**2, -1) + linear


class BichromaticLatticeHamiltonian(
    ContinuousHamiltonian
):  # projects/quasiperiodic-bosons/helpers.py
    V1: float = 1.0
    V2: float = 0.0
    k: float = 1.0
    alpha: float = 13 / 21

    def potential_energy(self, samples):
        v = (
            self.V1 * jnp.sin(self.k * samples) ** 2
            + self.V2 * jnp.sin(self.alpha * self.k * samples) ** 2
        )
        return jnp.sum(v, axis=-1)


def _model(name):
    """The ansatz of case ``name``."""
    if name == "ho_mlp_masses":
        return E.LogWavefunction((E.MLP(3, [16, 16], 1, key=K), E.GaussianEnvelope()))
    if name == "fermions_2d":
        return E.LogWavefunction((E.FermionicMLP(3, [16], key=K, n_dim=2), E.GaussianEnvelope()))
    if name == "rods_deepset":
        net = E.Pipe(E.PerParticle(5), E.DeepSet(1, [8], [8], 8, key=K))
        return E.LogWavefunction((net, E.GaussianEnvelope(), HardRodJastrow(5)))
    if name.startswith("quasiperiodic_"):
        n, L = 7, 7.0
        bc = PeriodicBoundary(L)
        net = E.Pipe(bc, E.PerParticle(n), E.DeepSet(bc.per_particle_dim(1), [8], [8], 8, key=K))
        jas = E.BSplineJastrow(
            n, L / 2, n_knots=33, cusp=0.2, L=L, mirror_end=name.endswith("mirror")
        )
        return E.LogWavefunction((net, PeriodicSplineOneBody(L, P=40), jas), box=L)
    if name == "pbc_lattice_logjastrow":
        n, L = 4, 2.0 * np.pi
        bc = PeriodicBoundary(L)
        net = E.Pipe(bc, E.MLP(bc.feature_dim(n), [16], 1, key=K))
        return E.LogWavefunction((net, E.LogJastrow(n, L=L)), box=L)
    raise KeyError(name)


# --------------------------------------------------------------------------- cases
@dataclass(frozen=True)
class Case:
    name: str
    model: Any  # a qvarnet ansatz (Equinox module)
    hamiltonian: ContinuousHamiltonian
    samples: np.ndarray  # (B, dof), float64
    laplacians: tuple = ("forward_ad", "folx")
    param_scale: float = 0.3
    notes: str = field(default="", compare=False)


def _key(i):
    return jax.random.PRNGKey(1000 + i)


def _ho_masses():
    n = 3
    x = np.asarray(jax.random.normal(_key(0), (B, n), jnp.float64))
    return Case(
        "ho_mlp_masses",
        _model("ho_mlp_masses"),
        HarmonicOscillatorHamiltonian(omega=1.0, particles=Particles(n=n, masses=(1.0, 2.0, 0.5))),
        x,
        laplacians=(
            "forward_ad",
            "full_hessian",
            "folx",
        ),  # hutchinson: float32 probes break x64 (won't fix: Hutchinson is float32-only)
        notes="open boundary, MLP + Gaussian envelope, mass-imbalanced species (dof weights)",
    )


def _fermions_2d():
    n, d = 3, 2
    x = np.asarray(jax.random.normal(_key(1), (B, n * d), jnp.float64))
    return Case(
        "fermions_2d",
        _model("fermions_2d"),
        HarmonicOscillatorHamiltonian(omega=1.0),
        x,
        notes="Slater-determinant network with a sign, 3 spinless fermions in 2D",
    )


def _rods_deepset():
    n = 5
    gaps = np.asarray(jax.random.uniform(_key(2), (B, n), jnp.float64, 0.05, 0.8))
    y = np.cumsum(gaps, axis=-1) - gaps.sum(-1, keepdims=True) / 2  # sorted, separated
    return Case(
        "rods_deepset",
        _model("rods_deepset"),
        HardRodTrapHamiltonian(rod_length=0.3),
        y,
        notes="hard-rods paper ansatz (DeepSet + Gaussian + log|y_i - y_j| Jastrow), user Hamiltonian",
    )


def _quasiperiodic(mirror):
    n = 7
    L = float(n)
    x = np.asarray(jax.random.uniform(_key(3 + mirror), (B, n), jnp.float64, 0.0, L))
    return Case(
        f"quasiperiodic_{'mirror' if mirror else 'zero_end'}",
        _model(f"quasiperiodic_{'mirror' if mirror else 'zero_end'}"),
        BichromaticLatticeHamiltonian(V1=2.0, V2=1.5, k=np.pi, alpha=3 / 7),
        x,
        notes="quasiperiodic-bosons production ansatz: DeepSet on [sin,cos], periodic u1 spline, u2 B-spline "
        "with closed-form derivatives (analytic path in kinetic_log)",
    )


def _pbc_lattice():
    n, L = 4, 2.0 * np.pi
    x = np.asarray(jax.random.uniform(_key(5), (B, n), jnp.float64, 0.0, L))
    return Case(
        "pbc_lattice_logjastrow",
        _model("pbc_lattice_logjastrow"),
        LatticeBoseHamiltonian(a=L, V0=0.7, g=0.5, sigma=0.8, boundary=PeriodicBoundary(L)),
        x,
        laplacians=("forward_ad",),
        param_scale=0.2,
        notes="library periodic Hamiltonian (soft pair interaction) + sin-form log Jastrow",
    )


def all_cases():
    with jax.enable_x64(True):  # samples are drawn in float64; local, so the flag never leaks
        return [
            _ho_masses(),
            _fermions_2d(),
            _rods_deepset(),
            _quasiperiodic(True),
            _quasiperiodic(False),
            _pbc_lattice(),
        ]


# --------------------------------------------------------------------------- parameters by name
def init_named(case, seed=0):
    """Random float64 parameters (every leaf ~ N(0, scale²)), by name. Only for regenerating the goldens."""
    flat = to_named(Functional(case.model).params)
    keys = jax.random.split(jax.random.PRNGKey(seed + 1), len(flat))
    return {
        name: np.asarray(case.param_scale * jax.random.normal(k, v.shape, jnp.float64))
        for k, (name, v) in zip(keys, flat.items())
    }


def params_from_named(case, named):
    """Named arrays -> the model's trainable parameters, in float64. Call inside ``jax.enable_x64``."""
    like = jax.tree.map(lambda a: a.astype(jnp.float64), Functional(case.model).params)
    return from_named(like, named)


named_from_params = (
    to_named  # gradient-like pytrees with the parameters' structure -> {name: array}
)
