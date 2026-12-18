"""Regression cases: real uses of qvarnet, frozen at fixed parameters and samples.

Each case is a model, a Hamiltonian, a set of Laplacian methods to check, a sample batch and a parameter scale.
Parameters are drawn once from a seed and stored by name in the golden file, so the cases survive a change of
framework: after a migration only `params_from_named` (the name -> parameter mapping) has to be rewritten, and that
mapping is the checkpoint converter.

The components defined here (HardRodJastrow, PeriodicSplineOneBody, the two Hamiltonians) are verbatim copies of
the ones in projects/hard-rods and projects/quasiperiodic-bosons, so the harness also covers user-written code.
"""

from dataclasses import dataclass, field

import jax
import jax.numpy as jnp
import numpy as np
from flax import linen as nn
from flax import struct

from qvarnet.ansatz.compose import LogWavefunction
from qvarnet.ansatz.deep_set import DeepSet
from qvarnet.ansatz.envelopes import GaussianEnvelope
from qvarnet.ansatz.jastrow import BSplineJastrow, LogJastrow, _cubic_bspline
from qvarnet.ansatz.mlp import MLP
from qvarnet.ansatz.mlp_fermions import FermionicMLP
from qvarnet.physics.boundaries import PeriodicBoundary
from qvarnet.physics.hamiltonian.continuous import (
    ContinuousHamiltonian,
    HarmonicOscillatorHamiltonian,
)
from qvarnet.physics.hamiltonian.periodic import LatticeBoseHamiltonian
from qvarnet.physics.particles import Particles

B = 64  # samples per case


# --------------------------------------------------------------------------- user-side components (verbatim copies)
class HardRodJastrow(nn.Module):  # projects/hard-rods/src/hard_rods/qmc.py
    n_particles: int

    @nn.compact
    def __call__(self, y):
        sep = y[..., None, :] - y[..., :, None]
        mask = jnp.triu(jnp.ones((self.n_particles,) * 2, bool), 1)
        return jnp.sum(jnp.log(jnp.where(mask, jnp.abs(sep), 1.0)), (-2, -1))[..., None]


@struct.dataclass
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


class PeriodicSplineOneBody(nn.Module):  # projects/quasiperiodic-bosons/investigations/common.py
    L: float
    P: int = 201

    @nn.compact
    def __call__(self, x):
        c = jnp.asarray(self.param("coeffs", nn.initializers.zeros, (self.P,)))
        t = jnp.mod(x / (self.L / self.P), self.P)
        i = jnp.floor(t).astype(jnp.int32)
        j = jnp.arange(4).reshape((1,) * t.ndim + (4,))
        w = _cubic_bspline((t - i)[..., None] + 1.0 - j)
        u = jnp.sum(w * c[jnp.mod(i[..., None] - 1 + j, self.P)], axis=-1)
        return jnp.sum(u, axis=-1, keepdims=True)


@struct.dataclass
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


# --------------------------------------------------------------------------- cases
@dataclass(frozen=True)
class Case:
    name: str
    model: nn.Module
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
        LogWavefunction(
            network=MLP(hidden=[16, 16], output_dim=1, hidden_activation=nn.tanh),
            envelope=GaussianEnvelope(),
        ),
        HarmonicOscillatorHamiltonian(omega=1.0, particles=Particles(n=n, masses=(1.0, 2.0, 0.5))),
        x,
        laplacians=(
            "forward_ad",
            "full_hessian",
            "folx",
        ),  # hutchinson: float32 probes break x64 (docs/dev/release-0.1.md #1)
        notes="open boundary, MLP + Gaussian envelope, mass-imbalanced species (dof weights)",
    )


def _fermions_2d():
    n, d = 3, 2
    x = np.asarray(jax.random.normal(_key(1), (B, n * d), jnp.float64))
    return Case(
        "fermions_2d",
        LogWavefunction(
            network=FermionicMLP(architecture=[16], n_fermions=n, n_dim=d),
            envelope=GaussianEnvelope(),
        ),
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
        LogWavefunction(
            network=DeepSet(phi_hidden=[8], F_hidden=[8], hidden_internal_dim=8),
            envelope=GaussianEnvelope(),
            jastrow=HardRodJastrow(n_particles=n),
            n_particles=n,
        ),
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
        LogWavefunction(
            network=DeepSet(phi_hidden=[8], F_hidden=[8], hidden_internal_dim=8),
            transform=PeriodicBoundary(L),
            envelope=PeriodicSplineOneBody(L=L, P=40),
            jastrow=BSplineJastrow(
                n_particles=n, r_cut=L / 2, n_knots=33, cusp=0.2, L=L, mirror_end=mirror
            ),
            n_particles=n,
        ),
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
        LogWavefunction(
            network=MLP(hidden=[16], output_dim=1, hidden_activation=nn.tanh),
            transform=PeriodicBoundary(L),
            jastrow=LogJastrow(n_particles=n, L=L),
        ),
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
    """Random parameters (every leaf ~ N(0, scale²)), as {"envelope/alpha": array, ...}."""
    x0 = jnp.asarray(case.samples[:2])
    tmpl = case.model.init(jax.random.PRNGKey(seed), x0)["params"]
    flat = jax.tree_util.tree_flatten_with_path(tmpl)[0]
    keys = jax.random.split(jax.random.PRNGKey(seed + 1), len(flat))
    out = {}
    for k, (path, leaf) in zip(keys, flat):
        name = "/".join(p.key for p in path)
        out[name] = np.asarray(case.param_scale * jax.random.normal(k, leaf.shape, jnp.float64))
    return out


def params_from_named(case, named):
    """Named arrays -> the parameter object the model's apply takes. The only framework-specific function here."""
    tree = {}
    for name, v in named.items():
        node = tree
        *parents, leaf = name.split("/")
        for p in parents:
            node = node.setdefault(p, {})
        node[leaf] = jnp.asarray(v)
    return {"params": tree}


def named_from_params(params):
    """Inverse of params_from_named, for gradient-like pytrees with the parameters' structure."""
    flat = jax.tree_util.tree_flatten_with_path(params["params"] if "params" in params else params)[
        0
    ]
    return {"/".join(p.key for p in path): np.asarray(v) for path, v in flat}
