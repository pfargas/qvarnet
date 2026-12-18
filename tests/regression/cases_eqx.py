"""The regression cases of cases.py, built from the Equinox components, plus where each Linen slot went.

Each entry gives the Equinox model and ``slots``: the Linen prefix (``network``, ``envelope``, ``jastrow``) -> the
path of the same piece in the Equinox model. Together with core/linen_names.py this maps every golden parameter
name to its Equinox name, which is exactly what converting an old checkpoint needs.

The user-side components (HardRodJastrow, PeriodicSplineOneBody) are ported the way a user would port them:
labelled fields and a declared period.
"""

import jax
import jax.numpy as jnp
import numpy as np

import qvarnet.ansatz._eqx as E
from qvarnet.ansatz.jastrow import _cubic_bspline
from qvarnet.core.component import Component, param, static
from qvarnet.physics.boundaries import PeriodicBoundary

K = jax.random.PRNGKey(0)  # init key: irrelevant, parameters come from the golden files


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


def build(name):
    """(model, slots) for the case ``name`` of cases.py."""
    if name == "ho_mlp_masses":
        return E.LogWavefunction((E.MLP(3, [16, 16], 1, key=K), E.GaussianEnvelope())), {
            "network": "terms[0]",
            "envelope": "terms[1]",
        }
    if name == "fermions_2d":
        return E.LogWavefunction((E.FermionicMLP(3, [16], key=K, n_dim=2), E.GaussianEnvelope())), {
            "network": "terms[0]",
            "envelope": "terms[1]",
        }
    if name == "rods_deepset":
        net = E.Pipe(E.PerParticle(5), E.DeepSet(1, [8], [8], 8, key=K))
        return E.LogWavefunction((net, E.GaussianEnvelope(), HardRodJastrow(5))), {
            "network": "terms[0].steps[1]",
            "envelope": "terms[1]",
            "jastrow": "terms[2]",
        }
    if name.startswith("quasiperiodic_"):
        n, L = 7, 7.0
        bc = PeriodicBoundary(L)
        net = E.Pipe(bc, E.PerParticle(n), E.DeepSet(bc.per_particle_dim(1), [8], [8], 8, key=K))
        jas = E.BSplineJastrow(
            n, L / 2, n_knots=33, cusp=0.2, L=L, mirror_end=name.endswith("mirror")
        )
        return E.LogWavefunction((net, PeriodicSplineOneBody(L, P=40), jas), box=L), {
            "network": "terms[0].steps[2]",
            "envelope": "terms[1]",
            "jastrow": "terms[2]",
        }
    if name == "pbc_lattice_logjastrow":
        n, L = 4, 2.0 * np.pi
        bc = PeriodicBoundary(L)
        net = E.Pipe(bc, E.MLP(bc.feature_dim(n), [16], 1, key=K))
        return E.LogWavefunction((net, E.LogJastrow(n, L=L)), box=L), {
            "network": "terms[0].steps[1]",
            "jastrow": "terms[1]",
        }
    raise KeyError(name)
