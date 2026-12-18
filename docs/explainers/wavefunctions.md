# Building a wavefunction

An ansatz in qvarnet is a log-amplitude: a function of the coordinates `x` (shape `(..., dof)`,
`dof = n_particles * n_dim`) that returns `(log|ψ|, phase)`, each `(...,)`. You build it from
small pieces and add them up:

    log|ψ(x)| = Σ_k term_k(x)        phase(x) = Σ of the phases of the terms that have one

Every piece is a `qv.Component`, an [Equinox](https://docs.kidger.site/equinox/) module: an
immutable object that holds its own parameters. There is no `init` and no `apply`. You build the
object, and it is the function.

All code on this page runs as written (`tests/api/test_docs_snippets.py` checks that).

## A first ansatz

```python
import jax
import jax.numpy as jnp
import qvarnet as qv

N = 3                                   # particles in 1D, so dof = 3
k1, k2 = jax.random.split(jax.random.PRNGKey(0))

psi = qv.LogWavefunction((
    qv.MLP(in_size=N, hidden=[16, 16], key=k1),   # a network on the raw coordinates
    qv.GaussianEnvelope(alpha=0.5),               # -α² Σ x²: keeps |ψ|² normalisable
))

x = jax.random.normal(k2, (8, N))       # a batch of 8 configurations
log_abs, phase = psi(x)
assert log_abs.shape == phase.shape == (8,)
```

Networks take their input size and a random key when they are built; their parameters are drawn
right then. Envelopes, Jastrows and other small terms take their parameters as numbers
(`alpha=0.5`). `phase` is zero here, because no term returns one. `qv.FermionicMLP` does: it returns
`(log|det|, phase)`, and the phases of all terms are summed.

## Maps and `Pipe`: transforming coordinates first

A **map** transforms coordinates; a **term** returns a log-amplitude. `qv.Pipe(map, ..., term)`
applies the maps in order and then the term:

- `qv.PeriodicBoundary(L)` maps each coordinate to `[sin(2πx/L), cos(2πx/L)]`, so it doubles the size;
- `qv.PerParticle(N)` regroups `(..., N·f)` into `(..., N, f)`: one row per particle, what a
  permutation-invariant `DeepSet` reads.

Input sizes come from the maps, so switching the boundary rescales the network by itself:

```python
L = 6.0
bc = qv.PeriodicBoundary(L)                       # or qv.NoBoundary()

ring_mlp = qv.Pipe(bc, qv.MLP(in_size=bc.feature_dim(N), hidden=[16], key=k1))   # N -> 2N inputs
ring_set = qv.Pipe(bc, qv.PerParticle(N),
                   qv.DeepSet(in_size=bc.per_particle_dim(1), phi_hidden=[8], F_hidden=[8], key=k2))
```

Pipes nest. A pipe made only of maps is a map, so a feature pipeline can be written once and reused:

```python
features = qv.Pipe(bc, qv.PerParticle(N))       # a map
ring_set = qv.Pipe(features, qv.DeepSet(bc.per_particle_dim(1), [8], [8], key=k2))   # a term
```

A term cannot be followed by anything (`qv.Pipe(term, map)` raises), and a pipe that is still a map
cannot be used as a term.

A wrong size fails when you call the model, with the size in the message. `qv.check_shapes` runs
the same check without computing anything:

```python
qv.check_shapes(qv.LogWavefunction((ring_mlp,)), dof=N)        # fine

bad = qv.LogWavefunction((qv.Pipe(bc, qv.MLP(in_size=N, hidden=[16], key=k1)),))   # forgot feature_dim
try:
    qv.check_shapes(bad, dof=N)
except ValueError as e:
    assert "expects 3 inputs" in str(e)
```

## Periodic systems: `box=L`

Every piece declares its period: `None` (not periodic) or `L`. `LogWavefunction(terms, box=L)`
says the system is a periodic box of side `L`, and checks **when it is built** that every term has
period `L/k` for some integer k:

```python
psi_ring = qv.LogWavefunction(
    (ring_set,                                   # periodic: the pipe starts with PeriodicBoundary(L)
     qv.LogJastrow(N, lam=1.0, L=L)),            # Σ log|sin(π x_ij / L)|: periodic through L
    box=L,
)

try:
    qv.LogWavefunction((ring_set, qv.GaussianEnvelope()), box=L)   # a trap in a periodic box
except ValueError as e:
    assert "GaussianEnvelope" in str(e)
```

What each piece declares:

| piece | period |
|---|---|
| `GaussianEnvelope`, `PolynomialEnvelope`, `MLP`/`DeepSet`/`FermionicMLP` on raw coordinates | `None` |
| `Pipe(PeriodicBoundary(L), ...)` | `L`, whatever follows |
| `LogJastrow(n, L=L)`, `BSplineJastrow(..., L=L)` | `L` (`None` without `L`) |
| your own component | what you declare, see below |

Without `box`, nothing is checked: an open system can mix anything. With `box`, the sampler should
also wrap the walkers into the box (`SamplingConfig(box_L=L)`); see
[periodic-systems.md](periodic-systems.md).

## Writing your own piece

Subclass `qv.Component`, declare the fields, write `__call__`. Each field is labelled:

| label | holds | trained? |
|---|---|---|
| `qv.param(default=...)` | floating-point arrays (Python floats are converted) | yes |
| `qv.const(default=...)` | arrays or components that are never trained (a grid, masses) | no |
| `qv.static(default=...)` | Python configuration: ints, floats, strings, functions | no, and not traced by `jit` |

A field holding another component (or a tuple of them) needs no label: its own fields carry theirs.
An unlabelled array field raises when the object is built, so nothing is trained by accident.

```python
class CosineOneBody(qv.Component):
    """Σ_i a·cos(2π x_i / L): a periodic one-body term (e.g. a lattice potential's imprint)."""

    a: jax.Array = qv.param(default=0.3)
    L: float = qv.static(default=6.0)

    @property
    def period(self):          # required for use in a box; a class attribute `period = None` if not periodic
        return self.L

    def __call__(self, x):     # x: (..., dof) -> (..., 1) or (...,), or a (log_abs, phase) pair
        return jnp.sum(self.a * jnp.cos(2 * jnp.pi * x / self.L), axis=-1, keepdims=True)


psi_lattice = qv.LogWavefunction((ring_set, CosineOneBody(L=L), qv.LogJastrow(N, L=L)), box=L)
log_abs, _ = psi_lattice(x)
```

Optional, for speed: a term on the raw coordinates may define `derivs(x)` returning
`(∂_k log|ψ|, ∂²_k log|ψ|)`, each `(..., dof)`. The kinetic energy then takes that term in closed
form and differentiates only the rest (this is how `BSplineJastrow` stays cheap at large N).

## What gets trained

```python
print(qv.n_trainable(psi))                           # number of trained scalars

frozen = qv.LogWavefunction((psi.terms[0], qv.freeze(qv.GaussianEnvelope(alpha=0.7))))
assert qv.n_trainable(frozen) == qv.n_trainable(psi) - 1   # the envelope's α is now a constant
```

The driver trains exactly the `param` fields, and `result.final_params` holds them by the same
structure. Checkpoints store them by name (`"terms[1].alpha"`), so a value is always read back
into the field it came from; see `qv.load_run`.

## Training it

The model goes to the driver as it is:

```python
import optax

result = qv.VMC(
    shape=(64, N),                                    # (n_chains, dof)
    model=psi,
    optimizer=optax.adam(1e-2),
    hamiltonian=qv.HarmonicOscillatorHamiltonian(omega=1.0),
    training_config=qv.TrainingConfig(n_epochs=5, rng_seed=0, print_summary=False),
    sampler_params=qv.SamplingConfig(step_size=0.5, chain_length=11, thermalization_steps=10,
                                     thinning_factor=1),
).run()
```
