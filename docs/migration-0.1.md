# Moving to qvarnet 0.1

0.1 replaces Flax/Linen with [Equinox](https://docs.kidger.site/equinox/) and redesigns how an
ansatz is put together. **The numbers are the same**: for the same parameters, every model, local
energy, gradient and SR step is checked against values recorded with the previous version
(`tests/regression`), and fixed-seed training traces are reproduced bit for bit
(`tests/training/test_golden_trace.py`). What changes is how you write it.

New code below runs as written (it is tested); old code is marked *before*.

## Imports

Everything you need to build and run is at the top level:

```python
import jax
import jax.numpy as jnp
import equinox as eqx
import qvarnet as qv
```

## Building an ansatz

*Before*: named slots, lazy sizes, `init`/`apply`.

```py
psi = LogWavefunction(
    network=DeepSet(phi_hidden=[8], F_hidden=[8]),
    transform=PeriodicBoundary(L),
    envelope=PeriodicSplineOneBody(L=L),
    jastrow=BSplineJastrow(n_particles=N, r_cut=L / 2, L=L),
    n_particles=N,
)
params = psi.init(key, x)
log_abs, phase = psi.apply(params, x)
```

*Now*: a sum of terms; coordinate maps in front of a term with `Pipe`; networks get their input
size and a key; the model is called directly.

```python
N, L = 7, 7.0
key = jax.random.PRNGKey(0)
bc = qv.PeriodicBoundary(L)

psi = qv.LogWavefunction(
    (
        qv.Pipe(bc, qv.PerParticle(N), qv.DeepSet(bc.per_particle_dim(1), [8], [8], key=key)),
        qv.BSplineJastrow(n_particles=N, r_cut=L / 2, L=L),
    ),
    box=L,                                   # periodic system: every term is checked to be L-periodic
)
x = jax.random.uniform(key, (4, N), maxval=L)
log_abs, phase = psi(x)
```

The order of the terms does not matter for the physics. To reproduce old numbers bit for bit, list
them as network, envelope, Jastrow (the order the old class added them).

| before | now |
|---|---|
| `MLP(hidden=[16], output_dim=1, hidden_activation=nn.tanh)` | `qv.MLP(in_size, [16], 1, key=k, activation=jnp.tanh)` |
| `DeepSet(phi_hidden, F_hidden, hidden_internal_dim)` + `n_particles=` | `qv.Pipe(qv.PerParticle(N), qv.DeepSet(in_size, phi_hidden, F_hidden, hidden_internal_dim, key=k))` |
| `FermionicMLP(architecture=[16], n_fermions=N, n_dim=d)` | `qv.FermionicMLP(N, [16], key=k, n_dim=d)` |
| `transform=PeriodicBoundary(L)` | `qv.Pipe(qv.PeriodicBoundary(L), ...)` and `box=L` |
| `GaussianEnvelope(init=0.3)` | `qv.GaussianEnvelope(alpha=0.3)` |
| `LogJastrow(n_particles=N, lambda_init=0.5, L=L)` | `qv.LogJastrow(N, lam=0.5, L=L)` (`lambda` is a Python keyword) |
| input size inferred at `init` | `in_size=`: from `bc.feature_dim(dof)` or `bc.per_particle_dim(d)`, so switching the boundary rescales it |
| envelope on a ring: a warning, also for periodic envelopes | `box=L`: a non-periodic term raises when the model is built; periodic ones are accepted |
| invalid `BSplineJastrow` settings: error at first call | error when it is built |

More: [explainers/wavefunctions.md](explainers/wavefunctions.md).

## Your own ansatz pieces

*Before*:

```py
class CosineOneBody(nn.Module):
    L: float

    @nn.compact
    def __call__(self, x):
        a = self.param("a", nn.initializers.constant(0.3), ())
        return jnp.sum(a * jnp.cos(2 * jnp.pi * x / self.L), axis=-1, keepdims=True)
```

*Now*: every field labelled `param` (trained), `const` (fixed arrays) or `static` (configuration),
and a declared `period`:

```python
class CosineOneBody(qv.Component):
    a: jax.Array = qv.param(default=0.3)
    L: float = qv.static(default=7.0)

    @property
    def period(self):
        return self.L

    def __call__(self, x):
        return jnp.sum(self.a * jnp.cos(2 * jnp.pi * x / self.L), axis=-1, keepdims=True)
```

If the piece has closed-form derivatives (`derivs`), read the parameter as an attribute
(`self.coeffs`), not through `self.variables["params"]`.

## Hamiltonians

*Before*:

```py
@struct.dataclass
class MyHamiltonian(ContinuousHamiltonian):
    V0: float = 1.0
    mode: str = struct.field(pytree_node=False, default="soft")
```

*Now*: delete the decorator (subclassing is enough); `struct.field(pytree_node=False, ...)` becomes
`eqx.field(static=True, ...)`. `.replace(...)` still works.

```python
class MyHamiltonian(qv.ContinuousHamiltonian):
    V0: float = 1.0
    mode: str = eqx.field(static=True, default="soft")

    def potential_energy(self, samples):          # (batch, dof) -> (batch,)
        return self.V0 * jnp.sum(samples**2, axis=-1)
```

Calling one takes the model itself, not `(params, x, model.apply)`:

```python
ham = MyHamiltonian(V0=0.5)
e_loc = ham.local_energy(psi, x)                  # (batch,), always, also for a batch of one
t_loc = ham.kinetic_local_energy(psi, x)
```

`potential_energy` may return `(batch,)`, `(batch, 1)` or a scalar; any other shape now raises
instead of broadcasting.

## After training

`result.final_params` (and `result.best_params()`) hold the trained parameters. To get the model
with them, for `local_energy`, plotting or your own estimators:

```py
trained = qv.with_params(psi, result.final_params)
log_abs, phase = trained(x)
```

`qv.trainable(psi)` gives the parameters of a model, in the same structure. `qv.evaluate(model,
params, ...)` and `TrainedWavefunction(model, params, ...)` take that structure (before: the Linen
variables dict).

## Checkpoints

Runs are saved as `.npz` (`checkpoints/checkpoint.npz`, `final_state.npz`, `nan_checkpoint.npz`):
every parameter and optimizer-state array by name (`params:terms[1].alpha`). Open one with
`numpy.load`. Loading refuses a model or optimizer that does not match, instead of filling the wrong
fields.

- `qv.load_run(path, model)` now reads `final_state.npz` by default and **raises** if the file is
  missing. Before, it read `checkpoint.msgpack` and, if that did not exist, silently returned freshly
  initialised parameters.
- A run folder that holds an old `.msgpack` and no `.npz` raises instead of starting over.
- Walker positions, the RNG key and the MCMC step size are still not saved: resuming re-initialises
  and warms up the walkers, as before.

**Converting an old run** (needs `pip install "qvarnet[convert]"`, i.e. flax, only for reading the
old file):

```py
qv.convert_checkpoint(
    "old_run/checkpoints/final_state.msgpack",
    "new_run/checkpoints/final_state.npz",
    psi,                     # the same ansatz, built with 0.1
    optimizer,               # the same optax transformation as the old run
    slots={"network": "terms[0].steps[2]", "envelope": "terms[1]", "jastrow": "terms[2]"},
)
```

`slots` says where each old slot went in the new model: the path of that term. List the paths of a
model with `qvarnet.core.named.to_named(psi).keys()`. Layer names are renamed for you
(`CustomDense_0` → `layers[0]`, `lambda` → `lam`). Under SR with `grad_clip_norm`, the optimizer of
the old run was `optax.chain(optax.clip_by_global_norm(c), optimizer)`: pass that.

## Removed

Unused by any project or test, so dropped rather than ported (they remain in the git history):
`HalfSpinNonInteractingFermion` and `FermionicMLP2ferms` (they returned ψ, not log ψ),
`LogExponentialMLPwithPenalty`, `LogExponentialMLPwithGaussianPenalty`,
`JastrowLogExponentialMLPwithGaussianPenalty`, `MessagePassingGNN`, `SubtractCM`,
`AppendPairwiseDiffs`, `BoundaryModel`.
