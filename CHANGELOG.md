# Changelog

## 0.1.0 — unreleased

First versioned release. Results are unchanged: fixed-parameter values of six real use cases
(`tests/regression`) and fixed-seed training traces (`tests/training/test_golden_trace.py`) match
the pre-0.1 code. How to port your code: [docs/migration-0.1.md](docs/migration-0.1.md).

### Changed
- Models are Equinox modules; Flax is no longer a dependency (only `qvarnet[convert]` needs it, to
  read old checkpoints).
- An ansatz is `LogWavefunction((term, ...), box=L)`: a sum of terms, coordinate maps chained with
  `Pipe` (which nests). Networks take `in_size` and `key`; boundaries give the sizes
  (`feature_dim`, `per_particle_dim`). Models are called directly, `psi(x)`.
- Ansatz pieces are `qv.Component`s, every field labelled `param`, `const` or `static`, and declare
  their period. With `box=L` a non-periodic term is refused when the model is built.
- Hamiltonians are Equinox modules: `local_energy(model, x, key=None)` takes the model and returns
  exactly `(batch,)`.
- Checkpoints are name-keyed `.npz` files, readable with `numpy.load`; loading checks the model and
  optimizer match. `convert_checkpoint` converts old `.msgpack` runs.
- The public API is importable from the top level: `import qvarnet as qv`.
- License: MIT.
- `jax_numpy_rank_promotion="raise"` holds across the library and the test suite: no implicit
  rank broadcasting.
- Documentation site (<https://pfargas.github.io/qvarnet/>) rebuilt on 0.1: the explainers,
  migration guide and an API reference generated from the docstrings; it builds with no warnings,
  checked by the test suite.

### Fixed
- `load_run` silently returned freshly initialised parameters when the checkpoint was missing; it
  now raises.
- `local_energy` on a batch of one sample returned a scalar instead of shape `(1,)`.
- Parameters given as Python floats were weakly typed and made the update step compile three times.
- The driver warns when model and sampler use boxes of different size.

### Removed
- Classes no project or test used: `HalfSpinNonInteractingFermion`, `FermionicMLP2ferms`,
  `LogExponentialMLPwithPenalty`, `LogExponentialMLPwithGaussianPenalty`,
  `JastrowLogExponentialMLPwithGaussianPenalty`, `MessagePassingGNN`, `SubtractCM`,
  `AppendPairwiseDiffs`, `BoundaryModel`.
