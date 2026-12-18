# Road to 0.1 — working log

Branch `new-release`. Rule: no change in what the code computes, checked by `tests/regression` (fixed parameters,
float64, relative tolerance 1e-10; 1e-8 for SR-type solves). Deliberate changes regenerate the golden files with
`uv run python -m tests.regression.golden --update`, in their own commit, with the reason in the message.

## Decisions

| Date | Decision |
|---|---|
| 2026-12-18 | License: MIT. |
| 2026-12-18 | Framework: Equinox with a qvarnet `Component` base (trainability declared per field: `param`, `const`, `static`; an unlabelled array raises). Chosen over NNX and Linen after a side-by-side prototype: identical numbers and compiled programs, so the choice is about the API. |
| 2026-12-18 | Implicit rank promotion is forbidden: the suite runs with `jax_numpy_rank_promotion="raise"`. Third-party code that needs it (folx) is wrapped in a local `allow`. |
| 2026-12-18 | `LogWavefunction` becomes a composition of Components that declare their properties (periodicity, closed-form derivatives, phase, raw vs mapped input), so the PBC consistency checks can raise instead of warn. Backflow-style coordinate maps must fit this design; not implemented for 0.1. |
| 2026-12-18 | Old checkpoints are converted, not kept loadable. The name mapping in `tests/regression/cases.py::params_from_named` is the converter's core. |

## Findings (not yet fixed unless marked)

| # | Where | What | Severity |
|---|---|---|---|
| 1 | `physics/hamiltonian/laplacian.py:110` | Hutchinson Rademacher probes are hard-coded float32, so the float64 path raises a dtype error in `jvp`. float32 runs are unaffected. Excluded from the regression cases until fixed. | bug (x64 only) |
| 2 | `optim/qgt.py:154`, `:328`, `optim/tdvp.py:38` | `log_derivs - mean` broadcasts `(B, P) - (P,)` implicitly. **Fixed** (`keepdims` / `[None, :]`; bit-identical). | rule violation |
| 3 | `physics/hamiltonian/kinetic.py:106` | folx broadcasts implicitly inside its own JVP rules; fails under `raise`. **Fixed**: every folx call is wrapped in a local `allow`. | third-party |
| 4 | `tests/test_bspline_jastrow.py:8` | Sets `rank_promotion="raise"` at import, leaking into every later test file (22 order-dependent failures). **Fixed**: `raise` is set once in `tests/conftest.py`. | test bug |
| 5 | `physics/hamiltonian/continuous.py:91` | `local_energy` returns `kinetic.squeeze() + V.squeeze()`: with a batch of 1 the result is a scalar, not `(1,)`. | latent shape bug |
| 6 | `ansatz/compose.py:44,46` | Envelope/Jastrow outputs are `.reshape(log_abs.shape)`: any output with the right number of elements is accepted silently. | latent shape bug |
| 7 | `ansatz/compose.py:54`, `vmc/setup.py:36` | Periodicity is guessed from slot and type (`isinstance(transform, PeriodicBoundary)`), so a periodic envelope triggers a false warning (filtered in quasiperiodic-bosons). | design |
| 8 | `physics/hamiltonian/kinetic.py:49` | The analytic-derivative path finds the model through `model_apply.__self__` and calls methods by name string. | design (Linen) |
| 9 | folx on splines | `floor` and `rem` are not in folx's registry: folx falls back to a full Hessian for `PeriodicSplineOneBody`/`BSplineJastrow`. | performance |
| 10 | `physics/hamiltonian/*` | Hamiltonians are `flax.struct` dataclasses: part of the migration surface. | migration |
| 11 | `quasiperiodic-bosons/investigations/common.py::Fixed` | Users freeze components by turning arrays into tuples, because `model_apply` is a static (hashed) jit argument. | design |
| 12 | `projects/hard-rods/src/hard_rods/qmc.py::HardRodTrapHamiltonian` | `k * (N - k) * (y[..., 1:] - y[..., :-1])` broadcasts `(N-1,)` against `(B, N-1)`: the project cannot run under `raise`. Fixed only in the harness copy; the project is untouched. | user code |
| 13 | `tests/test_folx_kinetic.py:140` | The test's own analytic model broadcast implicitly. **Fixed**. | test bug |

## Status

- `tests/regression`: 6 cases (HO with masses, 2D fermions, hard rods, quasiperiodic with mirror and zero end
  conditions, PBC lattice), 318 quantities. Sensitive to a 1e-9 relative change of the parameters.
- After fixes 2–4 and 13, all 318 quantities are bit-identical to the golden files generated before the fixes, and
  the full suite passes under `raise` (145 tests).
