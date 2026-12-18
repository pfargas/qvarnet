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
| 1 | `physics/hamiltonian/laplacian.py:110` | Hutchinson Rademacher probes are hard-coded float32, so the float64 path raises a dtype error in `jvp`. float32 runs are unaffected. Excluded from the regression cases. **Won't fix for now** (2026-12-18): Hutchinson stays float32-only. | bug (x64 only) |
| 2 | `optim/qgt.py:154`, `:328`, `optim/tdvp.py:38` | `log_derivs - mean` broadcasts `(B, P) - (P,)` implicitly. **Fixed** (`keepdims` / `[None, :]`; bit-identical). | rule violation |
| 3 | `physics/hamiltonian/kinetic.py:106` | folx broadcasts implicitly inside its own JVP rules; fails under `raise`. **Fixed**: every folx call is wrapped in a local `allow`. | third-party |
| 4 | `tests/test_bspline_jastrow.py:8` | Sets `rank_promotion="raise"` at import, leaking into every later test file (22 order-dependent failures). **Fixed**: `raise` is set once in `tests/conftest.py`. | test bug |
| 5 | `physics/hamiltonian/continuous.py:91` | `local_energy` returns `kinetic.squeeze() + V.squeeze()`: with a batch of 1 the result is a scalar, not `(1,)`. **Fixed** in the Hamiltonian port: `local_energy` returns exactly `(B,)` and accepts `(B,)`, `(B, 1)` or a scalar from `potential_energy`; any other shape raises. | latent shape bug |
| 6 | `ansatz/compose.py:44,46` | Envelope/Jastrow outputs are `.reshape(log_abs.shape)`: any output with the right number of elements is accepted silently. | latent shape bug |
| 7 | `ansatz/compose.py:54`, `vmc/setup.py:36` | Periodicity is guessed from slot and type (`isinstance(transform, PeriodicBoundary)`), so a periodic envelope triggers a false warning (filtered in quasiperiodic-bosons). **Fixed** by declared periods: `LogWavefunction(box=L)` accepts any L-periodic term and rejects the rest when it is built. | design |
| 8 | `physics/hamiltonian/kinetic.py:49` | The analytic-derivative path finds the model through `model_apply.__self__` and calls methods by name string. | design (Linen) |
| 9 | folx on splines | `floor` and `rem` are not in folx's registry: folx falls back to a full Hessian for `PeriodicSplineOneBody`/`BSplineJastrow`. | performance |
| 10 | `physics/hamiltonian/*` | Hamiltonians are `flax.struct` dataclasses: part of the migration surface. | migration |
| 11 | `quasiperiodic-bosons/investigations/common.py::Fixed` | Users freeze components by turning arrays into tuples, because `model_apply` is a static (hashed) jit argument. | design |
| 12 | `projects/hard-rods/src/hard_rods/qmc.py::HardRodTrapHamiltonian` | `k * (N - k) * (y[..., 1:] - y[..., :-1])` broadcasts `(N-1,)` against `(B, N-1)`: the project cannot run under `raise`. Fixed only in the harness copy; the project is untouched. | user code |
| 13 | `tests/test_folx_kinetic.py:140` | The test's own analytic model broadcast implicitly. **Fixed**. | test bug |
| 14 | `core/serialization.py:24`, `vmc/run_io.py:96` | Checkpoint file names disagree. `load_checkpoint` defaults to `vmc_last_state.msgpack`, which nothing writes. `load_run(path, model)` reads `checkpoint.msgpack`, written only with `save_checkpoints=True`; after a default run (only `final_state.msgpack` exists) it **silently returns freshly initialised parameters** (verified). Strict xfails in `tests/api/test_checkpoints.py`. To be solved by the new checkpoint format of the migration. **Fixed** in the new checkpoint format: one set of names (`CHECKPOINT`, `FINAL`, `NAN`), `load_run` reads `final_state.npz` and raises if absent. | bug |
| 15 | `sampling/kernel.py:134`, `sampling/sampler.py:58` | The PBC wrap `x - L floor(x/L)` returns exactly `L` in float32 for `x = -tiny` (seen in a real run). Harmless for a periodic ψ; a histogram over `[0, L)` drops the sample. The same formula is duplicated in two files. **Won't fix** (2026-12-18): `np.histogram` closes its last bin, so the usual analysis is unaffected. | edge case |
| 16 | `callbacks/builtin.py:36` | `RunOutputCallback` docstring promises `best_<label>_<rank>.msgpack`; it writes only `final_state.msgpack`. | stale doc |
| 17 | `physics/hamiltonian/laplacian.py:63` | `central_difference` with `h = 1e-4` in float32: rounding error ~ ε/h² ~ 10. Measured on the HO model: max error of E_loc = 101 for |E_loc| ~ 1.6. Usable only in float64. **Won't fix** (2026-12-18): never used in production; candidate for removal in the 0.1 API cleanup. Its implicit `(B, dof) + (dof,)` broadcast is **fixed** (bit-identical). | numerics |
| 18 | initialisation | The same `rng_seed` draws different initial parameters on CPU and on GPU (last-bit differences in the random transforms), so a seed alone does not reproduce a run across devices. `golden_trace` now stores its initial parameters. | reproducibility |
| 19 | `vmc/setup.py:230`, `vmc/state.py` | A checkpoint holds step, params and optimiser state only. On resume the walkers restart from `init_positions`, the RNG key restarts from `rng_seed` (so the random stream of the start of the run is replayed) and the adapted step size is lost. Resume also happens silently whenever `checkpoint_path/checkpoints/checkpoint.msgpack` exists. | design |

| 20 | `ansatz/jastrow.py:57` (`OrderedLinear1DJastrow`), `ansatz/analytic.py:31` (`CalogeroSutherlandAnalyticModel`) | Implicit `(N, N)` against `(B, N, N)` broadcasts, not reached by any test before. **Fixed in the Equinox versions** (explicit batch axes, bit-identical). | rule violation |
| 23 | `core/component.py` (`param`) | Scalar parameters from a Python float (`GaussianEnvelope(alpha=0.1)`) were weakly typed; optax returns them strong, so the jit signature changed after the first step and the training step compiled 3 times instead of once. Caught by `tests/api/test_no_retrace.py`. **Fixed**: `param()` stores strongly typed arrays; `tests/core/test_component.py::test_params_are_never_weakly_typed`. | performance |
| 22 | `physics/hamiltonian/kinetic.py:22` | Imported `qvarnet.ansatz.output`: a physics -> ansatz layer violation and an import cycle that only worked because `qvarnet/__init__` imported `ansatz` first. `scripts/check_layers.py` reported it, but its last line ("Layer order ...") is printed on success and failure alike. **Fixed**: `output.py` moved to `core/`. | structure |
| 21 | `ansatz/envelopes.py` | The Linen envelopes have a field named `init` that shadows `Module.init`: `GaussianEnvelope().init(key, x)` raises "float is not callable". Works only inside a parent module. Gone in the Equinox version (`alpha`). | Linen trap |

## Migration log

| Step | State |
|---|---|
| `core/component.py`: `Component`, `param`/`const`/`static`, `freeze`, `partition` | done, `tests/core` |
| `core/named.py`: pytree <-> `{dotted.name: array}`, refuses missing/extra/reshaped names | done, `tests/core` |
| Leaf components (envelopes, LogJastrow, OrderedLinear1DJastrow, BSplineJastrow, Calogero exact state) | done in `ansatz/_eqx/`; bit-identical to Linen in float32 and float64 (value, d/dx, parameter gradient, closed-form derivatives), `tests/migration` |
| Networks: Dense, MLP, DeepSet, FermionicMLP, LogAnalyticWavefunction | done in `ansatz/_eqx/`; bit-identical (`tests/migration/test_networks.py`). Built with `in_size` and `key`; the size comes from the boundary (`feature_dim`, `per_particle_dim`) — decided 2026-12-18 |
| Unused anywhere (projects, tests): HalfSpinNonInteractingFermion and FermionicMLP2ferms (both return ψ, not log ψ), the three LogExponentialMLP* models, SubtractCM, AppendPairwiseDiffs, BoundaryModel. MessagePassingGNN: only `hard-rods/scripts/gnn_poc.py` | **dropped from 0.1** (decided 2026-12-18); still in git history before this commit |
| LogWavefunction as a composition: terms, maps, `Pipe` (nestable), declared `period`, `box=L` check | done in `ansatz/_eqx/compose.py` (decided 2026-12-18). All 6 regression cases rebuilt from Equinox pieces (`tests/regression/cases_eqx.py`) pass the Linen goldens through the current engine via `EqxApply`. log ψ, ∇ₓ, E_loc (every Laplacian), O, energy gradients: bit-identical. SR / minSR / imaginary time: 1e-14 to 2e-9 relative, inside tolerance. Likely cause (not verified): parameters are flattened in a different order (Linen sorts slot names, Equinox follows the term order), so the S matrix is permuted and the solve rounds differently |
| Hamiltonians: `flax.struct` -> `eqx.Module`; `local_energy(model, x, key=None)` | done. The engine wraps its `(params, apply)` with `as_model` (`ansatz/_eqx/bridge.py`) until the driver takes Equinox models; the `__self__` introspection now lives only in `LinenModel`, removed with Linen. Regression: Linen path bit-identical (318/318), Equinox path unchanged; slow suite passes |
| Driver takes Equinox models (`ansatz/functional.py`: model -> `(params, apply)`) | done; the golden training traces (40 epochs, warm-up, sampling, Adam) are **bit-identical** with the same ansatz built from Equinox components (`tests/training/test_golden_trace.py`, framework=eqx) |
| `VMCState` without Flax (`eqx.Module`; same update as `TrainState`) | done |
| Checkpoint format `qvarnet-checkpoint-1`: one `.npz`, `step`, `params:<name>`, `opt_state:<name>` | done (`core/serialization.py`). Finding 14 fixed: `load_run` reads `final_state.npz` (always written) and raises if the file is missing. Old `.msgpack` next to a missing `.npz` raises instead of silently starting over. Walkers / RNG key / MCMC step size are still not saved: resume behaviour unchanged (walkers re-initialised and warmed up) |
| `convert_checkpoint(old, new, model, optimizer, slots)` | done (`vmc/convert.py`); tested on a file written by Flax: same log ψ, Adam moments in the right fields. Needs flax only to read the old file |
| Removing Linen | done. `qvarnet.ansatz` holds the Equinox components under their public names; flax is no longer a dependency (extra `convert`, and the test group, for reading pre-0.1 checkpoints). Regression goldens and trace starting parameters re-keyed to Equinox names, **values untouched** (370 + 21 arrays, checked equal): they still hold the numbers recorded with Linen. Traces bit-identical; regression within tolerance as before |
| Tests removed with Linen | `tests/migration/*` (Linen vs Equinox comparisons: their job is done, the goldens keep the guarantee); `test_pbc_consistency.py` (finding 7, resolved by declared periods; both cases are in `test_composition.py`); `test_logwavefunction_default_transform` (a Linen frozen-module bug) |
| `test_minsr_trains_end_to_end` | now `make_ho_model(1, seed=1)`. Checked: from the parameters Linen drew, the current code reaches E = 0.50009; Equinox seeds 1-3 reach 0.5000; seed 0 sticks at E ~ 7.1. Start-point sensitivity of the test, not a regression |
| README, CONTRIBUTING, explainers, examples | on the 0.1 API. Examples run and are checked against exact values (double well against grid diagonalisation: -2.1992 ± 0.0001 vs -2.1992). Code in wavefunctions.md, bsplines.md and migration-0.1.md runs in `tests/api/test_docs_snippets.py` |
| `qv.trainable`, `qv.with_params` | new: model ↔ trained parameters (`result.final_params`), needed by the migration guide |
| driver warning when model and sampler boxes differ | new (periodic-systems.md promised all three ansatz/sampler mismatches were caught) |
| `bench_epoch.py` | on the new API. Linen (bd89bdb) vs Equinox, 7 interleaved runs each: medians 96 vs 101 ms/epoch, run-to-run noise ~20%: no measurable difference. Baseline (44 ms, 2026-09-10) not re-recorded: this machine is loaded |
| Notebooks | all 8 on the 0.1 API and re-executed; energies against exact values in commits 32ee561 and the next. 01 was committed with 20 000 chains (never run: outputs were from 512; the kernel dies, likely host memory for per-chain history) and 05 with N = 500 (outputs from N = 4): both set back to what their outputs showed |
| SR instability (notebook 04 settings: minSR, 256 samples, 1250 params, lr 2e-2, trust 0.1) | blows up on 5/72 seeds with Equinox, 2/72 with Linen from the same inits, 0/72 Linen own inits (Fisher p ≈ 0.04 Equinox vs Linen pooled: weak). Identical inits separate at float32 rounding by epoch 3. Pre-existing; notebook 04 now shows it (seed 0) and runs SR on seed 1 |
| Referee 2 at an eigenstate | open: its yardstick is the error of the mean, → 0 with σ_E, so it cannot pass at an exact eigenstate (notebook 01). Not changed |
| Notebook 06 prints `max |g - exact| = nan` | open, pre-existing |

API changes for users (to go into the 0.1 migration guide):
- Parameters are set where the component is built: `GaussianEnvelope(alpha=0.3)` (was `init=0.3`),
  `LogJastrow(n, lam=0.5)` (was `lambda_init=0.5`; `lambda` is a Python keyword).
- Invalid configurations raise when the component is built, not at its first call (`BSplineJastrow` r_cut/mirror_end).
- Closed-form derivatives read the parameter as an attribute (`self.coeffs`), not through `self.variables`.
- Hamiltonians: delete the `@struct.dataclass` line (subclassing is enough) and write
  `eqx.field(static=True, default=...)` for `struct.field(pytree_node=False, default=...)`. `.replace(...)` still works.
- `ham.local_energy(model, x, key=None)` and `ham.kinetic_local_energy(model, x)` take the model itself
  (was `(params, x, model.apply)`). Any callable `model(x)` works, e.g. `lambda x: f(params, x)`.
- `potential_energy` may return `(B,)`, `(B, 1)` or a scalar; any other shape now raises instead of broadcasting.
- Models: `LogWavefunction((term, term, ...), box=L)` replaces `LogWavefunction(network=, envelope=, jastrow=,
  transform=, n_particles=)`; `Pipe(PeriodicBoundary(L), PerParticle(N), DeepSet(...))` replaces `transform=` and
  the internal reshape. Networks take `in_size` and `key`. A model is called directly: `psi(x)`, no `init`/`apply`.
- `evaluate(model, params, ...)`, `TrainedWavefunction(model, params, ...)`: `params` is the trainable part,
  `qvarnet.ansatz.functional.functional(model)[0]` or `result.final_params`.
- Checkpoints are `.npz` (`checkpoint.npz`, `final_state.npz`, `nan_checkpoint.npz`), readable with `numpy.load`.
  Old runs: `qvarnet.vmc.convert_checkpoint(...)`. `load_run(path, model)` now reads the final state by default and
  raises when the file is missing (it used to return freshly initialised parameters).

## Status (updated after the triage)

- Tests moved to `tests/{physics,optim,statistics,api,training,regression}`; convergence runs are marked `slow`
  (`uv run pytest -m "not slow"` for the dev loop).
- `golden_trace` starts from stored, named initial parameters (`tests/data/golden_<scenario>_params.npz`), recorded
  on CPU; the traces are bit-identical to the original goldens.
- New tests: float64 for every Laplacian method, batch of one, PBC consistency, CUE pair correlation on a ring
  (exact g(r); measured noise 0.007, tolerance 0.02), checkpoint round trip and `load_run`. Known bugs are strict
  xfails with `raises=` pinned, so a fix makes them fail until the marker is removed.

## Status (before the triage)

- `tests/regression`: 6 cases (HO with masses, 2D fermions, hard rods, quasiperiodic with mirror and zero end
  conditions, PBC lattice), 318 quantities. Sensitive to a 1e-9 relative change of the parameters.
- After fixes 2–4 and 13, all 318 quantities are bit-identical to the golden files generated before the fixes, and
  the full suite passes under `raise` (145 tests).

## Test triage (step 4)

145 tests, 4 min 14 s on CPU. About half check against an independent reference (an exact state, an analytic
derivative, two methods that must agree, a symmetry, a synthetic chain with a known answer). None is a pure tautology.
Proposed action per group:

| Group | Files | Reference | Action |
|---|---|---|---|
| Exact maths and physics | `bspline_jastrow` (derivatives vs AD at 1e-12, end constraints), `folx_kinetic` (folx = AD = full Hessian; mass-imbalanced HO E_loc exact), `pbc` (periodicity, permutation invariance, minimum image, Sutherland exact state), `fermions` (antisymmetry), `evaluate` (exact HO), `sr_stack` (centred S = Cov(O) + ε), `tdvp` (zero residual at an eigenstate), `chunking`, `clip_local_energy`, `minsr` (minSR = SR at P > M) | independent | **Keep.** Move to `tests/physics/` and `tests/numerics/`. |
| Statistics with known answers | `diagnostics` (AR(1) τ, R̂), `estimators` (HO density, S(k), OBDM), `proposals` (moments of N(0, 1/2)), `strategies` (Welch) | independent, statistical | **Keep.** Fixed seeds already; check the tolerances one by one (e.g. block error `rel=0.5`). |
| Training converges | `train_smoke_ho` (E → 0.5 ± 0.15), `pbc::free_particle_on_ring`, `minsr::trains_end_to_end` (82 s, a third of the suite), `sr_stack::golden_cs_*` | loose | **Keep, mark `slow`** so the dev loop skips them. `golden_cs_*` are not golden files: rename. |
| Bit-identical traces | `golden_trace` | itself | **Rewrite** before the migration: initial parameters come from the seed through Linen's `init`, so the traces cannot survive Equinox. Store the initial parameters by name, as in `tests/regression`. |
| API and bookkeeping | `metrics_history`, `param_retrieval`, `qgt_step`, `opt_diagnostics`, `dashboard`, config-default checks in several files | API | **Keep until the API changes, then rewrite with it.** Names like "Step 7" and "Part C" refer to an old refactor plan: rename to what they check. |
| Performance guard | `no_retrace` (update compiles once) | — | **Keep.** It matters more after the migration, where the static/dynamic split changes. |

Missing tests (more important than the pruning):
- Checkpoint round trip (`core/serialization.load_checkpoint`, `vmc/run_io.load_run`): no test. Needed before writing
  the converter.
- float64 path of every Laplacian method (finding 1 was not caught).
- Batch of one through `local_energy` (finding 5).
- The PBC consistency check, once it raises (finding 7): a periodic envelope must pass, a Gaussian on a ring must fail.
- Sampling a multi-particle, periodic |ψ|² (proposals are only checked on a 1D Gaussian).
