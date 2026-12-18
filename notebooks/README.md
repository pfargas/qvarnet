# Notebooks

A guided tour of the API, from a first run to writing your own sampler.

All eight are committed **with their outputs**, so you can read them straight through
without running anything — and so a diff shows when a change moves the numbers. All but
the first pin `JAX_PLATFORMS=cpu` in the first cell: they are small, and it keeps them
off your GPU while real runs are going. Delete that line to use the default device. The
first runs 80 000 epochs and asks for the GPU. Each sets
`jax_numpy_rank_promotion="raise"`: no implicit broadcasting.

Re-run them all after a change with:

```bash
uv run jupyter nbconvert --to notebook --execute --inplace notebooks/*.ipynb
```

| notebook | what it covers | runtime (this machine; ≤: measured under load) |
|---|---|---|
| `01-quickstart.ipynb` | one full run: ansatz → `VMC` → `summary()` / `diagnose()` → the trace and what to read in it | ~3 min (GPU) |
| `02-custom-sampler.ipynb` | writing your own sampler. The 1-D hard-rod ordered sector in one method, plus a reflecting-wall variant | ~10 s |
| `03-estimators.ipynb` | `TrainedWavefunction`: density against the analytic HO, pair correlation, S(k), and blocking error bars | ~40 s |
| `04-diagnostics-and-sr.ipynb` | the three convergence referees, SR vs Adam, an SR run that blows up and why, the SR guard diagnostics, and early stopping | ~25 s |
| `05-calogero-sutherland.ipynb` | VMC on the Calogero–Sutherland model (N=4, λ=2) against the exact energy | ~25 s |
| `06-moshinsky.ipynb` | Interacting trapped bosons (Moshinsky, N=3): trained MLP vs analytic g(x,x′) and S(k,k′) | ~70 s |
| `07-sutherland-ring.ipynb` | Interacting ring (Sutherland, λ=2, any N via exact CβE sampling): trained periodic MLP vs exact g(x,x′) and diagonal S(k,k′) | ≤ 8 min |
| `08-trapped-fermions.ipynb` | Non-interacting spin-polarised fermions in a 1D trap (N=3): `(log_abs, phase)` convention, exact Hermite Slater (zero-variance check), trained `FermionicMLP` vs exact E₀ = N²/2 and density | ≤ 3 min |

## Two things they show that are worth knowing

**Referee 2 cannot pass at an eigenstate.** In notebook 1 the run sits on the exact
energy with σ_E ≈ 0, referees 1 and 3 pass, and referee 2 fails: its yardstick is the
error of the mean, which goes to zero with σ_E.

**Referee 2 is conservative.** In notebook 4, SR reaches the exact energy to four
decimals with referees 1 and 3 passing, and referee 2 still objects — because it
measures the tail against the *best single epoch*, which is the minimum over hundreds of
noisy draws and sits ~3 error bars low as a pure order statistic. The notebook computes
that gap rather than asserting it.

## If something looks wrong

These are executed end to end in CI-like conditions, so a failure here is more likely a
real regression than a stale notebook. The library's own guards are:

```bash
uv run pytest -q
uv run pytest tests/training/test_golden_trace.py    # bit-identical numerics
```
