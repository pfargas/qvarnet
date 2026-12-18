# Periodic systems

A periodic run has three parts that must agree on the box L. One is checked when the model is
built; the driver warns about the others.

| part | what it does | set by | checked |
|---|---|---|---|
| **ansatz** | log\|ψ\| is L-periodic | `LogWavefunction(terms, box=L)` | when built: every term must have period L/k, or it raises |
| **sampler** | proposals folded into [0, L) | `SamplingConfig(box_L=L)` | the driver warns if it disagrees with the ansatz |
| **potential** | pair distances use the minimum image | `BoundaryHamiltonian` with `boundary=PeriodicBoundary(L)` | not checked: your Hamiltonian's business |

## The ansatz: declared, not guessed

Every piece of an ansatz declares its period (`None` or L, see
[wavefunctions.md](wavefunctions.md)). With `box=L`, `LogWavefunction` refuses any term that is not
L-periodic:

- a confining envelope (`GaussianEnvelope`, `PolynomialEnvelope`): there is no trap on a ring;
- a network on raw coordinates: put `PeriodicBoundary(L)` in front of it with `Pipe`;
- an open-boundary Jastrow (`LogJastrow(n)` without `L`);
- a component of yours that declares no period.

A term that *is* periodic is accepted whatever it is, e.g. a one-body spline or cosine on the lattice
period. The check covers what the code can know: a component that declares `period = L` but is not
periodic is not caught.

## The sampler: `box_L`

`VMC` warns on the three ways ansatz and sampler can disagree, rather than forbidding them:

- **Periodic ansatz, unwrapped sampler.** The energy is still unbiased (|ψ|² is periodic, so the
  estimator is fine), but walkers diffuse on the covering space and sampled positions come out
  unwrapped. Fold them before computing any position-binned observable, or set `box_L`.
- **Wrapped sampler, non-periodic ansatz.** log\|ψ\| is discontinuous across the box face, so the
  energy is *biased* there. This one is a real error.
- **Both periodic, different L.** Never what you meant.

The box is [0, L): a walker at exactly L is the same point as one at 0.

## The periodic Jastrow

On a ring the open-boundary form λ·Σ log\|xᵢ−xⱼ\| is not periodic. The Sutherland form

    log J = lambda * sum_{i<j} log |sin(pi (x_i - x_j) / L)|

is the exactly L-periodic analogue (`LogJastrow(n, lam=..., L=L)`): invariant under
xₖ → xₖ + L and smooth everywhere except the physical coincidence cusp. A minimum-image
`log|xᵢ−xⱼ|` would instead acquire a spurious derivative kink at L/2. `BSplineJastrow(..., L=L)`
uses minimum-image distances with `r_cut ≤ L/2`, so it is periodic too; see [bsplines.md](bsplines.md).
