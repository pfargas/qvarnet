"""Compute every regression quantity of a case, and read/write golden files.

Quantities (float64, fixed parameters and samples):
    log_abs, phase                 model output, (B,)
    grad_x                         d log|psi| / dx, (B, dof)
    eloc/<method>                  local energy with each Laplacian method of the case, (B,)
    O/<param>                      per-sample d log|psi| / d theta, (B, *param.shape)
    energy_grad/<param>            VMC energy gradient (training_step.energy_and_grads)
    energy_grad_clip/<param>       same, with local-energy clipping (clip_scale = 5)
    sr/<param>                     natural gradient, Cholesky solve (optim.qgt.compute_natural_gradient)
    minsr/<param>                  natural gradient, minSR (optim.qgt.compute_natural_gradient_minsr)
    itime/<param>                  parameters after one imaginary-time TDVP step (optim.tdvp)

Everything is keyed by parameter *name*, never by position in a flattened vector, so a change of framework that
reorders parameters does not break the comparison.

    uv run python -m tests.regression.golden --update   # (re)write the golden files: only for a deliberate change
"""

import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from qvarnet.ansatz.functional import Functional, as_model
from qvarnet.core.output import split_log_psi  # noqa: E402
from qvarnet.optim.qgt import (  # noqa: E402
    QGTConfig,
    compute_natural_gradient,
    compute_natural_gradient_minsr,
)
from qvarnet.optim.tdvp import imaginary_time_step  # noqa: E402
from qvarnet.vmc.training_step import energy_and_grads  # noqa: E402

try:
    from . import cases as C
except ImportError:  # run as a script
    import cases as C

GOLDEN_DIR = Path(__file__).resolve().parents[1] / "data" / "regression"
KEY = jax.random.PRNGKey(7)  # Hutchinson probes


def compute(case, named_params):
    """float64 inside a local context: never flip the global x64 flag (it leaks into every later test)."""
    with jax.enable_x64(True):
        return _compute(case, named_params)


def _compute(case, named_params):
    params = C.params_from_named(case, named_params)
    return quantities(case, Functional(case.model).apply, params, C.named_from_params)


def quantities(case, apply, params, names_of):
    """Every regression quantity of ``case`` for the model ``apply(params, x)``.

    ``names_of(tree)`` turns a tree with the structure of ``params`` into ``{golden name: array}``; it is what lets
    a model in another framework (other parameter names) be compared with the same golden file.
    """
    assert case.samples.dtype == np.float64, case.samples.dtype
    xs = jnp.asarray(case.samples)
    B, dof = xs.shape
    out = {}

    log_abs, phase = split_log_psi(apply(params, xs))
    out["log_abs"], out["phase"] = log_abs, phase
    single = lambda p, x: split_log_psi(apply(p, x[None]))[0][0]  # noqa: E731
    out["grad_x"] = jax.vmap(jax.grad(single, argnums=1), (None, 0))(params, xs)

    for m in case.laplacians:
        e = case.hamiltonian.replace(laplacian_method=m).local_energy(
            as_model(params, apply), xs, key=KEY
        )
        out[f"eloc/{m}"] = e

    def put(prefix, tree):
        for name, v in names_of(tree).items():
            out[f"{prefix}/{name}"] = v

    put("O", jax.vmap(jax.grad(single), (None, 0))(params, xs))

    ham = case.hamiltonian  # default Laplacian (forward_ad) for everything downstream
    E, sigma, e_loc, grads = energy_and_grads(ham, params, xs, apply)
    out["E"], out["sigma_E"] = E, sigma
    put("energy_grad", grads)
    put("energy_grad_clip", energy_and_grads(ham, params, xs, apply, clip_scale=5.0)[3])

    ng, unravel, _ = compute_natural_gradient(
        params, xs, apply, grads, QGTConfig(solver="cholesky")
    )
    put("sr", unravel(ng))
    ng, unravel, _ = compute_natural_gradient_minsr(
        params, xs, e_loc, apply, QGTConfig(solver="minsr")
    )
    put("minsr", unravel(ng))
    put("itime", imaginary_time_step(params, xs, e_loc, apply, dt=0.01))

    out = {k: np.asarray(v) for k, v in out.items()}
    for k in ("log_abs", "phase", "E_check"):
        if k in out:
            assert out[k].shape == (B,), (k, out[k].shape)
    assert out["grad_x"].shape == (B, dof)
    return out


def path(case):
    return GOLDEN_DIR / f"{case.name}.npz"


def write(case):
    with jax.enable_x64(True):
        named = C.init_named(case)
    q = compute(case, named)
    GOLDEN_DIR.mkdir(parents=True, exist_ok=True)
    np.savez(
        path(case),
        samples=case.samples,
        **{f"param:{k}": v for k, v in named.items()},
        **{f"q:{k}": v for k, v in q.items()},
    )
    return q


def read(case):
    z = np.load(path(case))
    named = {k[6:]: z[k] for k in z.files if k.startswith("param:")}
    q = {k[2:]: z[k] for k in z.files if k.startswith("q:")}
    return z["samples"], named, q


def tolerance(quantity):
    """Relative to max(1, max|reference|). SR-type solves amplify rounding by the condition number of S."""
    return 1e-8 if quantity.split("/")[0] in ("sr", "minsr", "itime") else 1e-10


if __name__ == "__main__":
    if "--update" not in sys.argv:
        sys.exit("refusing to overwrite golden files without --update")
    for case in C.all_cases():
        q = write(case)
        print(
            f"{case.name:28s} {len(q):3d} quantities  E = {float(q['E']):+.6f} ± {float(q['sigma_E']):.3f}"
        )
