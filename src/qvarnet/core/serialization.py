"""Checkpoints: the training state saved by name.

One ``.npz`` file (plain numpy, no pickle) holding

    format              "qvarnet-checkpoint-1"
    step                the epoch counter
    params:<name>       every trainable parameter, by its path in the model ("terms[2].coeffs")
    opt_state:<name>    every optimizer-state array, by its path ("[0].mu.terms[2].coeffs")

Reading puts each array back into the field of the same name and refuses missing names, unexpected names and shape or
dtype changes: a checkpoint never loads silently into the wrong parameter. Inspect one with ``numpy.load(path)``.

Dependency-free on purpose: ``callbacks`` writes checkpoints and must not import ``vmc``.
"""

import os

import numpy as np

from qvarnet.core.named import from_named, to_named

FORMAT = "qvarnet-checkpoint-1"
# rolling, written every ``save_every`` epochs; what a run resumes from
CHECKPOINT = "checkpoint.npz"
FINAL = "final_state.npz"  # written when training ends
NAN = "nan_checkpoint.npz"  # written when the energy becomes NaN


def _prefixed(prefix, tree):
    return {f"{prefix}:{k}": v for k, v in to_named(tree).items()}


def _unprefixed(prefix, arrays):
    n = len(prefix) + 1
    return {k[n:]: arrays[k] for k in arrays if k.startswith(prefix + ":")}


def save_checkpoint(state, path, filename=CHECKPOINT):
    """Write ``state`` (step, params, opt_state) to ``<path>/checkpoints/<filename>``, atomically."""
    arrays = {"format": np.asarray(FORMAT), "step": np.asarray(int(state.step), np.int64)}
    arrays |= _prefixed("params", state.params) | _prefixed("opt_state", state.opt_state)
    checkpoint_dir = os.path.join(path, "checkpoints")
    os.makedirs(checkpoint_dir, exist_ok=True)
    tmp_file = os.path.join(checkpoint_dir, filename + ".tmp")
    with open(tmp_file, "wb") as f:
        np.savez(f, **arrays)
    os.replace(tmp_file, os.path.join(checkpoint_dir, filename))


def read_checkpoint(fpath):
    """``{name: array}`` of a checkpoint file, after checking its format."""
    with np.load(fpath, allow_pickle=False) as f:
        arrays = {k: f[k] for k in f.files}
    fmt = str(arrays.get("format", ""))
    if fmt != FORMAT:
        raise ValueError(f"{fpath}: format {fmt!r}, expected {FORMAT!r}")
    return arrays


def load_checkpoint(state, path, filename=CHECKPOINT):
    """``state`` with step, params and opt_state read from ``<path>/checkpoints/<filename>``; ``state`` unchanged if
    there is no such file. Raises if the file does not match ``state`` (other model, other optimizer)."""
    checkpoint_dir = os.path.join(path, "checkpoints")
    fpath = os.path.join(checkpoint_dir, filename)
    if not os.path.exists(fpath):
        old = os.path.join(checkpoint_dir, os.path.splitext(filename)[0] + ".msgpack")
        if os.path.exists(old):
            raise FileNotFoundError(
                f"{old} is a checkpoint in the pre-0.1 format; convert it first "
                f"(qvarnet.vmc.convert_checkpoint) instead of silently starting from scratch."
            )
        return state
    arrays = read_checkpoint(fpath)
    return state.replace(
        step=int(arrays["step"]),
        params=from_named(state.params, _unprefixed("params", arrays)),
        opt_state=from_named(state.opt_state, _unprefixed("opt_state", arrays)),
    )


def load_params(like, fpath):
    """Only the parameters of a checkpoint file, read into the structure of ``like``."""
    return from_named(like, _unprefixed("params", read_checkpoint(fpath)))
