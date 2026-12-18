"""Convert a pre-0.1 checkpoint (Flax msgpack of a Linen TrainState) to the 0.1 format.

    convert_checkpoint("old/checkpoints/final_state.msgpack", "new/checkpoints/final_state.npz",
                       model, optimizer, slots={"network": "terms[0]", "envelope": "terms[1]"})

``slots`` says where each Linen slot of the old ``LogWavefunction(network=, envelope=, jastrow=)`` went in the new
model (the path of that term, see ``to_named(model)``); layer names are renamed by ``core/linen_names.py``
(``CustomDense_0`` -> ``layers[0]``, ``lambda`` -> ``lam``, ...). The optimizer state is converted too: its moment
trees mirror the parameters. Every array must find its place, or nothing is written.

Needs ``flax`` to read the old file (``pip install flax``); nothing else in qvarnet does.
"""

import re

from qvarnet.ansatz.functional import functional
from qvarnet.core.linen_names import linen_to_eqx_name
from qvarnet.core.named import from_named
from qvarnet.core.serialization import save_checkpoint
from qvarnet.vmc.state import VMCState

__all__ = ["convert_checkpoint", "read_old_checkpoint"]


def read_old_checkpoint(path):
    """The raw nested dict of a pre-0.1 msgpack checkpoint: ``{"step", "params", "opt_state"}``."""
    try:
        from flax.serialization import msgpack_restore
    except ImportError as exc:  # pragma: no cover
        raise ImportError("reading a pre-0.1 checkpoint needs flax: pip install flax") from exc
    with open(path, "rb") as f:
        return msgpack_restore(f.read())


def _flat(tree, prefix=()):
    if isinstance(tree, dict):
        for k, v in tree.items():
            yield from _flat(v, (*prefix, str(k)))
    else:
        yield prefix, tree


def _param_name(segments, slots):
    """('network', 'CustomDense_0', 'kernel') -> 'terms[0].layers[0].kernel'."""
    slot, rest = segments[0], segments[1:]
    if slot not in slots:
        raise KeyError(f"Linen slot {slot!r} has no entry in slots={slots}")
    return slots[slot] + "." + linen_to_eqx_name("params." + ".".join(rest))


def _state_prefix(segments):
    """('0', 'mu') -> '[0].mu' (a tuple index becomes [i], a field .name)."""
    out = ""
    for s in segments:
        out += f"[{s}]" if re.fullmatch(r"\d+", s) else f".{s}"
    return out.lstrip(".")


def convert_old(raw, slots):
    """``(step, {params name: array}, {opt_state name: array})`` from a raw pre-0.1 checkpoint."""
    params = {}
    for path, v in _flat(raw["params"]):
        assert path[0] == "params", path  # Linen variables: {"params": {...}}
        params[_param_name(path[1:], slots)] = v
    opt = {}
    for path, v in _flat(raw.get("opt_state", {})):
        if "params" in path:  # a moment tree mirroring the variables: prefix / params / slot / ...
            i = path.index("params")
            name = _param_name(path[i + 1 :], slots)
            prefix = _state_prefix(path[:i])
            opt[f"{prefix}.{name}" if prefix else name] = v
        else:
            opt[_state_prefix(path)] = v
    return int(raw["step"]), params, opt


def convert_checkpoint(old_path, new_path, model, optimizer, slots):
    """Read ``old_path`` (pre-0.1 msgpack), write ``new_path`` (0.1 ``.npz``) for ``model`` trained with
    ``optimizer`` (the same transformation as the old run, e.g. ``optax.chain(clip, adam)`` under SR).
    Dtypes must match (build the model in the precision the old run used). Returns the converted ``VMCState``."""
    import os

    step, params, opt = convert_old(read_old_checkpoint(old_path), slots)
    like_params, apply = functional(model, None, None)
    state = VMCState.create(apply_fn=apply, params=like_params, tx=optimizer)
    state = state.replace(
        step=step,
        params=from_named(state.params, params),
        opt_state=from_named(state.opt_state, opt),
    )
    new_dir, filename = os.path.split(os.path.abspath(new_path))
    if os.path.basename(new_dir) != "checkpoints":
        raise ValueError(
            f"{new_path}: write into a run's checkpoints/ folder (…/checkpoints/<name>.npz)"
        )
    save_checkpoint(state, os.path.dirname(new_dir), filename=filename)
    return state
