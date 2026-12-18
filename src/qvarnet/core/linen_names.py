"""Parameter names of the Linen versions of qvarnet (<= the pre-0.1 API) -> names of the Equinox versions.

Used to convert old checkpoints and, in tests/migration, to feed the same parameters to both versions of a model.
Names on both sides are the dotted paths of core/named.py (``"params.network.CustomDense_0.kernel"`` ->
``"network.layers[0].kernel"``).
"""

import re

__all__ = ["linen_to_eqx_name", "linen_to_eqx"]

_RULES = [
    (re.compile(r"^params\."), ""),  # Linen's top-level collection
    (re.compile(r"CustomDense_(\d+)"), r"layers[\1]"),  # MLP layers
    (re.compile(r"(^|\.)lambda$"), r"\1lam"),  # LogJastrow exponent: `lambda` is a keyword
    (re.compile(r"(^|\.)hidden_(\d+)(?=\.)"), r"\1hidden[\2]"),  # FermionicMLP hidden layers
]


def linen_to_eqx_name(name: str) -> str:
    for pattern, repl in _RULES:
        name = pattern.sub(repl, name)
    return name


def linen_to_eqx(named: dict) -> dict:
    """Rename every key of a ``{linen.name: array}`` dict; raises if two names collide."""
    out = {}
    for k, v in named.items():
        new = linen_to_eqx_name(k)
        if new in out:
            raise KeyError(f"two Linen names map to {new!r}")
        out[new] = v
    return out
