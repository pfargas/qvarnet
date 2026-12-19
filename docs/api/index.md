# API reference

Generated from the docstrings. [`qvarnet`](public.md) is the top-level namespace — what a
typical run imports as `qv.<name>`. Everything else lives in one of the layers below,
and imports only ever point downward (`scripts/check_layers.py` enforces it).

```{toctree}
:maxdepth: 1

public
```

```{eval-rst}
.. autosummary::
   :toctree: generated
   :recursive:

   qvarnet.core
   qvarnet.physics
   qvarnet.ansatz
   qvarnet.sampling
   qvarnet.optim
   qvarnet.analysis
   qvarnet.callbacks
   qvarnet.vmc
   qvarnet.recipes
```
