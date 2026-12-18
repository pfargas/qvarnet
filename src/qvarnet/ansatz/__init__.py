"""Wavefunctions and their pieces, all ``qv.Component`` s (Equinox modules).

log ψ = sum of terms (``LogWavefunction``); maps (``PeriodicBoundary``, ``PerParticle``) transform coordinates in
front of a term through ``Pipe``. See ``compose.py``.
"""

from qvarnet.ansatz.analytic import CalogeroSutherlandAnalyticModel, LogAnalyticWavefunction
from qvarnet.ansatz.compose import LogWavefunction, PerParticle, Pipe, check_shapes
from qvarnet.ansatz.envelopes import GaussianEnvelope, PolynomialEnvelope
from qvarnet.ansatz.fermions import FermionicMLP
from qvarnet.ansatz.jastrow import BSplineJastrow, LogJastrow, OrderedLinear1DJastrow
from qvarnet.ansatz.networks import MLP, DeepSet, Dense

__all__ = [
    "LogWavefunction",
    "Pipe",
    "PerParticle",
    "check_shapes",
    "Dense",
    "MLP",
    "DeepSet",
    "FermionicMLP",
    "GaussianEnvelope",
    "PolynomialEnvelope",
    "LogJastrow",
    "BSplineJastrow",
    "OrderedLinear1DJastrow",
    "LogAnalyticWavefunction",
    "CalogeroSutherlandAnalyticModel",
]
