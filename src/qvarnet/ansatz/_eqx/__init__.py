"""Equinox versions of the ansatz components, during the migration from Linen (docs/dev/release-0.1.md).

Each class here has the same maths as its Linen namesake in ``qvarnet.ansatz``, checked bit for bit in
``tests/migration``. When the migration is complete these replace the Linen classes and this package goes away.
"""

from qvarnet.ansatz._eqx.analytic import CalogeroSutherlandAnalyticModel, LogAnalyticWavefunction
from qvarnet.ansatz._eqx.bridge import EqxApply, LinenModel, as_model
from qvarnet.ansatz._eqx.compose import LogWavefunction, PerParticle, Pipe, check_shapes
from qvarnet.ansatz._eqx.envelopes import GaussianEnvelope, PolynomialEnvelope
from qvarnet.ansatz._eqx.fermions import FermionicMLP
from qvarnet.ansatz._eqx.jastrow import BSplineJastrow, LogJastrow, OrderedLinear1DJastrow
from qvarnet.ansatz._eqx.networks import MLP, DeepSet, Dense

__all__ = [
    "BSplineJastrow",
    "DeepSet",
    "Dense",
    "EqxApply",
    "LinenModel",
    "as_model",
    "LogWavefunction",
    "PerParticle",
    "Pipe",
    "check_shapes",
    "FermionicMLP",
    "LogAnalyticWavefunction",
    "MLP",
    "CalogeroSutherlandAnalyticModel",
    "GaussianEnvelope",
    "LogJastrow",
    "OrderedLinear1DJastrow",
    "PolynomialEnvelope",
]
