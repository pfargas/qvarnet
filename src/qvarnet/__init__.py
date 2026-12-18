"""qvarnet -- variational Monte Carlo with neural-network wavefunctions, in JAX.

Optimise a log-amplitude ansatz log|psi_theta(x)| against a Hamiltonian, sampling
|psi|^2 by Metropolis-Hastings::

    from qvarnet import VMC, TrainingConfig, SamplingConfig

    result = VMC(
        shape=(n_chains, n_particles * n_dim),
        model=psi,
        optimizer=optax.adam(1e-3),
        hamiltonian=ham,
        training_config=TrainingConfig(n_epochs=5_000),
        sampler_params=SamplingConfig(step_size=0.5, chain_length=21,
                                      thermalization_steps=20, thinning_factor=1),
    ).run()

Everything pluggable is an object you construct and pass -- the ansatz, the
Hamiltonian, the optimizer, the sampler, the callbacks. To add one, write a class
and pass an instance; there is nothing to register.

The package is layered, and imports only ever point downward::

    core        primitives with no qvarnet dependencies
    physics     Hamiltonians, boundaries, particle species
    ansatz      wavefunctions and their building blocks
    sampling    proposals and samplers
    optim       QGT / stochastic reconfiguration, TDVP, auxiliary losses
    analysis    convergence diagnostics and property estimators
    callbacks   hooks into the training loop
    vmc         the driver

``scripts/check_layers.py`` enforces that.
"""

from qvarnet.ansatz import (
    MLP,
    BSplineJastrow,
    CalogeroSutherlandAnalyticModel,
    DeepSet,
    Dense,
    FermionicMLP,
    GaussianEnvelope,
    LogAnalyticWavefunction,
    LogJastrow,
    LogWavefunction,
    OrderedLinear1DJastrow,
    PerParticle,
    Pipe,
    PolynomialEnvelope,
    check_shapes,
)
from qvarnet.core.component import (
    Component,
    const,
    freeze,
    n_trainable,
    param,
    static,
    trainable,
    with_params,
)
from qvarnet.core.coords import JacobiCoords, LabCoords
from qvarnet.physics.boundaries import (
    BoundaryHamiltonian,
    NoBoundary,
    PeriodicBoundary,
)
from qvarnet.physics.hamiltonian.continuous import (
    CalogeroSutherlandHamiltonian,
    CalogeroSutherlandSinHamiltonian,
    ContinuousHamiltonian,
    HarmonicOscillatorHamiltonian,
)

# After .physics.boundaries: .periodic subclasses BoundaryHamiltonian, and importing
# it earlier would be circular (boundaries imports hamiltonian.continuous).
from qvarnet.physics.hamiltonian.periodic import (
    LatticeBoseHamiltonian,
    PenetrableSphereHamiltonian,
)
from qvarnet.physics.particles import Particles
from qvarnet.recipes import adam_train, sr_train
from qvarnet.sampling import Metropolis, OrderedMetropolis, Sampler
from qvarnet.sampling.config import SamplingConfig
from qvarnet.vmc.config import ChainInitAndWarmupConfig, CuspConfig, TrainingConfig
from qvarnet.vmc.convert import convert_checkpoint
from qvarnet.vmc.driver import VMC, train
from qvarnet.vmc.evaluate import EvalResult, evaluate, evaluate_result
from qvarnet.vmc.result import TrainResult
from qvarnet.vmc.run_io import load_run

__all__ = [
    # driver
    "VMC",
    "train",
    "TrainResult",
    "adam_train",
    "sr_train",
    # configuration
    "TrainingConfig",
    "SamplingConfig",
    "ChainInitAndWarmupConfig",
    "CuspConfig",
    "LabCoords",
    "JacobiCoords",
    # samplers
    "Sampler",
    "Metropolis",
    "OrderedMetropolis",
    # physics
    "ContinuousHamiltonian",
    "HarmonicOscillatorHamiltonian",
    "CalogeroSutherlandHamiltonian",
    "CalogeroSutherlandSinHamiltonian",
    "LatticeBoseHamiltonian",
    "PenetrableSphereHamiltonian",
    "NoBoundary",
    "PeriodicBoundary",
    "BoundaryHamiltonian",
    "Particles",
    # building your own pieces
    "Component",
    "param",
    "const",
    "static",
    "freeze",
    "n_trainable",
    "trainable",
    "with_params",
    # ansatz: composition
    "LogWavefunction",
    "Pipe",
    "PerParticle",
    "check_shapes",
    # ansatz: networks
    "Dense",
    "MLP",
    "DeepSet",
    "FermionicMLP",
    # ansatz: envelopes, Jastrows, exact states
    "GaussianEnvelope",
    "PolynomialEnvelope",
    "LogJastrow",
    "BSplineJastrow",
    "OrderedLinear1DJastrow",
    "LogAnalyticWavefunction",
    "CalogeroSutherlandAnalyticModel",
    # checkpoints
    "load_run",
    "convert_checkpoint",
    # evaluation
    "evaluate",
    "evaluate_result",
    "EvalResult",
]
