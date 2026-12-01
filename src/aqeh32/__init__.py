"""AQEH32: hybrid analog--digital QEC primitives for qudit systems."""

from .config import AQEHConfig
from .decoder import Decoder, apply_correction
from .lindblad import evolve, lindblad_step
from .pauli import generalized_pauli, generalized_pauli_x, generalized_pauli_z
from .syndrome import (
    measure_syndrome,
    projectors_are_complete,
    syndrome_projectors,
)
from .validate import validate_density_matrix

__all__ = [
    "AQEHConfig",
    "Decoder",
    "apply_correction",
    "evolve",
    "generalized_pauli",
    "generalized_pauli_x",
    "generalized_pauli_z",
    "lindblad_step",
    "measure_syndrome",
    "projectors_are_complete",
    "syndrome_projectors",
    "validate_density_matrix",
]
