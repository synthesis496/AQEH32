from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from .config import AQEHConfig

ComplexMatrix = NDArray[np.complex128]


def generalized_pauli_x(config: AQEHConfig = AQEHConfig()) -> ComplexMatrix:
    """Return the qudit shift operator, ``X|j> = |(j + 1) mod d>``."""
    dimension = config.dimension
    operator = np.zeros((dimension, dimension), dtype=np.complex128)
    operator[(np.arange(dimension) + 1) % dimension, np.arange(dimension)] = 1.0
    return operator


def generalized_pauli_z(config: AQEHConfig = AQEHConfig()) -> ComplexMatrix:
    """Return the qudit clock operator, ``Z|j> = exp(2πij/d)|j>``."""
    dimension = config.dimension
    basis_indices = np.arange(dimension)
    phases = np.exp(2j * np.pi * basis_indices / dimension)
    return np.diag(phases).astype(np.complex128)


def generalized_pauli(
    shift_power: int,
    clock_power: int,
    config: AQEHConfig = AQEHConfig(),
) -> ComplexMatrix:
    """Return ``X**shift_power @ Z**clock_power`` for a qudit.

    Powers are reduced modulo the local dimension, so negative and oversized
    integer powers have the expected cyclic interpretation.
    """
    if not isinstance(shift_power, (int, np.integer)):
        raise TypeError("shift_power must be an integer")
    if not isinstance(clock_power, (int, np.integer)):
        raise TypeError("clock_power must be an integer")

    dimension = config.dimension
    shift = generalized_pauli_x(config)
    clock = generalized_pauli_z(config)
    return np.linalg.matrix_power(shift, int(shift_power) % dimension) @ np.linalg.matrix_power(
        clock, int(clock_power) % dimension
    )
