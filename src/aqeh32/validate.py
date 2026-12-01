from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray

from .config import AQEHConfig

ComplexMatrix = NDArray[np.complex128]


def validate_density_matrix(
    rho: ArrayLike,
    config: AQEHConfig = AQEHConfig(),
    *,
    expected_dimension: int | None = None,
) -> ComplexMatrix:
    """Validate and return a complex density matrix.

    The matrix must be finite, square, Hermitian, trace one, and positive
    semidefinite within ``config.atol``. By default, its size must match the
    configured multi-site Hilbert space; ``expected_dimension`` can be used
    when validating a density matrix for a subsystem.

    Raises:
        ValueError: If the input is not a valid density matrix.
    """
    matrix = np.asarray(rho, dtype=np.complex128)
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
        raise ValueError("density matrix must be a square two-dimensional array")
    if not np.all(np.isfinite(matrix)):
        raise ValueError("density matrix must contain only finite values")

    required_dimension = (
        config.hilbert_dimension if expected_dimension is None else expected_dimension
    )
    if required_dimension < 1:
        raise ValueError("expected_dimension must be positive")
    if matrix.shape != (required_dimension, required_dimension):
        raise ValueError(
            f"density matrix must have shape {(required_dimension, required_dimension)}, "
            f"got {matrix.shape}"
        )
    if not np.allclose(matrix, matrix.conj().T, atol=config.atol, rtol=0.0):
        raise ValueError("density matrix must be Hermitian")

    trace = np.trace(matrix)
    if not np.isclose(trace, 1.0, atol=config.atol, rtol=0.0):
        raise ValueError(f"density matrix trace must be one, got {trace}")

    hermitian_matrix = (matrix + matrix.conj().T) / 2.0
    minimum_eigenvalue = float(np.linalg.eigvalsh(hermitian_matrix)[0])
    if minimum_eigenvalue < -config.atol:
        raise ValueError(
            "density matrix must be positive semidefinite within "
            f"atol={config.atol}; minimum eigenvalue is {minimum_eigenvalue}"
        )
    return matrix
