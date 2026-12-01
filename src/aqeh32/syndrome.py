from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from numpy.typing import ArrayLike, NDArray

from .config import AQEHConfig
from .validate import validate_density_matrix

ComplexMatrix = NDArray[np.complex128]


def syndrome_projectors(
    config: AQEHConfig = AQEHConfig(),
) -> tuple[ComplexMatrix, ...]:
    """Return a complete projective measurement in the computational basis.

    The computational-basis projectors form a valid POVM and provide a
    deterministic baseline syndrome measurement until a code-specific syndrome
    observable is supplied by a later framework layer.
    """
    dimension = config.hilbert_dimension
    projectors: list[ComplexMatrix] = []
    for index in range(dimension):
        projector = np.zeros((dimension, dimension), dtype=np.complex128)
        projector[index, index] = 1.0
        projectors.append(projector)
    return tuple(projectors)


def _validate_projectors(
    projectors: Sequence[ArrayLike], dimension: int, atol: float
) -> tuple[ComplexMatrix, ...]:
    if not projectors:
        raise ValueError("at least one syndrome projector is required")
    validated: list[ComplexMatrix] = []
    for index, projector in enumerate(projectors):
        matrix = np.asarray(projector, dtype=np.complex128)
        if matrix.shape != (dimension, dimension):
            raise ValueError(
                f"projectors[{index}] must have shape {(dimension, dimension)}"
            )
        if not np.all(np.isfinite(matrix)):
            raise ValueError(f"projectors[{index}] must contain only finite values")
        if not np.allclose(matrix, matrix.conj().T, atol=atol, rtol=0.0):
            raise ValueError(f"projectors[{index}] must be Hermitian")
        if not np.allclose(matrix @ matrix, matrix, atol=atol, rtol=0.0):
            raise ValueError(f"projectors[{index}] must be idempotent")
        validated.append(matrix)

    completeness = sum(validated, np.zeros((dimension, dimension), dtype=np.complex128))
    if not np.allclose(completeness, np.eye(dimension), atol=atol, rtol=0.0):
        raise ValueError("syndrome projectors must sum to the identity")
    return tuple(validated)


def measure_syndrome(
    rho: ArrayLike,
    projectors: Sequence[ArrayLike] | None = None,
    *,
    seed: int | None = None,
    config: AQEHConfig = AQEHConfig(),
) -> tuple[int, ComplexMatrix]:
    """Sample a projective syndrome measurement and return its collapsed state.

    Probabilities are computed as ``Tr(Π ρ Π)``. A local seeded random
    generator ensures reproducible sampling without mutating global RNG state.
    The selected collapsed state is validated before it is returned.
    """
    state = validate_density_matrix(rho, config)
    measurement_projectors = _validate_projectors(
        syndrome_projectors(config) if projectors is None else projectors,
        state.shape[0],
        config.atol,
    )

    probabilities = np.empty(len(measurement_projectors), dtype=np.float64)
    for index, projector in enumerate(measurement_projectors):
        probability = np.trace(projector @ state @ projector)
        if abs(probability.imag) > config.atol:
            raise ValueError("measurement probability has a non-negligible imaginary part")
        probabilities[index] = probability.real

    if np.any(probabilities < -config.atol):
        raise ValueError("measurement produced a negative probability")
    probabilities = np.clip(probabilities, 0.0, None)
    total_probability = float(probabilities.sum())
    if not np.isfinite(total_probability) or total_probability <= config.atol:
        raise ValueError("measurement probabilities have zero total weight")
    probabilities /= total_probability

    rng = np.random.default_rng(config.seed if seed is None else seed)
    outcome = int(rng.choice(len(measurement_projectors), p=probabilities))
    probability = float(probabilities[outcome])
    if probability <= 0.0:
        # A zero-probability outcome is excluded by sampling. Keep the guard to
        # make the collapse behavior explicit under unusual RNG implementations.
        raise ValueError("sampled a zero-probability syndrome outcome")

    projector = measurement_projectors[outcome]
    collapsed = projector @ state @ projector / probability
    collapsed = (collapsed + collapsed.conj().T) / 2.0
    collapsed = validate_density_matrix(collapsed, config)
    return outcome, collapsed


def projectors_are_complete(
    projectors: Sequence[ArrayLike],
    config: AQEHConfig = AQEHConfig(),
) -> bool:
    """Return whether the supplied projectors resolve the configured identity."""
    matrices = _validate_projectors(projectors, config.hilbert_dimension, config.atol)
    total = sum(matrices, np.zeros_like(matrices[0]))
    return bool(
        np.allclose(
            total,
            np.eye(config.hilbert_dimension),
            atol=config.atol,
            rtol=0.0,
        )
    )
