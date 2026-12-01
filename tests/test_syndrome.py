from __future__ import annotations

import numpy as np

from src.aqeh32.config import AQEHConfig
from src.aqeh32.syndrome import (
    measure_syndrome,
    projectors_are_complete,
    syndrome_projectors,
)
from src.aqeh32.validate import validate_density_matrix


def _mixed_state(config: AQEHConfig) -> np.ndarray:
    weights = np.arange(1, config.hilbert_dimension + 1, dtype=np.float64)
    weights /= weights.sum()
    return np.diag(weights).astype(np.complex128)


def test_syndrome_projectors_form_complete_povm() -> None:
    config = AQEHConfig(dimension=5, n_sites=1, atol=1e-10)
    projectors = syndrome_projectors(config)
    total = sum(projectors, np.zeros_like(projectors[0]))

    assert projectors_are_complete(projectors, config)
    assert np.allclose(total, np.eye(config.hilbert_dimension), atol=config.atol)


def test_measurement_returns_valid_collapsed_density_matrix() -> None:
    config = AQEHConfig(dimension=5, n_sites=1, seed=13)
    outcome, collapsed = measure_syndrome(_mixed_state(config), config=config)

    assert 0 <= outcome < config.hilbert_dimension
    assert np.allclose(validate_density_matrix(collapsed, config), collapsed)


def test_measurement_is_reproducible_with_same_seed() -> None:
    config = AQEHConfig(dimension=5, n_sites=1)
    state = _mixed_state(config)
    first_outcome, first_state = measure_syndrome(state, seed=8675309, config=config)
    second_outcome, second_state = measure_syndrome(state, seed=8675309, config=config)

    assert first_outcome == second_outcome
    assert np.array_equal(first_state, second_state)
