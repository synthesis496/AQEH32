from __future__ import annotations

import numpy as np
import pytest

from src.aqeh32.config import AQEHConfig
from src.aqeh32.pauli import generalized_pauli_x, generalized_pauli_z
from src.aqeh32.validate import validate_density_matrix


def test_qudit_five_pauli_shapes_and_unitarity() -> None:
    config = AQEHConfig()
    shift = generalized_pauli_x(config)
    clock = generalized_pauli_z(config)
    identity = np.eye(config.dimension, dtype=np.complex128)

    assert shift.shape == (5, 5)
    assert clock.shape == (5, 5)
    assert np.allclose(shift.conj().T @ shift, identity, atol=config.atol)
    assert np.allclose(clock.conj().T @ clock, identity, atol=config.atol)


def test_qudit_five_pauli_commutation_relation() -> None:
    config = AQEHConfig()
    shift = generalized_pauli_x(config)
    clock = generalized_pauli_z(config)
    omega = np.exp(2j * np.pi / config.dimension)

    assert np.allclose(shift @ clock, omega * clock @ shift, atol=config.atol)


def test_validate_density_matrix_accepts_pure_state() -> None:
    config = AQEHConfig(n_sites=1)
    state = np.zeros(config.dimension, dtype=np.complex128)
    state[0] = 1.0
    rho = np.outer(state, state.conj())

    validated = validate_density_matrix(rho, config)

    assert np.allclose(validated, rho)


@pytest.mark.parametrize(
    "rho",
    [
        np.array([[0.5, 0.0], [0.0, 0.4]], dtype=np.complex128),
        np.array([[1.0, 1.0], [0.0, 0.0]], dtype=np.complex128),
        np.array([[1.1, 0.0], [0.0, -0.1]], dtype=np.complex128),
    ],
)
def test_validate_density_matrix_rejects_invalid_input(rho: np.ndarray) -> None:
    config = AQEHConfig(dimension=2, n_sites=1)

    with pytest.raises(ValueError):
        validate_density_matrix(rho, config)
