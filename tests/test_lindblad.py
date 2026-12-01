from __future__ import annotations

import numpy as np
import pytest
from scipy.linalg import expm

from src.aqeh32.config import AQEHConfig
from src.aqeh32.lindblad import evolve, lindblad_step


def _initial_state() -> np.ndarray:
    vector = np.array([1.0, 1.0j], dtype=np.complex128) / np.sqrt(2.0)
    return np.outer(vector, vector.conj())


def test_trace_and_psd_conservation_over_ten_thousand_steps() -> None:
    config = AQEHConfig(dimension=2, n_sites=1, atol=1e-10)
    hamiltonian = np.array([[0.2, 0.1j], [-0.1j, -0.2]], dtype=np.complex128)
    lowering = np.array([[0.0, 1.0], [0.0, 0.0]], dtype=np.complex128)

    trajectory = evolve(
        _initial_state(),
        hamiltonian,
        [0.03**0.5 * lowering],
        dt=0.001,
        n_steps=10_000,
        config=config,
    )

    for rho in trajectory:
        assert np.isclose(np.trace(rho), 1.0, atol=config.atol, rtol=0.0)
        assert np.linalg.eigvalsh(rho)[0] >= -config.atol


def test_unitary_limit_matches_hamiltonian_exponential() -> None:
    config = AQEHConfig(dimension=2, n_sites=1, atol=1e-10)
    hamiltonian = np.array([[0.3, 0.2j], [-0.2j, -0.3]], dtype=np.complex128)
    rho = _initial_state()
    dt = 0.01
    n_steps = 17

    result = evolve(rho, hamiltonian, [np.zeros((2, 2))], dt, n_steps, config)[-1]
    unitary = expm(-1j * hamiltonian * dt * n_steps)
    expected = unitary @ rho @ unitary.conj().T

    assert np.allclose(result, expected, atol=config.atol, rtol=0.0)


def test_rk4_integrator_is_selectable() -> None:
    config = AQEHConfig(dimension=2, n_sites=1, integrator="rk4")
    hamiltonian = np.zeros((2, 2), dtype=np.complex128)
    rho = _initial_state()
    result = lindblad_step(rho, hamiltonian, [], 0.01, config)

    assert np.allclose(result, rho, atol=config.atol)


@pytest.mark.parametrize(
    ("dt", "n_steps"),
    [(0.0, 1), (-0.1, 1), (0.1, 0), (0.1, -1), (0.1, 1.5)],
)
def test_evolve_rejects_invalid_step_parameters(dt: float, n_steps: int) -> None:
    config = AQEHConfig(dimension=2, n_sites=1)
    with pytest.raises(ValueError):
        evolve(_initial_state(), np.zeros((2, 2)), [], dt, n_steps, config)
