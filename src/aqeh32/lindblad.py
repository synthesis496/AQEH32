from __future__ import annotations

from collections.abc import Iterable

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.linalg import expm

from .config import AQEHConfig
from .validate import validate_density_matrix

ComplexMatrix = NDArray[np.complex128]


def _validate_operator(
    operator: ArrayLike,
    dimension: int,
    name: str,
    *,
    hermitian: bool = False,
    atol: float,
) -> ComplexMatrix:
    """Return a finite square operator with the requested shape."""
    matrix = np.asarray(operator, dtype=np.complex128)
    if matrix.shape != (dimension, dimension):
        raise ValueError(f"{name} must have shape {(dimension, dimension)}")
    if not np.all(np.isfinite(matrix)):
        raise ValueError(f"{name} must contain only finite values")
    if hermitian and not np.allclose(matrix, matrix.conj().T, atol=atol, rtol=0.0):
        raise ValueError(f"{name} must be Hermitian")
    return matrix


def _validate_dynamics(
    rho: ArrayLike,
    hamiltonian: ArrayLike,
    jump_ops: Iterable[ArrayLike],
    config: AQEHConfig,
) -> tuple[ComplexMatrix, ComplexMatrix, tuple[ComplexMatrix, ...]]:
    state = validate_density_matrix(rho, config)
    dimension = state.shape[0]
    hamiltonian_matrix = _validate_operator(
        hamiltonian,
        dimension,
        "hamiltonian",
        hermitian=True,
        atol=config.atol,
    )
    try:
        jumps = tuple(
            _validate_operator(
                jump,
                dimension,
                f"jump_ops[{index}]",
                atol=config.atol,
            )
            for index, jump in enumerate(jump_ops)
        )
    except TypeError as error:
        raise ValueError("jump_ops must be an iterable of operators") from error
    return state, hamiltonian_matrix, jumps


def _liouvillian(
    hamiltonian: ComplexMatrix,
    jump_ops: tuple[ComplexMatrix, ...],
) -> ComplexMatrix:
    """Build the Lindblad generator for C-order matrix vectorization."""
    dimension = hamiltonian.shape[0]
    identity = np.eye(dimension, dtype=np.complex128)
    generator = -1j * (
        np.kron(hamiltonian, identity) - np.kron(identity, hamiltonian.T)
    )
    for jump in jump_ops:
        jump_dagger = jump.conj().T
        rate_operator = jump_dagger @ jump
        generator += np.kron(jump, jump.conj())
        generator -= 0.5 * np.kron(rate_operator, identity)
        generator -= 0.5 * np.kron(identity, rate_operator.T)
    return generator


def _lindblad_rhs(
    rho: ComplexMatrix,
    hamiltonian: ComplexMatrix,
    jump_ops: tuple[ComplexMatrix, ...],
) -> ComplexMatrix:
    """Evaluate the Lindblad master-equation right-hand side."""
    derivative = -1j * (hamiltonian @ rho - rho @ hamiltonian)
    for jump in jump_ops:
        rate_operator = jump.conj().T @ jump
        derivative += jump @ rho @ jump.conj().T
        derivative -= 0.5 * (rate_operator @ rho + rho @ rate_operator)
    return derivative


def _project_density_matrix(rho: ComplexMatrix, config: AQEHConfig) -> ComplexMatrix:
    """Symmetrize, clip negative eigenvalues, and renormalize a state."""
    hermitian = (rho + rho.conj().T) / 2.0
    eigenvalues, eigenvectors = np.linalg.eigh(hermitian)
    clipped = np.clip(eigenvalues, 0.0, None)
    projected = (eigenvectors * clipped) @ eigenvectors.conj().T
    projected = (projected + projected.conj().T) / 2.0
    trace = np.trace(projected).real
    if not np.isfinite(trace) or trace <= config.atol:
        raise ValueError("evolution produced a state with non-positive trace")
    projected /= trace
    return validate_density_matrix(projected, config)


def lindblad_step(
    rho: ArrayLike,
    hamiltonian: ArrayLike,
    jump_ops: Iterable[ArrayLike],
    dt: float,
    config: AQEHConfig = AQEHConfig(),
) -> ComplexMatrix:
    """Advance a density matrix by one Lindblad time step.

    The configured ``expm`` integrator exponentiates the Liouvillian exactly
    for a constant generator over the step. ``rk4`` selects classical
    fourth-order Runge--Kutta. Both methods project the result onto normalized
    positive-semidefinite density matrices after each step.
    """
    if not np.isfinite(dt) or dt <= 0.0:
        raise ValueError("dt must be finite and positive")
    state, hamiltonian_matrix, jumps = _validate_dynamics(
        rho, hamiltonian, jump_ops, config
    )

    if config.integrator == "expm":
        generator = _liouvillian(hamiltonian_matrix, jumps)
        evolved = expm(dt * generator) @ state.reshape(-1)
        next_state = evolved.reshape(state.shape)
    elif config.integrator == "rk4":
        k1 = _lindblad_rhs(state, hamiltonian_matrix, jumps)
        k2 = _lindblad_rhs(
            state + (dt / 2.0) * k1, hamiltonian_matrix, jumps
        )
        k3 = _lindblad_rhs(
            state + (dt / 2.0) * k2, hamiltonian_matrix, jumps
        )
        k4 = _lindblad_rhs(state + dt * k3, hamiltonian_matrix, jumps)
        next_state = state + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
    else:  # Guard against invalid config-like objects or future extensions.
        raise ValueError(f"unsupported integrator: {config.integrator}")

    # Normalization is performed explicitly before PSD projection as required;
    # the projection then clips any negative numerical eigenvalues and normalizes
    # once more to account for the trace change caused by clipping.
    trace = np.trace(next_state)
    if not np.isfinite(trace) or abs(trace) <= config.atol:
        raise ValueError("evolution produced a state with non-positive trace")
    next_state = next_state / trace
    return _project_density_matrix(next_state, config)


def evolve(
    rho: ArrayLike,
    hamiltonian: ArrayLike,
    jump_ops: Iterable[ArrayLike],
    dt: float,
    n_steps: int,
    config: AQEHConfig = AQEHConfig(),
) -> list[ComplexMatrix]:
    """Return the initial state and its states after ``n_steps`` steps.

    Validates all inputs before beginning and validates every returned state.
    """
    if not isinstance(n_steps, (int, np.integer)) or isinstance(n_steps, bool):
        raise ValueError("n_steps must be a positive integer")
    if n_steps <= 0:
        raise ValueError("n_steps must be a positive integer")
    if not np.isfinite(dt) or dt <= 0.0:
        raise ValueError("dt must be finite and positive")

    state, hamiltonian_matrix, jumps = _validate_dynamics(
        rho, hamiltonian, jump_ops, config
    )
    trajectory = [state.copy()]
    for _ in range(int(n_steps)):
        state = lindblad_step(state, hamiltonian_matrix, jumps, dt, config)
        trajectory.append(state)
    return trajectory
