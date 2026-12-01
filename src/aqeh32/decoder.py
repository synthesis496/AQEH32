from __future__ import annotations

from collections.abc import Callable, Hashable, Iterable
from itertools import combinations, product

import numpy as np
from numpy.typing import ArrayLike, NDArray

from .config import AQEHConfig
from .pauli import generalized_pauli
from .validate import validate_density_matrix

ComplexMatrix = NDArray[np.complex128]
PauliLabel = tuple[int, int]
PauliError = tuple[PauliLabel, ...]
SyndromeKey = Hashable


class Decoder:
    """Minimum-weight lookup-table decoder for qudit generalized-Pauli errors.

    Errors are represented site by site as ``(shift_power, clock_power)``;
    ``(0, 0)`` denotes identity. A supplied ``syndrome_function`` can map
    these errors to code-specific measured syndrome values. Without one, the
    full Pauli exponent tuple is used as a unique syndrome key, which is useful
    for validating candidate generation and correction independently of a
    particular stabilizer code.

    The repository's current computational-basis measurement is not a
    stabilizer syndrome extractor. A code-specific syndrome function and
    compatible measurement projectors are needed to connect a physical
    stabilizer measurement to this decoder's LUT.
    """

    def __init__(
        self,
        n_sites: int | None = None,
        *,
        config: AQEHConfig = AQEHConfig(),
        max_weight: int = 1,
        syndrome_function: Callable[[PauliError], SyndromeKey] | None = None,
    ) -> None:
        resolved_n_sites = config.n_sites if n_sites is None else n_sites
        if not isinstance(resolved_n_sites, int) or isinstance(resolved_n_sites, bool):
            raise ValueError("n_sites must be a positive integer")
        if resolved_n_sites < 1:
            raise ValueError("n_sites must be a positive integer")
        if not isinstance(max_weight, int) or isinstance(max_weight, bool):
            raise ValueError("max_weight must be a non-negative integer")
        if max_weight < 0 or max_weight > resolved_n_sites:
            raise ValueError("max_weight must be between zero and n_sites")
        self.config = AQEHConfig(
            dimension=config.dimension,
            n_sites=resolved_n_sites,
            atol=config.atol,
            seed=config.seed,
            integrator=config.integrator,
        )
        self.n_sites = resolved_n_sites
        self.max_weight = max_weight
        self._syndrome_function = syndrome_function or (lambda error: error)
        self.candidates = self.generate_candidates(max_weight)
        self.syndrome_lut = self._build_lut(self.candidates)

    def weight(self, error: PauliError) -> int:
        """Count the non-identity site operators in an error tuple."""
        self._validate_error(error)
        return sum(label != (0, 0) for label in error)

    def generate_candidates(self, max_weight: int | None = None) -> list[PauliError]:
        """Generate distinct errors by site combinations and Pauli products."""
        weight_limit = self.max_weight if max_weight is None else max_weight
        if not isinstance(weight_limit, int) or isinstance(weight_limit, bool):
            raise ValueError("max_weight must be a non-negative integer")
        if weight_limit < 0 or weight_limit > self.n_sites:
            raise ValueError("max_weight must be between zero and n_sites")

        identity: PauliLabel = (0, 0)
        nonidentity_labels = tuple(
            (shift_power, clock_power)
            for shift_power in range(self.config.dimension)
            for clock_power in range(self.config.dimension)
            if (shift_power, clock_power) != identity
        )
        candidates: list[PauliError] = [(identity,) * self.n_sites]
        for weight in range(1, weight_limit + 1):
            for positions in combinations(range(self.n_sites), weight):
                for operators in product(nonidentity_labels, repeat=weight):
                    error = [identity] * self.n_sites
                    for position, operator in zip(positions, operators, strict=True):
                        error[position] = operator
                    candidates.append(tuple(error))
        return candidates

    def _validate_error(self, error: PauliError) -> None:
        if len(error) != self.n_sites:
            raise ValueError(f"error must contain exactly {self.n_sites} site labels")
        dimension = self.config.dimension
        for label in error:
            if (
                not isinstance(label, tuple)
                or len(label) != 2
                or any(not isinstance(power, (int, np.integer)) for power in label)
                or any(not 0 <= int(power) < dimension for power in label)
            ):
                raise ValueError(
                    "each site label must be a pair of integer powers in "
                    f"[0, {dimension - 1}]"
                )

    def _build_lut(self, candidates: Iterable[PauliError]) -> dict[SyndromeKey, PauliError]:
        lut: dict[SyndromeKey, PauliError] = {}
        for error in candidates:
            self._validate_error(error)
            syndrome = self._syndrome_function(error)
            current = lut.get(syndrome)
            if current is None or (self.weight(error), error) < (
                self.weight(current),
                current,
            ):
                lut[syndrome] = error
        return lut

    def syndrome_for_error(self, error: PauliError) -> SyndromeKey:
        """Return the configured syndrome key for a known Pauli error."""
        self._validate_error(error)
        return self._syndrome_function(error)

    def correction_for_error(self, error: PauliError) -> ComplexMatrix:
        """Build the global unitary that inverts the supplied Pauli error."""
        self._validate_error(error)
        local_dimension = self.config.dimension
        correction = np.array([[1.0 + 0.0j]], dtype=np.complex128)
        for shift_power, clock_power in error:
            # (X^a Z^b)^† is, up to a global phase, X^-a Z^-b. Global phases
            # cancel in U rho U†, so the inverse exponents suffice here.
            local_correction = generalized_pauli(
                -int(shift_power), -int(clock_power), self.config
            )
            correction = np.kron(correction, local_correction)
        expected_shape = (local_dimension**self.n_sites,) * 2
        if correction.shape != expected_shape:
            raise RuntimeError("constructed correction has an unexpected shape")
        return correction

    def decode(self, syndrome_outcome: SyndromeKey) -> ComplexMatrix:
        """Look up the minimum-weight correction for a syndrome key.

        Returns the global generalized-Pauli correction matrix. Unknown
        syndromes raise ``KeyError`` rather than silently applying identity.
        """
        try:
            error = self.syndrome_lut[syndrome_outcome]
        except (KeyError, TypeError) as error_lookup:
            raise KeyError(f"unknown syndrome outcome: {syndrome_outcome!r}") from error_lookup
        return self.correction_for_error(error)


def apply_correction(
    rho: ArrayLike,
    correction_op: ArrayLike,
    config: AQEHConfig = AQEHConfig(),
) -> ComplexMatrix:
    """Apply a global correction unitary as ``U @ rho @ U.conj().T``."""
    state = validate_density_matrix(rho, config)
    unitary = np.asarray(correction_op, dtype=np.complex128)
    expected_shape = state.shape
    if unitary.shape != expected_shape:
        raise ValueError(f"correction_op must have shape {expected_shape}")
    if not np.all(np.isfinite(unitary)):
        raise ValueError("correction_op must contain only finite values")
    identity = np.eye(state.shape[0], dtype=np.complex128)
    if not np.allclose(unitary.conj().T @ unitary, identity, atol=config.atol, rtol=0.0):
        raise ValueError("correction_op must be unitary")
    corrected = unitary @ state @ unitary.conj().T
    return validate_density_matrix(corrected, config)
