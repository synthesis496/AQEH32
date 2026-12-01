from __future__ import annotations

import numpy as np
import pytest

from src.aqeh32.config import AQEHConfig
from src.aqeh32.decoder import Decoder, PauliError, apply_correction
from src.aqeh32.validate import validate_density_matrix


def _test_config() -> AQEHConfig:
    return AQEHConfig(dimension=5, n_sites=3, atol=1e-10)


def test_candidate_generator_has_no_duplicates_and_uses_site_combinations() -> None:
    decoder = Decoder(config=_test_config(), max_weight=2)
    candidates = decoder.generate_candidates(max_weight=2)

    assert len(candidates) == len(set(candidates))
    assert all(decoder.weight(error) <= 2 for error in candidates)
    assert sum(decoder.weight(error) == 1 for error in candidates) == 3 * 24


def test_single_site_pauli_errors_are_recovered() -> None:
    config = _test_config()
    decoder = Decoder(config=config, max_weight=1)
    vector = np.zeros(config.hilbert_dimension, dtype=np.complex128)
    vector[0] = 1.0
    encoded_rho = np.outer(vector, vector.conj())

    for site in range(config.n_sites):
        for shift_power in range(config.dimension):
            for clock_power in range(config.dimension):
                if (shift_power, clock_power) == (0, 0):
                    continue
                error: PauliError = tuple(
                    (shift_power, clock_power) if index == site else (0, 0)
                    for index in range(config.n_sites)
                )
                injected = decoder.correction_for_error(error).conj().T
                corrupted_rho = injected @ encoded_rho @ injected.conj().T
                validate_density_matrix(corrupted_rho, config)

                outcome = decoder.syndrome_for_error(error)
                correction = decoder.decode(outcome)
                recovered_rho = apply_correction(corrupted_rho, correction, config)

                assert np.allclose(recovered_rho, encoded_rho, atol=config.atol, rtol=0.0)


def test_lut_selects_minimum_weight_candidate_for_colliding_syndrome() -> None:
    config = _test_config()

    def coarse_syndrome(error: PauliError) -> int:
        return sum(shift + clock for shift, clock in error) % 5

    decoder = Decoder(config=config, max_weight=2, syndrome_function=coarse_syndrome)
    for syndrome, selected in decoder.syndrome_lut.items():
        matching = [
            candidate
            for candidate in decoder.candidates
            if coarse_syndrome(candidate) == syndrome
        ]
        assert decoder.weight(selected) == min(decoder.weight(item) for item in matching)


def test_decode_rejects_unknown_syndrome() -> None:
    decoder = Decoder(config=_test_config(), max_weight=1)
    with pytest.raises(KeyError):
        decoder.decode("not-a-syndrome")


def test_apply_correction_rejects_nonunitary_operator() -> None:
    config = _test_config()
    rho = np.zeros((config.hilbert_dimension, config.hilbert_dimension), dtype=np.complex128)
    rho[0, 0] = 1.0
    nonunitary = np.zeros_like(rho)

    with pytest.raises(ValueError, match="unitary"):
        apply_correction(rho, nonunitary, config)
