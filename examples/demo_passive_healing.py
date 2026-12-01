"""Small hybrid analog--digital qudit simulation and illustrative sweep.

The plot compares an unencoded five-level register against a minimal repetition
code under an independently sampled generalized-Pauli X-error channel. The
analog component is a Lindblad relaxation channel applied between digital
syndrome rounds. This is a pedagogical demonstration of a hybrid simulation
loop, not evidence of a fault-tolerant threshold: the default computational
basis projectors and example repetition code are deliberately small toy models.
"""

from __future__ import annotations

import logging
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from aqeh32 import AQEHConfig, Decoder, apply_correction, generalized_pauli_x
from aqeh32.lindblad import lindblad_step

LOGGER = logging.getLogger(__name__)


def _embed_single_site(operator: np.ndarray, site: int, n_sites: int) -> np.ndarray:
    identity = np.eye(operator.shape[0], dtype=np.complex128)
    factors = [identity] * n_sites
    factors[site] = operator
    result = factors[0]
    for factor in factors[1:]:
        result = np.kron(result, factor)
    return result


def _repetition_state(config: AQEHConfig) -> np.ndarray:
    """Prepare |0...0> as a simple classical repetition-code codeword."""
    state = np.zeros(config.hilbert_dimension, dtype=np.complex128)
    state[0] = 1.0
    return np.outer(state, state.conj())


def _make_decoder(config: AQEHConfig) -> Decoder:
    """Construct an example decoder using the classical word syndrome key."""

    def syndrome_for_error(error: tuple[tuple[int, int], ...]) -> tuple[int, ...]:
        # Computational-basis X shifts alter the detected symbol at each site;
        # this toy syndrome is the resulting word relative to the all-zero word.
        return tuple(shift for shift, _clock in error)

    return Decoder(
        config=config,
        max_weight=config.n_sites,
        syndrome_function=syndrome_for_error,
    )


def run_sweep(
    *,
    output_path: Path = Path("aqeh32_threshold_demo.png"),
    seed: int = 1729,
    trials: int = 200,
) -> tuple[np.ndarray, np.ndarray]:
    """Run the small illustrative noise sweep and save a log-log plot."""
    if trials < 1:
        raise ValueError("trials must be positive")
    config = AQEHConfig(dimension=5, n_sites=3, seed=seed)
    decoder = _make_decoder(config)
    initial = _repetition_state(config)
    shift = generalized_pauli_x(config)
    identity = np.eye(config.dimension, dtype=np.complex128)
    # Weak amplitude damping supplies continuous analog relaxation. Its rate
    # and interval are intentionally small for the demonstration's runtime.
    relaxation = np.zeros((config.dimension, config.dimension), dtype=np.complex128)
    relaxation[0, 1] = 1.0
    hamiltonian = np.zeros((config.hilbert_dimension, config.hilbert_dimension), dtype=np.complex128)
    jump_ops = [0.015**0.5 * _embed_single_site(relaxation, site, config.n_sites)
                for site in range(config.n_sites)]
    p_values = np.logspace(-3, -0.5, 6)
    logical_error_rates = np.zeros_like(p_values)
    rng = np.random.default_rng(seed)

    for p_index, physical_error_rate in enumerate(p_values):
        failures = 0
        for _ in range(trials):
            rho = initial.copy()
            # Apply an analog Lindblad interval, then a stochastic digital error.
            rho = lindblad_step(rho, hamiltonian, jump_ops, 0.02, config)
            error = [(0, 0)] * config.n_sites
            for site in range(config.n_sites):
                if rng.random() < physical_error_rate:
                    error[site] = (1, 0)
            error_tuple = tuple(error)
            unitary = np.array([[1.0 + 0.0j]], dtype=np.complex128)
            for shift_power, clock_power in error_tuple:
                local = np.linalg.matrix_power(shift, shift_power) @ np.linalg.matrix_power(
                    np.diag(np.exp(2j * np.pi * np.arange(config.dimension) / config.dimension)),
                    clock_power,
                )
                unitary = np.kron(unitary, local)
            corrupted = unitary @ rho @ unitary.conj().T
            syndrome = decoder.syndrome_for_error(error_tuple)
            correction = decoder.decode(syndrome)
            recovered = apply_correction(corrupted, correction, config)
            if not np.allclose(recovered, initial, atol=config.atol, rtol=0.0):
                failures += 1
        logical_error_rates[p_index] = failures / trials

    # Avoid a zero-valued log coordinate when the finite sample has no failures.
    plotted_rates = np.maximum(logical_error_rates, 1.0 / trials)
    figure, axis = plt.subplots(figsize=(6.4, 4.2))
    axis.loglog(p_values, plotted_rates, marker="o", label="toy logical error rate")
    axis.loglog(p_values, p_values, linestyle="--", color="gray", label="physical rate reference")
    axis.set_xlabel("Physical error rate")
    axis.set_ylabel("Logical error rate (empirical floor shown)")
    axis.set_title("AQEH32 hybrid analog–digital toy demonstration")
    axis.grid(True, which="both", linestyle=":", alpha=0.6)
    axis.legend()
    figure.tight_layout()
    figure.savefig(output_path, dpi=160)
    plt.close(figure)
    LOGGER.info("Saved illustrative logical-error sweep to %s", output_path)
    return p_values, logical_error_rates


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    run_sweep()


if __name__ == "__main__":
    main()
