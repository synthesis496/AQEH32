# AQEH32 — Hybrid Analog–Digital QEC Framework

AQEH32 is a Python research prototype for exploring building blocks of hybrid analog–digital quantum error correction (QEC) in qudit systems. It combines numerical Lindblad evolution of density matrices with projective measurement utilities and a finite minimum-weight lookup-table (LUT) decoder for generalized-Pauli errors.

The default configuration models **three five-level qudits** (`dimension=5`, `n_sites=3`), giving a Hilbert-space dimension of \(5^3=125\). Both the local qudit dimension and number of sites can be changed through `AQEHConfig`.

> **Research software, not a validated QEC system.** The repository provides useful simulation primitives and an illustrative toy example. Its default computational-basis measurement is not a stabilizer-syndrome measurement, and the example does not establish fault tolerance, a physical threshold, or a passive-healing advantage.

## Contents

- [Features](#features)
- [How the components fit together](#how-the-components-fit-together)
- [Repository layout](#repository-layout)
- [Requirements and setup](#requirements-and-setup)
- [Quick start](#quick-start)
- [Run the illustrative example](#run-the-illustrative-example)
- [Run the tests](#run-the-tests)
- [Numerical conventions](#numerical-conventions)
- [Limitations and scope](#limitations-and-scope)
- [License and citation](#license-and-citation)

## Features

- **Configurable qudit registers:** immutable `AQEHConfig` sets the local dimension, site count, numerical tolerance, random seed, and Lindblad integrator. The default local dimension is 5 and the default register contains 3 sites.
- **Generalized qudit Pauli operators:** constructs shift \(X\), clock \(Z\), and \(X^a Z^b\) operators, with powers interpreted modulo the local dimension.
- **Density-matrix validation:** checks that states have the expected shape, finite entries, Hermiticity, unit trace, and positive semidefiniteness within the configured tolerance.
- **Lindblad dynamics:** evolves states under a Hamiltonian and a collection of jump operators. The `expm` option exponentiates the Liouvillian for a constant generator; `rk4` selects classical fourth-order Runge–Kutta. Each step normalizes and projects the numerical result back to a valid density matrix.
- **Projective measurement utilities:** supplies a complete computational-basis projective measurement by default, samples an outcome, and returns the corresponding collapsed density matrix. Callers may provide another complete set of projectors.
- **Finite minimum-weight decoder:** enumerates generalized-Pauli error candidates up to a configured weight, maps them to syndrome keys using a caller-supplied function, and chooses a lowest-weight candidate for each key. Corrections are returned as unitary matrices and applied by conjugation.
- **Illustrative hybrid sweep:** a small example alternates a Lindblad relaxation interval with sampled generalized-Pauli X errors and digital correction, then plots empirical logical-error rates.

## How the components fit together

The package provides components that can be assembled into a simulation workflow:

1. Configure the register with `AQEHConfig` and represent its state as a density matrix of shape `(dimension**n_sites, dimension**n_sites)`.
2. Evolve the state with `lindblad_step` or `evolve`, supplying a Hermitian Hamiltonian and Lindblad jump operators.
3. Extract a sampled measurement outcome and collapsed state with `measure_syndrome`. By default, the projectors resolve the identity in the full computational basis.
4. Configure `Decoder` with a syndrome function appropriate to the code or toy model. The decoder builds a finite LUT from candidate Pauli errors and returns the corresponding inverse correction unitary.
5. Apply the correction using `apply_correction`.

These are composable primitives, not a turnkey stabilizer-code pipeline. In particular, the default measurement outcome is a computational-basis index, whereas the decoder's default syndrome key is the full site-by-site Pauli exponent tuple. A code-specific mapping and compatible measurement projectors are needed to connect those two interfaces meaningfully. The example supplies its own toy syndrome function and computes the syndrome from the sampled error tuple; it does not use the default measurement routine as a stabilizer measurement.

## Repository layout

```text
.
├── aqeh.py                         # Separate monolithic experimental prototype
├── examples/
│   └── demo_passive_healing.py      # Illustrative sweep and plot
├── src/aqeh32/
│   ├── __init__.py                  # Public package exports
│   ├── config.py                    # AQEHConfig and Hilbert-space dimension
│   ├── decoder.py                   # Candidate generation, LUT, corrections
│   ├── lindblad.py                  # Lindblad generator and time evolution
│   ├── pauli.py                     # Generalized qudit Pauli operators
│   ├── syndrome.py                  # Projectors and sampled measurement
│   └── validate.py                  # Density-matrix validation
└── tests/
    ├── test_decoder.py
    ├── test_lindblad.py
    ├── test_pauli.py
    └── test_syndrome.py
```

`aqeh.py` is a separate, older-style monolithic prototype with its own constants and simplified decoder/simulation functions. The modular `src/aqeh32/` package is the implementation used by the example and component tests; the two interfaces should not be assumed interchangeable.

## Requirements and setup

The code uses Python, NumPy, and SciPy. The example additionally uses Matplotlib, and the test suite uses pytest. From the repository root, install the dependencies with:

```bash
python -m pip install numpy scipy matplotlib pytest
```

This repository uses a `src/` package layout. For commands that import the package directly from a checkout, add `src` to `PYTHONPATH`:

```bash
PYTHONPATH=src python -c "from aqeh32 import AQEHConfig; print(AQEHConfig())"
```

PowerShell equivalent:

```powershell
$env:PYTHONPATH = "src"
python -c "from aqeh32 import AQEHConfig; print(AQEHConfig())"
```

## Quick start

The following constructs a five-level qudit's shift operator and advances a one-site density matrix by one Lindblad time step:

```python
import numpy as np

from aqeh32 import AQEHConfig, generalized_pauli_x, lindblad_step

config = AQEHConfig(dimension=5, n_sites=1)
shift = generalized_pauli_x(config)

state_vector = np.zeros(config.hilbert_dimension, dtype=np.complex128)
state_vector[0] = 1.0
rho = np.outer(state_vector, state_vector.conj())

hamiltonian = np.zeros((config.hilbert_dimension, config.hilbert_dimension), dtype=np.complex128)
jump_ops = []  # No dissipative channels in this minimal example.
rho_next = lindblad_step(rho, hamiltonian, jump_ops, dt=0.01, config=config)
```

For a three-site register, use `AQEHConfig(dimension=5, n_sites=3)`. Its state and global operators act on a 125-dimensional Hilbert space, so dense matrix calculations can become expensive as the system grows.

## Run the illustrative example

From the repository root:

```bash
PYTHONPATH=src python examples/demo_passive_healing.py
```

The example prepares the classical repetition-code word \(|000\rangle\) in a three-site, five-level register. For each of six independently sampled physical X-error rates, it runs 200 trials by default. Each trial applies a short Lindblad relaxation interval, samples site-wise generalized-Pauli X errors, obtains a toy syndrome from the injected error tuple, applies the LUT correction, and records whether the recovered density matrix differs from the initial state.

The script writes `aqeh32_threshold_demo.png` to the current working directory. Its seeded random-number generator makes the sweep reproducible for a fixed configuration. For display on a logarithmic plot, zero observed failures are shown at a finite-sample floor of `1 / trials`; the returned empirical rates retain their actual values. The figure is a pedagogical visualization only and must not be interpreted as a measured code threshold or evidence that analog dynamics improves QEC.

## Run the tests

From the repository root:

```bash
PYTHONPATH=src pytest
```

The tests cover generalized-Pauli dimensions, unitarity and commutation; density-matrix validation; measurement-projector completeness, state collapse and reproducibility; decoder candidate generation, correction of single-site Pauli errors and minimum-weight LUT selection; and Lindblad evolution, including selectable integrators and long-run trace/positivity checks.

## Numerical conventions

- A register of `n_sites` qudits, each of local dimension `dimension`, has Hilbert-space dimension `dimension**n_sites`.
- Site-wise decoder errors are tuples of `(shift_power, clock_power)` labels. `(0, 0)` denotes identity; other powers are reduced modulo the local dimension when constructing operators.
- `Decoder.max_weight` limits the number of sites with non-identity error labels in its candidate set. Decoding selects the lowest-weight candidate associated with a syndrome key; it does not search errors outside that set.
- `AQEHConfig.integrator` accepts `"expm"` or `"rk4"` and defaults to `"expm"`. Density matrices and operators are represented as complex NumPy arrays.
- Measurement sampling uses a local NumPy random generator. A supplied `seed` takes precedence over `config.seed` and does not mutate NumPy's global random state.

## Limitations and scope

- **No complete fault-tolerant code is implemented.** The repository does not provide a validated encoder, stabilizer generators, subsystem gauge structure, or a fault-tolerance proof.
- **Default projectors are not code syndromes.** `syndrome_projectors()` returns rank-one computational-basis projectors over the full register. They form a valid complete projective measurement, but are not stabilizer syndrome projectors.
- **Measurement and decoding need code-specific integration.** The decoder's default key is the complete Pauli-error tuple. A custom syndrome function and a compatible measurement-to-syndrome mapping are needed for a physical code workflow.
- **The LUT is finite and model-dependent.** It considers only generated candidates up to `max_weight`. If different errors share a syndrome, the table retains a minimum-weight candidate; this does not establish that the choice is logically correct or unique.
- **The example is intentionally a toy model.** It uses a classical repetition word and a simple error-derived syndrome; it is not a general qudit stabilizer-code simulation and does not establish a threshold or passive-healing benefit.
- **SO(32) is inspiration, not an implementation.** Despite the project name and experimental framing, no SO(32) algebra, lattice, or representation is constructed by the modular package.
- **Dense linear algebra limits scale.** The Hilbert space grows exponentially with site count. Liouvillian exponentiation in particular operates on a space whose dimension scales quadratically in the Hilbert-space dimension, so these routines are intended for small simulations.
- **The separate `aqeh.py` prototype has different behavior.** It should be treated as an experimental script rather than documentation of the modular package API.

## License and citation

AQEH32 is distributed under the **GNU Affero General Public License v3.0**. See [`LICENSE`](LICENSE) for the full license text.

Chutiphong. (2026). *synthesis496/AQEH32: AQEH32* (Version v1.3.0) [Computer software]. Zenodo. https://doi.org/10.5281/zenodo.24715316
