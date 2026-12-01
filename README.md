# AQEH32: Hybrid Quantum Error-Correction and Passive-Healing Simulator

**Architect:** Chutiphong Bunloed (Buriram, Thailand)  
**ORCID:** [0009-0003-4295-7521](https://orcid.org/0009-0003-4295-7521)  
**DOI:** [10.5281/Zenodo.23286311](https://doi.org/10.5281/Zenodo.23286311)  
**Language:** Python  
**License:** GNU Affero General Public License v3.0 — see [`LICENSE`](LICENSE)

AQEH32 is an experimental Python simulator for a three-site system of five-level qudits. Its active implementation is the standalone module [`aqeh.py`](aqeh.py). The module combines diagonal charge operators, a mirror permutation, Fibonacci-derived correction times, a candidate-based decoder, a collective Lindblad jump operator, and a hybrid simulation loop.

> **Scope and status:** This repository currently contains a single implementation module, `aqeh.py`, and this README. It is not packaged as an installable Python distribution and has no command-line interface, automated test suite, or CI configuration. The simulator is a prototype: its decoder and correction operations are not a validated quantum error-correction code.

## What the code implements

- A configurable Hilbert-space dimension helper for five-level qudits, with three sites by default.
- Two single-site diagonal charge operators, `Q_A_SINGLE` and `Q_B_SINGLE`.
- A single-site mirror permutation and its embedding across the configured sites.
- A helper that returns Fibonacci-derived timestamps up to a requested time.
- Candidate tuple generation and modular charge filters in `Decoder`.
- A collective jump operator and explicit forward-Euler Lindblad evolution.
- Basis-state swap operations used by both error injection and correction.
- Rounded total-charge syndrome measurement from a density matrix.
- An integrated simulation function that interleaves passive evolution with Fibonacci-timed decoding/correction and returns a squared Uhlmann fidelity.

The `SO(32)` wording in the project description is conceptual inspiration only. The current module does not construct an SO(32) algebra or implement a complete SO(32)-based code.

## Requirements and setup

- Python 3.8 or later
- NumPy
- SciPy

Install the runtime dependencies:

```bash
python -m pip install numpy scipy
```

Clone the repository and import the module from its root directory:

```bash
git clone https://github.com/synthesis496/AQEH32.git
cd AQEH32
python
```

```python
import aqeh
```

There is no `requirements.txt`, `pyproject.toml`, setup script, or CLI at present. `scipy.linalg.expm` is imported in `aqeh.py`, but is not used by the current implementation.

## Default configuration

| Constant | Default | Meaning |
|---|---:|---|
| `DIM_QUDIT` | `5` | Number of levels per qudit |
| `N_SITES` | `3` | Number of sites |
| `GAMMA` | `2.0` | Coupling scale for the healing jump operator |
| `TAU_0` | `1.0` | Base unit for Fibonacci timestamps |
| `FIB` | `[1, 2, 3, 5, 8, 13, 21, 34]` | Integer sequence used to generate timestamps |
| `MODULUS` | `5` | Modulus used by decoder conservation checks |

`total_dim(n_sites=N_SITES)` returns `DIM_QUDIT ** n_sites`. With the defaults, the Hilbert-space dimension is `5**3 = 125`; density matrices have shape `(125, 125)`.

The single-site charge operators are:

```text
Q_A_SINGLE = diag(0, 1, 2, 3, 4)
Q_B_SINGLE = diag(0, 4, 3, 2, 1)
```

## Quick start: run the hybrid simulation

The module's `__main__` example initializes the all-zero pure state, injects the tuple `(1, 0, 0)`, simulates through time `1.0` with a nominal step size of `0.05`, and prints the final fidelity:

```bash
python aqeh.py
```

The same workflow can be called from Python:

```python
import numpy as np
import aqeh

# Prepare |0,0,0><0,0,0| for the default 3-site, 5-level system.
dim = aqeh.total_dim()
state = np.zeros(dim, dtype=complex)
state[0] = 1.0
rho0 = np.outer(state, state.conj())

final_rho, fidelity = aqeh.run_hybrid_simulation(
    rho0,
    t_max=1.0,
    dt=0.05,
    initial_error=(1, 0, 0),
)

print("Final density-matrix shape:", final_rho.shape)
print("Squared Uhlmann fidelity:", fidelity)
```

`fidelity` compares the final state with the original `rho0`, before the optional error injection. The simulation does not establish that the injected error was physically corrected; the value is a numerical metric for the implemented operations.

## API reference

### Dimensions and operator embedding

- `total_dim(n_sites=N_SITES)` returns `DIM_QUDIT ** n_sites`.
- `embed(op, site, n_sites=N_SITES)` returns the Kronecker product with `op` at `site` and identity operators at the other sites. Site indices are zero-based.
- `build_U_Fold()` constructs a permutation for each site and multiplies the embedded permutations. The single-site mapping is `0 ↔ 4`, `1 ↔ 3`, and `2 → 2`.

`build_U_Fold()` takes no site-count argument and uses the module-level `N_SITES`.

### Fibonacci timestamps

`T_fibonacci(t, tau_0=TAU_0, fib=FIB)` returns the list:

```python
[n * tau_0 for n in fib if n * tau_0 <= t]
```

This helper only generates timestamps; it does not itself run evolution or decoding. The integrated simulation uses it to determine its active-correction event times. With the defaults, the first event is at `t = 1`, not at `t = 0`.

### Decoder

`Decoder(n_sites=N_SITES)` provides these methods:

1. `weight(e)` counts tuple entries that are nonzero.
2. `delta_charge(e)` sums the diagonal entries of `Q_A_SINGLE` and `Q_B_SINGLE` indexed by the values in `e`, returning `(dQA, dQB)`.
3. `step1_compute_syndrome(s)` returns `s` unchanged.
4. `step2_check_conservation(syndrome)` checks whether `(dQA + dQB) % MODULUS == 0`.
5. `step3_generate_candidates(max_weight=2)` creates tuples by assigning values from `1` through `4` to positions across the configured sites.
6. `step4_conservation_filter(candidates)` keeps candidates whose summed charge components are divisible by `5`.
7. `step5_mirror_filter(candidates)` applies `4 - x` to every tuple entry and retains candidates passing the same charge-sum check.
8. `step6_minimum_weight(candidates)` returns a candidate with minimum `weight`.
9. `decode(syndrome, candidates)` checks syndrome conservation, applies both candidate filters, and returns a minimum-weight candidate, or the string `"FLAG_UNCORRECTABLE"` if the syndrome fails or no candidate survives.

Important implementation details and limitations:

- `decode()` does **not** compare the syndrome values with the charge values of each candidate. The syndrome is only used for the initial modular-conservation check.
- Candidate generation uses `itertools.product(..., repeat=w)`. Positions may repeat; when a position is assigned more than once, the later assignment overwrites the earlier value. This can produce duplicate tuples and tuples whose actual nonzero count is below the requested `w`.
- The current diagonal charges satisfy `Q_A[x,x] + Q_B[x,x] = 0` for `x = 0` and `5` for `x = 1..4`. Consequently, the filters' modulo-5 charge-sum condition is very permissive for the generated values; it does not constitute a full error-syndrome match.
- `step6_minimum_weight()` expects a non-empty list. `decode()` guards its own call by returning `"FLAG_UNCORRECTABLE"` when the filtered list is empty.

### Passive Lindblad evolution

`build_L_heal(gamma=GAMMA)` creates the collective jump operator. Its single-site matrix has the following nonzero entries:

```text
jump_single[0, 2] = 1
jump_single[1, 3] = 1
jump_single[0, 4] = 1
```

The module embeds this matrix at every site, sums those embedded matrices, and multiplies the result by `sqrt(gamma)`. Under the default configuration, `L` has shape `(125, 125)`.

`lindblad_step(rho, L, dt)` calculates

```text
dr​​ho/dt = L rho L† - 0.5 * (L†L rho + rho L†L)
```

and returns one explicit forward-Euler step:

```python
rho_next = rho + dt * drho
```

`evolve(rho0, L, times)` stores a copy of the initial matrix, then takes one `lindblad_step` for each adjacent pair of times and returns a list containing the initial and subsequent matrices. This low-order numerical step is not an exact or adaptive propagator. `evolve()` does not validate the time sequence, dimensions, trace, or positivity.

### Syndrome measurement

`measure_syndrome(rho)` requires `rho` to have shape `(total_dim(), total_dim())`. It embeds each single-site charge operator, sums the embeddings to form the total charges, computes their expectation values using `trace(rho @ total_charge)`, takes the real parts, rounds to the nearest integers with `numpy.rint`, and returns `(dQA, dQB)` as Python integers.

This is a rounded total-charge expectation value. It is not a measurement simulation that samples outcomes or a measurement record.

### Error injection and correction

`inject_error(rho, error_tuple)` validates that the tuple has `N_SITES` entries, each an integer from `0` to `DIM_QUDIT - 1`, and that `rho` has the default total matrix shape. It then delegates to `apply_correction()`.

`apply_correction(rho, e_star)`:

- returns `rho` unchanged when `e_star == "FLAG_UNCORRECTABLE"`;
- otherwise converts the tuple to a base-`DIM_QUDIT` basis index;
- constructs a matrix that swaps that basis index with index `0`; and
- returns `U @ rho @ U.conj().T`.

The constructed swap is its own inverse, which is why the same operation is used for injection and correction. It is a global basis-state swap, not a local per-site error operator or a general inverse of an error channel. `apply_correction()` itself does not validate tuple length, value range, or matrix shape.

### Integrated hybrid simulation

`run_hybrid_simulation(rho0, t_max, dt, initial_error=None)` returns `(final_rho, fidelity)` and performs these steps:

1. Validates that `dt > 0`, `t_max >= 0`, and `rho0` has the default matrix shape.
2. Keeps a copy of `rho0` as the fidelity reference. If supplied, injects `initial_error` into the working state.
3. Builds the healing operator and default decoder candidates (`max_weight=2`).
4. Evolves with the forward-Euler Lindblad step until `t_max`, splitting a step at a Fibonacci correction timestamp when necessary so that an event is not skipped merely because `dt` does not divide its time.
5. At each event, measures the rounded charge syndrome, decodes it, and applies the returned correction or leaves the state unchanged if the decoder flags it.
6. Computes the squared Uhlmann fidelity relative to the original input matrix and returns it with the final matrix.

The fidelity calculation symmetrizes the two matrices, clips negative eigenvalues to zero when taking square roots, and clips the final scalar to `[0, 1]`. It does not validate that the input or output is a normalized, positive-semidefinite density matrix. For `t_max = 0`, the evolution and event loop are skipped, but the fidelity calculation still runs.

## Current limitations

- The implementation is an experimental prototype, not a complete stabilizer, surface-code, or other validated QEC decoder.
- The decoder does not match candidates to the measured syndrome; its current filters are modular charge checks only.
- The correction is a basis-index swap and is not derived as the physical inverse of a generated noise process.
- Fibonacci times schedule active correction in `run_hybrid_simulation()`, but there is no stochastic noise channel or error-generation process. `initial_error` is an optional basis-state swap.
- `measure_syndrome()` rounds total-charge expectation values instead of sampling measurement outcomes.
- `build_U_Fold()`, `build_L_heal()`, `apply_correction()`, `inject_error()`, `measure_syndrome()`, and `run_hybrid_simulation()` use the global default site count and are not generally configurable for arbitrary `n_sites`.
- The Euler integration does not enforce density-matrix positivity or trace preservation numerically, and no adaptive time-step control is implemented.
- Automated tests, benchmarks, success-rate analysis, and visualization are not included.

## Contributing

Useful areas for future contributions include automated tests, a syndrome-to-candidate matching strategy, physically defined noise and correction channels, validation of state properties, robust configurable site counts, numerical-stability improvements, and fidelity or success-rate analysis.

Contact: [synthesis496@gmail.com](mailto:synthesis496@gmail.com)

Copyright (c) 2026 Chutiphong Bunloed. All Rights Reserved.
