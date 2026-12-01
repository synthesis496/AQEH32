# AQEH32: Hybrid Quantum Error-Correction and Passive-Healing Simulator

**Architect:** Chutiphong Bunloed (Buriram, Thailand)  
**ORCID:** [0009-0003-4295-7521](https://orcid.org/0009-0003-4295-7521)  
**DOI:** [10.5281/Zenodo.23286311](https://doi.org/10.5281/zenodo.23286311)  
**Language:** Python  
**License:** GNU Affero General Public License v3.0 — see [`LICENSE`](LICENSE)

AQEH32 is an experimental Python simulator for a 5-level qudit system on multiple sites. The repository combines several independently implemented components: charge operators, a mirror permutation operator, a Fibonacci timing function, an active error-candidate decoder, a Lindblad jump operator, and a forward-Euler state evolution loop.

> **Scope:** The active implementation is [`aqeh.py`](aqeh.py). It is a standalone module rather than an installed package or command-line application. The simulator components must be called manually; there is no complete automatic hybrid simulation workflow, package configuration, or test suite in the repository.

## Implemented Features

- Configures 5-level qudits across 3 sites by default.
- Defines two single-site diagonal charge operators.
- Builds a mirrored permutation operator, `U_Fold`, for each site.
- Generates Fibonacci-based healing timestamps.
- Generates and filters low-weight error candidates.
- Builds a Lindblad healing operator for all sites.
- Evolves a density matrix with one explicit forward-Euler Lindblad step per time interval.
- Applies a permutation transformation selected from a decoded error tuple.

The SO(32) terminology in the repository description refers to the conceptual inspiration for the charge-sector implementation. The current code defines only the diagonal charge operators described below; it does not implement the SO(32) Lie algebra or group in full.

## Requirements

- Python 3.8 or later
- NumPy
- SciPy

Install the dependencies:

```bash
python -m pip install numpy scipy
```

Clone the repository and run Python from its root directory:

```bash
git clone https://github.com/synthesis496/AQEH32.git
cd AQEH32
python
```

The module is imported directly:

```python
import aqeh
```

There is currently no `requirements.txt`, `pyproject.toml`, setup script, command-line interface, or automated test suite.

> Although `scipy.linalg.expm` is imported in `aqeh.py`, the current implementation does not call `expm`.

## Default Configuration

| Constant | Default | Meaning |
|---|---:|---|
| `DIM_QUDIT` | `5` | Number of levels in each qudit |
| `N_SITES` | `3` | Number of sites |
| `GAMMA` | `2.0` | Healer coupling used in `sqrt(gamma) * L` |
| `TAU_0` | `1.0` | Base Fibonacci timestamp unit |
| `FIB` | `[1, 2, 3, 5, 8, 13, 21, 34]` | Fibonacci-like timing sequence |
| `MODULUS` | `5` | Modulus used by decoder conservation checks |

`total_dim(n_sites=N_SITES)` returns `DIM_QUDIT ** n_sites`. With the defaults, the total Hilbert-space dimension is `5**3 = 125`, and density matrices have shape `125 × 125`.

The single-site charge operators are:

```text
Q_A_SINGLE = diag(0, 1, 2, 3, 4)
Q_B_SINGLE = diag(0, 4, 3, 2, 1)
```

## Basic Example

The following example calls the functions implemented in `aqeh.py`: it initializes a state, builds a healing operator, evolves the state, generates decoder candidates, decodes a supplied syndrome, and applies the returned transformation.

```python
import numpy as np
import aqeh

# Initialize |0,0,0> for a 3-site, 5-level system.
dim = aqeh.total_dim()
rho0 = np.zeros((dim, dim), dtype=complex)
rho0[0, 0] = 1.0

# Build the healing operator and evolve in 100 equal steps.
L_heal = aqeh.build_L_heal()
times = np.linspace(0.0, 1.0, 101)
states = aqeh.evolve(rho0, L_heal, times)
rho_final = states[-1]

# Generate candidates and decode one example syndrome.
decoder = aqeh.Decoder()
candidates = decoder.step3_generate_candidates(max_weight=2)
syndrome = (1, 4)
error = decoder.decode(syndrome, candidates)

# Apply the decoded result to the final evolved state.
rho_corrected = aqeh.apply_correction(rho_final, error)

print("Number of stored states:", len(states))
print("Decoded error:", error)
print("Corrected state shape:", rho_corrected.shape)
```

This example demonstrates the available API calls. It does not prove that `rho_corrected` is physically valid or that the decoder corrected an actual generated error.

## API Reference

### Dimension and operator embedding

- `total_dim(n_sites=N_SITES)` — returns `DIM_QUDIT ** n_sites`.
- `embed(op, site, n_sites=N_SITES)` — places `op` on `site` and identity operators on the remaining sites using Kronecker products.
- `build_U_FFold()` — is **not** the implementation name. The available function is `build_U_Fold()`.

`build_U_Fold()` builds a single-site permutation operator that maps:

```text
0 -> 4
1 -> 3
2 -> 2
3 -> 1
4 -> 0
```

It embeds this permutation on every configured site and multiplies the resulting operators.

### Fibonacci timing

`T_fibonacci(t, tau_0=TAU_0, fib=FIB)` returns:

```python
[n * tau_0 for n in fib if n * tau_0 <= t]
```

This function produces timestamps only. It is not called by `evolve()`, and it does not schedule decoding or healing automatically.

### Active decoder

`Decoder(n_sites=N_SITES)` exposes the following methods:

1. `weight(e)` — counts values in `e` that are not zero.
2. `delta_charge(e)` — sums the diagonal charge values for every nonzero or zero component listed in `e`.
3. `step1_compute_syndrome(s)` — returns the supplied syndrome unchanged.
4. `step2_check_conservation(syndrome)` — checks that `(dQA + dQB) % MODULUS == 0`.
5. `step3_generate_candidates(max_weight=2)` — creates candidate tuples containing values `1` through `4`.
6. `step4_conservation_filter(candidates)` — keeps candidates whose charge sum is divisible by 5.
7. `step5_mirror_filter(candidates)` — applies `4 - x` to every candidate value and retains candidates passing the charge check.
8. `step6_minimum_weight(candidates)` — returns a minimum-weight candidate using `min(candidates, key=self.weight)`.
9. `decode(syndrome, candidates)` — validates the syndrome, applies the two filters, and returns the minimum-weight candidate or `"FLAG_UNCORRECTABLE"`.

The caller must generate candidate tuples explicitly. `decode()` does not directly compare the supplied syndrome to candidate charge values after the initial conservation check.

Candidate generation uses `itertools.product` and allows repeated positions in the same candidate. If the same position receives multiple values within one generated combination, later assignments overwrite earlier assignments, so the final tuple may have an effective weight lower than the requested iteration weight.

### Passive healing

`build_L_heal(gamma=GAMMA)` constructs a `125 × 125` default jump operator by embedding a single-site jump matrix across all sites and multiplying the result by `sqrt(gamma)`.

The single-site jump matrix contains three nonzero entries:

```text
[0, 2] = 1
[1, 3] = 1
[0, 4] = 1
```

`lindblad_step(rho, L, dt)` computes:

```text
drho/dt = L rho L† - 0.5 * (L†L rho + rho L†L)
```

and applies one explicit Euler step:

```python
rho_next = rho + dt * drho
```

`evolve(rho0, L, times)` stores an initial copy of `rho0`, then calls `lindblad_step()` for every difference `times[i] - times[i-1]`.

This is a small forward-Euler implementation, not an adaptive or exact Lindblad propagator. It does not verify positivity, trace preservation, matrix dimensions, or monotonic time values. The final result can depend strongly on timestep size.

### Correction application

`apply_correction(rho, e_star)`:

- returns `rho` unchanged when `e_star == "FLAG_UNCORRECTABLE"`;
- otherwise converts the candidate tuple into a basis index;
- creates a permutation matrix with entries swapping the calculated index and index `0`;
- returns `U @ rho @ U.conjugate().T`.

The implementation swaps the initial basis state and does not currently verify that the constructed matrix is a valid physical correction operator for the supplied error model. It should therefore be treated as an experimental transformation rather than as a verified quantum-correction implementation.

## Current Limitations

- Most functions assume the global `N_SITES = 3` value.
- `build_U_Fold()`, `build_L_heal()`, and `apply_correction()` do not fully adapt to arbitrary site counts.
- Fibonacci timestamps are independent of evolution and decoding.
- There is no automatic noise or error-generation channel.
- There is no measurement stage that derives a syndrome directly from `rho`.
- There is no success-rate calculation or visualization.
- There is no input validation for time steps, matrix dimensions, or state normalization.
- There are no automated tests or CI configuration in the repository.
- The decoder is an algorithmic candidate filter; it is not a complete stabilizer or surface-code decoder.

## Contributing

Contributions may include:

- Automated tests for candidate generation and filters
- Validation of density-matrix evolution and correction properties
- Consistent support for configurable site counts
- Noise and syndrome-generation models
- Success-rate and fidelity visualization
- Input validation and numerical stability improvements

Contact: [synthesis496@gmail.com](mailto:synthesis496@gmail.com)

Copyright (c) 2026 Chutiphong Bunloed. All Rights Reserved.
