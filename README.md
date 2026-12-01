# AQEH32 — Hybrid Analog–Digital QEC Framework

AQEH32 is a research prototype for exploring a hybrid quantum error-correction
(QEC) architecture on qudit systems, with qudit-5 as the default. It combines
continuous Lindblad evolution (analog passive dynamics) with sampled digital
syndrome measurements and generalized-Pauli correction primitives.

## What this is / is NOT

**This is:**

- A Python framework skeleton with configurable qudit dimensions and site counts.
- A Lindblad evolution module with Liouvillian-exponential and RK4 integrators.
- Generalized qudit Pauli operators, density-matrix validation, projective
  measurement, and a minimum-weight syndrome lookup decoder interface.
- An illustrative hybrid simulation demo.

**This is not:**

- A validated, fault-tolerant stabilizer-code implementation or a demonstrated
  physical threshold.
- An ML/neural-network decoder, a pure hybrid code, or an SO(32) lattice
  construction.
- A claim that the toy demo's plotted behavior establishes a QEC threshold.

## Architecture

```text
┌─────────────────────────────┐
│ Analog layer                │
│ Lindblad master equation    │
│ passive dissipative healing│
└──────────────┬──────────────┘
               │ evolved density matrix
               ▼
┌─────────────────────────────┐       ┌────────────────────────────┐
│ Digital syndrome extraction│──────▶│ Minimum-weight LUT decoder│
│ projective POVM measurement │◀──────│ Pauli correction operator │
└─────────────────────────────┘       └─────────────┬──────────────┘
               ▲                                    │ feedback
               └────────────────────────────────────┘
```

The analog layer evolves density matrices under a Lindblad generator. The
measurement interface samples a projective outcome and returns its collapsed
state. A digital decoder maps a syndrome key to a minimum-weight generalized
Pauli correction, which is applied by unitary conjugation. Code-specific
stabilizers and syndrome projectors plug into this interface; the current
syndrome default is a computational-basis projective measurement.

## Package layout

```text
src/aqeh32/
  __init__.py   public API
  config.py     immutable AQEHConfig
  pauli.py      generalized qudit X, Z, and X^a Z^b
  validate.py   density-matrix checks
  lindblad.py   expm and RK4 evolution
  syndrome.py   projectors and sampled measurement
  decoder.py    generalized-Pauli candidate LUT and correction

tests/          unit tests by component
examples/       runnable demonstrations
```

## Installation and use

Install the required numerical stack (and matplotlib for the example):

```bash
python -m pip install numpy scipy matplotlib pytest
```

From the repository root, import the public API:

```python
import numpy as np
from aqeh32 import AQEHConfig, generalized_pauli_x, lindblad_step

config = AQEHConfig(dimension=5, n_sites=1)
X = generalized_pauli_x(config)
```

If running directly from a checkout without installing the package, set
`PYTHONPATH=src` (on Windows PowerShell, `$env:PYTHONPATH = "src"`) before
invoking scripts that import `aqeh32`.

## Run the demo

```bash
PYTHONPATH=src python examples/demo_passive_healing.py
```

The demo saves `aqeh32_threshold_demo.png` in the current directory and logs
its location. It runs a small sweep of physical error rates with a seeded RNG.
The figure is illustrative only: finite sampling can hide or mimic
threshold-like behavior, and the toy decoder does not establish a code
threshold.

## Run tests

```bash
PYTHONPATH=src pytest
```

## Known Limitations

- The package is a research prototype, not a validated fault-tolerant QEC
  system. Stabilizer generators, subsystem gauge structure, and a physical
  code-space encoder are not yet implemented.
- The default syndrome projectors resolve the identity in the computational
  basis; they are not stabilizer syndrome projectors. Consequently, the
  decoder's customizable syndrome function is an interface for code-specific
  integration, not a completed measurement-to-decoder pipeline.
- Minimum-weight selection is performed over the supplied finite candidate set.
  It is not a general graph matching solver and cannot infer a unique error
  where syndromes collide or logical equivalence classes are unspecified.
- The demo uses a deliberately small toy repetition-like model and empirical
  sampling; the plot is not evidence for a physical threshold or passive
  healing advantage.
- **SO(32) is inspiration only.** No SO(32) algebra, lattice, or representation
  is constructed or implemented.
- Dense matrix exponentiation scales poorly with Hilbert-space dimension; the
  expm path is intended for small systems.

## License

GNU Affero General Public License v3.0; see [`LICENSE`](LICENSE).

Chutiphong. (2026). synthesis496/AQEH32: AQEH32 (Version v1.3.0) [Computer software]. Zenodo. https://doi.org/10.5281/zenodo.24715316
