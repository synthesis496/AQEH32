from __future__ import annotations

from dataclasses import dataclass
from typing import Literal


@dataclass(frozen=True, slots=True)
class AQEHConfig:
    """Immutable configuration shared by the AQEH32 simulation components.

    Defaults describe the repository's five-level, three-site prototype.
    Numerical tolerances and random seeds are centralized here so numerical
    behavior is explicit and reproducible.
    """

    dimension: int = 5
    n_sites: int = 3
    atol: float = 1e-10
    seed: int = 0
    integrator: Literal["expm", "rk4"] = "expm"

    def __post_init__(self) -> None:
        if self.dimension < 2:
            raise ValueError("dimension must be at least 2")
        if self.n_sites < 1:
            raise ValueError("n_sites must be at least 1")
        if self.atol <= 0.0:
            raise ValueError("atol must be positive")
        if self.integrator not in ("expm", "rk4"):
            raise ValueError("integrator must be 'expm' or 'rk4'")

    @property
    def hilbert_dimension(self) -> int:
        """Return the dimension of the full multi-site Hilbert space."""
        return self.dimension**self.n_sites
