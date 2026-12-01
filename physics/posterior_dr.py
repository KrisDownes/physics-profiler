"""BayesSim-style calibrated posterior Domain Randomization (DR) for MuJoCo / RL pipelines."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
from typing import Sequence

import numpy as np

from physics.diagnostics import PlanarContactDiagnosis


@dataclass(frozen=True)
class ScalarPosterior:
    """Truncated Gaussian posterior over a single physical parameter."""

    mean: float
    std: float
    low: float
    high: float

    def sample(self, rng: np.random.Generator, n: int) -> np.ndarray:
        if self.std <= 0.0:
            return np.full(n, float(np.clip(self.mean, self.low, self.high)), dtype=np.float64)
        raw = rng.normal(self.mean, self.std, size=n)
        return np.clip(raw, self.low, self.high)


@dataclass(frozen=True)
class PhysicsPosteriorDR:
    """Calibrated posterior distribution over MuJoCo contact & fluid parameters."""

    object_name: str
    surface_name: str
    mass_kg: float
    mu_kinetic: ScalarPosterior
    solref_timeconst: ScalarPosterior
    solref_dampratio: ScalarPosterior
    air_density_kg_m3: ScalarPosterior
    n_observations: int
    has_non_coulomb_warning: bool = False

    def sample_envs(self, n: int, *, seed: int = 0) -> list[dict[str, float]]:
        """Draw ``n`` deterministic MuJoCo domain-randomization parameter dictionaries."""
        if n <= 0:
            raise ValueError("n must be strictly positive")
        rng = np.random.default_rng(seed)
        mus = self.mu_kinetic.sample(rng, n)
        tcs = self.solref_timeconst.sample(rng, n)
        drs = self.solref_dampratio.sample(rng, n)
        rhos = self.air_density_kg_m3.sample(rng, n)
        return [
            {
                "mu_kinetic": float(mus[i]),
                "solref_timeconst": float(tcs[i]),
                "solref_dampratio": float(drs[i]),
                "air_density_kg_m3": float(rhos[i]),
            }
            for i in range(n)
        ]

    def to_dict(self) -> dict[str, object]:
        return asdict(self)

    def save_json(self, output_path: str | Path) -> Path:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(self.to_dict(), indent=2) + "\n", encoding="utf-8")
        return out


def fit_planar_posterior_dr(
    diagnoses: Sequence[PlanarContactDiagnosis],
    *,
    object_name: str,
    surface_name: str,
    mass_kg: float,
    min_mu_rel_std: float = 0.04,
    solref_default: tuple[float, float] = (0.004, 1.0),
    air_density_kg_m3: float = 0.0,
) -> PhysicsPosteriorDR:
    """Fuse one or more planar contact diagnoses into a calibrated posterior DR distribution.

    Combines inverse-variance weighted estimates across repeated trials with between-trial
    spread (aleatoric surface variability) and automatically widens uncertainty when any
    trial triggers ``non_coulomb_residual`` (e.g., liquid slosh or uneven surface).
    """
    if len(diagnoses) == 0:
        raise ValueError("At least one PlanarContactDiagnosis is required")
    if mass_kg <= 0.0 or not math.isfinite(mass_kg):
        raise ValueError("mass_kg must be finite and strictly positive")

    mus = np.asarray([d.mu_kinetic for d in diagnoses], dtype=np.float64)
    stds = np.asarray([max(d.mu_kinetic_std, 1e-3) for d in diagnoses], dtype=np.float64)
    inv_vars = 1.0 / (stds * stds)

    mu_mean = float(np.sum(inv_vars * mus) / np.sum(inv_vars))
    within_var = 1.0 / float(np.sum(inv_vars))
    between_var = float(np.var(mus, ddof=1)) if len(mus) > 1 else 0.0
    has_residual = any(d.mode == "non_coulomb_residual" for d in diagnoses)

    # Combine epistemic (within) + aleatoric (between-trial) variance with physical floor
    mu_std = math.sqrt(within_var + between_var)
    mu_std = max(mu_std, min_mu_rel_std * max(mu_mean, 0.05))
    if has_residual:
        mu_std = max(mu_std, 0.25 * max(mu_mean, 0.10))

    mu_lo = max(0.01, mu_mean - 3.0 * mu_std)
    mu_hi = min(2.0, mu_mean + 3.0 * mu_std)

    return PhysicsPosteriorDR(
        object_name=object_name,
        surface_name=surface_name,
        mass_kg=float(mass_kg),
        mu_kinetic=ScalarPosterior(mean=mu_mean, std=mu_std, low=mu_lo, high=mu_hi),
        solref_timeconst=ScalarPosterior(
            mean=float(solref_default[0]), std=0.001, low=0.002, high=0.020
        ),
        solref_dampratio=ScalarPosterior(
            mean=float(solref_default[1]), std=0.05, low=0.02, high=2.0
        ),
        air_density_kg_m3=ScalarPosterior(
            mean=float(air_density_kg_m3),
            std=0.05 * float(air_density_kg_m3),
            low=0.0,
            high=max(2.0, 1.5 * float(air_density_kg_m3)),
        ),
        n_observations=len(diagnoses),
        has_non_coulomb_warning=has_residual,
    )
