"""Fourth-order Yoshida integration and Monte Carlo state uncertainty."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]

G = 6.67430e-11


def _validated_state(
    positions: NDArray[np.floating],
    velocities: NDArray[np.floating],
    masses: NDArray[np.floating],
    dt_seconds: float,
    softening: float,
) -> tuple[FloatArray, FloatArray, FloatArray]:
    positions = np.asarray(positions, dtype=float)
    velocities = np.asarray(velocities, dtype=float)
    masses = np.asarray(masses, dtype=float)

    if positions.ndim < 2 or positions.shape[-1] != 3:
        raise ValueError("positions must have shape (..., bodies, 3)")
    if velocities.shape != positions.shape:
        raise ValueError("velocities must have the same shape as positions")
    if masses.ndim < 1 or masses.shape[-1] != positions.shape[-2]:
        raise ValueError("masses must have shape (..., bodies)")
    try:
        np.broadcast_to(masses, positions.shape[:-1])
    except ValueError as exc:
        raise ValueError("masses are not broadcast-compatible with positions") from exc
    if (
        np.any(~np.isfinite(positions))
        or np.any(~np.isfinite(velocities))
        or np.any(~np.isfinite(masses))
        or np.any(masses <= 0)
    ):
        raise ValueError("state values must be finite and masses must be positive")
    if not np.isfinite(dt_seconds):
        raise ValueError("dt_seconds must be finite")
    if not np.isfinite(softening) or softening < 0:
        raise ValueError("softening must be finite and nonnegative")

    return positions, velocities, masses


def compute_accelerations(
    positions: NDArray[np.floating],
    masses: NDArray[np.floating],
    softening: float = 0.0,
) -> FloatArray:
    """Return Newtonian accelerations for positions shaped (..., bodies, 3)."""
    positions = np.asarray(positions, dtype=float)
    masses = np.asarray(masses, dtype=float)
    if positions.ndim < 2 or positions.shape[-1] != 3:
        raise ValueError("positions must have shape (..., bodies, 3)")
    if masses.ndim < 1 or masses.shape[-1] != positions.shape[-2]:
        raise ValueError("masses must have shape (..., bodies)")
    if np.any(~np.isfinite(positions)) or np.any(~np.isfinite(masses)) or np.any(masses <= 0):
        raise ValueError("positions and positive masses must be finite")
    if not np.isfinite(softening) or softening < 0:
        raise ValueError("softening must be finite and nonnegative")

    displacement = positions[..., np.newaxis, :, :] - positions[..., :, np.newaxis, :]
    distance_squared = np.sum(displacement * displacement, axis=-1) + softening**2
    off_diagonal = ~np.eye(positions.shape[-2], dtype=bool)
    if softening == 0 and np.any((distance_squared == 0) & off_diagonal):
        raise ValueError("distinct bodies at the same position require softening")

    inverse_distance_cubed = np.zeros_like(distance_squared)
    np.divide(
        1.0,
        distance_squared**1.5,
        out=inverse_distance_cubed,
        where=distance_squared > 0,
    )
    broadcast_masses = np.broadcast_to(masses, positions.shape[:-1])
    source_mass = broadcast_masses[..., np.newaxis, :, np.newaxis]
    return G * np.sum(
        displacement * inverse_distance_cubed[..., np.newaxis] * source_mass,
        axis=-2,
    )


def Yoshida4thIntegrator(
    pos: NDArray[np.floating],
    vel: NDArray[np.floating],
    mass: NDArray[np.floating],
    dt_seconds: float,
    softening: float = 0.0,
) -> tuple[FloatArray, FloatArray, FloatArray]:
    """Advance one N-body state by one fourth-order Yoshida step.

    Positions are in metres, velocities in metres per second, masses in
    kilograms, and ``dt_seconds`` in seconds. Leading dimensions are treated
    as independent state samples.
    """
    positions, velocities, masses = _validated_state(
        pos, vel, mass, dt_seconds, softening
    )
    root = 2.0 ** (1.0 / 3.0)
    w1 = 1.0 / (2.0 - root)
    w0 = -root * w1
    drift = (
        0.5 * w1,
        0.5 * (w0 + w1),
        0.5 * (w0 + w1),
        0.5 * w1,
    )
    kick = (w1, w0, w1)

    positions = positions + drift[0] * dt_seconds * velocities
    velocities = velocities + kick[0] * dt_seconds * compute_accelerations(
        positions, masses, softening
    )
    positions = positions + drift[1] * dt_seconds * velocities
    velocities = velocities + kick[1] * dt_seconds * compute_accelerations(
        positions, masses, softening
    )
    positions = positions + drift[2] * dt_seconds * velocities
    velocities = velocities + kick[2] * dt_seconds * compute_accelerations(
        positions, masses, softening
    )
    positions = positions + drift[3] * dt_seconds * velocities
    accelerations = compute_accelerations(positions, masses, softening)
    return positions, velocities, accelerations


def _error_bounds(
    mean: FloatArray,
    uncertainty: NDArray[np.floating] | None,
    name: str,
) -> tuple[FloatArray, FloatArray]:
    if uncertainty is None:
        upper = lower = np.zeros_like(mean)
    else:
        errors = np.asarray(uncertainty, dtype=float)
        if errors.shape == mean.shape:
            upper = lower = errors
        elif errors.shape == (2, *mean.shape):
            upper, lower = errors[0], errors[1]
        else:
            try:
                upper = lower = np.broadcast_to(errors, mean.shape)
            except ValueError as exc:
                raise ValueError(
                    f"{name} uncertainty must match {name} or have "
                    f"shape (2, *{name}.shape)"
                ) from exc
    if np.any(~np.isfinite(upper)) or np.any(~np.isfinite(lower)):
        raise ValueError(f"{name} uncertainties must be finite")
    if np.any(upper < 0) or np.any(lower < 0):
        raise ValueError(f"{name} uncertainties must be nonnegative")
    return upper, lower


def _sample_values(
    rng: np.random.Generator,
    mean: FloatArray,
    upper: FloatArray,
    lower: FloatArray,
    sample_count: int,
) -> FloatArray:
    standard_normal = rng.standard_normal((sample_count, *mean.shape))
    scale = np.where(standard_normal >= 0, upper, lower)
    return mean + standard_normal * scale


def _sample_positive_values(
    rng: np.random.Generator,
    mean: FloatArray,
    upper: FloatArray,
    lower: FloatArray,
    sample_count: int,
) -> FloatArray:
    samples = _sample_values(rng, mean, upper, lower, sample_count)
    invalid = samples <= 0
    attempts = 0
    while np.any(invalid) and attempts < 100:
        replacements = _sample_values(rng, mean, upper, lower, sample_count)
        samples[invalid] = replacements[invalid]
        invalid = samples <= 0
        attempts += 1
    if np.any(invalid):
        raise ValueError(
            "mass uncertainties cannot produce positive samples reliably; "
            "reduce the lower mass uncertainty"
        )
    return samples


def _percentile_summary(samples: FloatArray) -> tuple[FloatArray, FloatArray]:
    lower, median, upper = np.percentile(samples, (16, 50, 84), axis=0)
    return median, np.stack((upper - median, median - lower))


class YoshidaEnsemble:
    """Keep Monte Carlo trajectories together across successive integration steps."""

    def __init__(
        self,
        pos: NDArray[np.floating],
        vel: NDArray[np.floating],
        mass: NDArray[np.floating],
        *,
        pos_err: NDArray[np.floating] | None = None,
        vel_err: NDArray[np.floating] | None = None,
        mass_err: NDArray[np.floating] | float | None = None,
        samples: int = 10_000,
        rng: np.random.Generator | None = None,
        softening: float = 0.0,
    ) -> None:
        """Draw initial states; asymmetric errors are ordered (upper, lower)."""
        positions, velocities, masses = _validated_state(
            pos, vel, mass, 0.0, softening
        )
        if positions.ndim != 2:
            raise ValueError("Monte Carlo propagation expects one state shaped (bodies, 3)")
        if not isinstance(samples, int) or samples < 2:
            raise ValueError("samples must be an integer of at least 2")

        position_upper, position_lower = _error_bounds(
            positions, pos_err, "position"
        )
        velocity_upper, velocity_lower = _error_bounds(
            velocities, vel_err, "velocity"
        )
        mass_upper, mass_lower = _error_bounds(masses, mass_err, "mass")

        has_uncertainty = (
            np.any(mass_upper)
            or np.any(mass_lower)
            or np.any(position_upper)
            or np.any(position_lower)
            or np.any(velocity_upper)
            or np.any(velocity_lower)
        )
        sample_count = samples if has_uncertainty else 1
        generator = np.random.default_rng() if rng is None else rng
        self.positions = _sample_values(
            generator, positions, position_upper, position_lower, sample_count
        )
        self.velocities = _sample_values(
            generator, velocities, velocity_upper, velocity_lower, sample_count
        )
        self.masses = _sample_positive_values(
            generator, masses, mass_upper, mass_lower, sample_count
        )

        self._mean_masses = masses.copy()
        self.softening = softening
        self.accelerations = compute_accelerations(
            self.positions, self.masses, self.softening
        )

    @classmethod
    def from_samples(
        cls,
        positions: NDArray[np.floating],
        velocities: NDArray[np.floating],
        masses: NDArray[np.floating],
        *,
        softening: float = 0.0,
    ) -> YoshidaEnsemble:
        """Create an ensemble from already-correlated Monte Carlo states."""
        positions, velocities, masses = _validated_state(
            positions, velocities, masses, 0.0, softening
        )
        if positions.ndim != 3 or positions.shape[0] < 2:
            raise ValueError("sample arrays must have shape (samples, bodies, 3)")

        ensemble = cls.__new__(cls)
        ensemble.positions = positions.copy()
        ensemble.velocities = velocities.copy()
        ensemble.masses = masses.copy()
        ensemble._mean_masses = np.mean(masses, axis=0)
        ensemble.softening = softening
        ensemble.accelerations = compute_accelerations(
            ensemble.positions, ensemble.masses, softening
        )
        return ensemble

    def rescale_masses(self, masses: NDArray[np.floating]) -> None:
        """Apply deterministic mass changes while preserving sampled relative errors."""
        masses = np.asarray(masses, dtype=float)
        if masses.shape != self._mean_masses.shape or np.any(~np.isfinite(masses)) or np.any(masses <= 0):
            raise ValueError("masses must match the ensemble shape and remain positive")
        self.masses *= (masses / self._mean_masses)[np.newaxis, :]
        self._mean_masses = masses.copy()

    def set_mass_samples(self, masses: NDArray[np.floating]) -> None:
        masses = np.asarray(masses, dtype=float)
        if (
            masses.shape != self.masses.shape
            or np.any(~np.isfinite(masses))
            or np.any(masses <= 0)
        ):
            raise ValueError("mass samples must match the ensemble shape and be positive")
        self.masses = masses.copy()
        self._mean_masses = np.mean(masses, axis=0)

    def advance(
        self, dt_seconds: float
    ) -> tuple[FloatArray, FloatArray, FloatArray, FloatArray, FloatArray, FloatArray]:
        self.positions, self.velocities, self.accelerations = Yoshida4thIntegrator(
            self.positions,
            self.velocities,
            self.masses,
            dt_seconds,
            self.softening,
        )
        position, position_err = _percentile_summary(self.positions)
        velocity, velocity_err = _percentile_summary(self.velocities)
        acceleration, acceleration_err = _percentile_summary(self.accelerations)
        return (
            position,
            velocity,
            acceleration,
            position_err,
            velocity_err,
            acceleration_err,
        )


def propagate_yoshida_uncertainty(
    pos: NDArray[np.floating],
    vel: NDArray[np.floating],
    mass: NDArray[np.floating],
    dt_seconds: float,
    *,
    pos_err: NDArray[np.floating] | None = None,
    vel_err: NDArray[np.floating] | None = None,
    mass_err: NDArray[np.floating] | float | None = None,
    samples: int = 10_000,
    rng: np.random.Generator | None = None,
    softening: float = 0.0,
) -> tuple[FloatArray, FloatArray, FloatArray, FloatArray, FloatArray, FloatArray]:
    """Propagate one step and summarize its 16th/50th/84th percentiles.

    Uncertainties may be symmetric or shaped ``(2, *value.shape)`` with
    upper errors first and lower errors second.
    """
    ensemble = YoshidaEnsemble(
        pos,
        vel,
        mass,
        pos_err=pos_err,
        vel_err=vel_err,
        mass_err=mass_err,
        samples=samples,
        rng=rng,
        softening=softening,
    )
    return ensemble.advance(dt_seconds)
