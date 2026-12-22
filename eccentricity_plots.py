"""Run one Monte Carlo ensemble per eccentricity and plot a 3x3 figure."""

import numpy as np
import matplotlib.pyplot as plt

from yoshida_integrator import Yoshida4thIntegrator

G = 6.67430e-11
SIGMA_SB = 5.67037e-8
AU = 1.49597871e11
DAY = 86400.0


def _draw(rng, value, err_up, err_low, n, low=-np.inf, high=np.inf):
    """Split-normal samples; values outside (low, high) are redrawn."""
    def sample(count):
        z = rng.standard_normal(count)
        return value + z * np.where(z >= 0, err_up, err_low)

    out = sample(n)
    bad = (out <= low) | (out > high)
    while bad.any():
        out[bad] = sample(bad.sum())
        bad = (out <= low) | (out > high)
    return out


def _sample_parameters(star, planet, weighted_mean_and_err, m_jupiter, n, rng):
    nsa, nsa_err = weighted_mean_and_err(planet["NSA"])
    best, m_min, m_max = planet["mass"]

    # Luminosity is log-normal, matching draw_positive_samples in the main code
    lum, lum_err = star.lum
    log_var = np.log1p((lum_err / lum) ** 2)

    return {
        "star_mass": _draw(rng, star.mass[0], star.mass[1], star.mass[1], n, low=0),
        "star_radius": _draw(rng, star.radii[0], star.radii[1], star.radii[1], n, low=0),
        "lum": rng.lognormal(np.log(lum) - 0.5 * log_var, np.sqrt(log_var), n),
        "mass": _draw(rng, best, m_max - best, best - m_min, n, low=0) * m_jupiter,
        "nsa": _draw(rng, nsa, nsa_err, nsa_err, n, low=1),
        "albedo": _draw(rng, planet["albedo"], planet["albedo_err"],
                        planet["albedo_err"], n, low=-1e-12, high=1),
        "gh": _draw(rng, planet["gh"], planet["gh_err"],
                    planet["gh_err"], n, low=-1e-12),
        "emissivity": _draw(rng, planet["emissivity"], planet["emissivity_err"],
                            planet["emissivity_err"], n, low=0, high=1),
        # Drawn last, so the samples above stay the same
        "k": _draw(rng, *_with_errors(weighted_mean_and_err(planet["k"])), n, low=0),
    }


def _with_errors(mean_err):
    mean, err = mean_err
    return mean, err, err


def _simulate(p, ecc, days, dt_days):
    """Integrate all samples together, starting at periapsis."""
    n = p["mass"].size
    masses = np.column_stack((p["star_mass"], p["mass"]))
    total = masses.sum(axis=1)
    r_peri = p["nsa"] * p["star_radius"] * (1 - ecc)
    v_peri = np.sqrt(G * total * (1 + ecc) / r_peri)

    # Centre-of-mass frame, so the system does not drift
    share = np.column_stack((-p["mass"] / total, p["star_mass"] / total))
    pos = np.zeros((n, 2, 3))
    vel = np.zeros((n, 2, 3))
    pos[:, :, 0] = share * r_peri[:, None]
    vel[:, :, 1] = share * v_peri[:, None]

    steps = int(round(days / dt_days))
    times = np.arange(steps + 1) * dt_days
    # rows: distance, speed, temperature; then min, median, max
    stats = np.zeros((3, 3, steps + 1))

    for step in range(steps + 1):
        if step:
            pos, vel, _ = Yoshida4thIntegrator(pos, vel, masses, dt_days * DAY)
        dist = np.linalg.norm(pos[:, 1] - pos[:, 0], axis=1)
        speed = np.linalg.norm(vel[:, 1] - vel[:, 0], axis=1)
        flux = p["lum"] / (4 * np.pi * dist**2)
        temp = (flux * (1 - p["albedo"]) * (1 + p["gh"])
                / (4 * SIGMA_SB * p["emissivity"])) ** 0.25
        for row, values in enumerate((dist / AU, speed / 1000, temp)):
            stats[row, :, step] = (values.min(), np.median(values), values.max())

    return times, stats


def plot_eccentricity_grid(name, star, planet, weighted_mean_and_err, m_jupiter,
                           days=10.0, dt_days=0.01, n_samples=20_000, seed=42):
    # The same samples are used in every column, so only eccentricity changes
    rng = np.random.default_rng(seed)
    p = _sample_parameters(star, planet, weighted_mean_and_err, m_jupiter,
                           n_samples, rng)

    fig, axes = plt.subplots(3, 3, figsize=(18, 10), sharex=True, sharey="row")
    labels = ("Distance to star (AU)", "Orbital speed (km/s)",
              "Effective temperature (K)")

    for col, ecc in enumerate(planet["ecc"]):
        print(f"Simulating ecc = {ecc:.5f} ({n_samples} samples)...")
        times, stats = _simulate(p, ecc, days, dt_days)
        axes[0, col].set_title(f"ecc = {ecc:.5f}")
        for row in range(3):
            lower, median, upper = stats[row]
            ax = axes[row, col]
            ax.fill_between(times, lower, upper, alpha=0.2, color="C0",
                            label="Minimum-maximum")
            ax.plot(times, lower, "--", lw=0.8, color="C0")
            ax.plot(times, upper, "--", lw=0.8, color="C0")
            ax.plot(times, median, color="C1", label="50th percentile")
            ax.grid(True, ls=":", alpha=0.6)
        axes[2, col].set_xlabel("Time (days)")

    for row, label in enumerate(labels):
        axes[row, 0].set_ylabel(label)

    fig.suptitle(f"{name}: {n_samples:,} simulations per column, "
                 "starting at periapsis", fontweight="bold")
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="upper right")
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    return fig


def print_derived_quantities(name, star, planet, weighted_mean_and_err, m_jupiter,
                             r_jupiter, n_samples=20_000, seed=42):
    """Monte Carlo propagation: median and 16th/84th percentile errors."""
    rng = np.random.default_rng(seed)
    p = _sample_parameters(star, planet, weighted_mean_and_err, m_jupiter,
                           n_samples, rng)

    def show(label, values, unit):
        low, med, high = np.percentile(values, (16, 50, 84))
        print(f"{label:<28}: {med:.5g}  +{high - med:.3g} / -{med - low:.3g}  {unit}")

    radius = p["k"] * p["star_radius"]
    a = p["nsa"] * p["star_radius"]
    total = p["star_mass"] + p["mass"]

    print(f"\n=== {name}: properties independent of eccentricity ===")
    show("Planet radius", radius / r_jupiter, "R_Jup")
    show("Planet mass", p["mass"] / m_jupiter, "M_Jup")
    show("Surface gravity", G * p["mass"] / radius**2, "m/s^2")
    show("Mean density", p["mass"] / (4 / 3 * np.pi * radius**3), "kg/m^3")
    show("Semi-major axis", a / AU, "AU")
    show("Orbital period", 2 * np.pi * np.sqrt(a**3 / (G * total)) / DAY, "days")

    for ecc in planet["ecc"]:
        print(f"\n=== ecc = {ecc:.5f} ===")
        for point, sign in (("periapsis", -1), ("apoapsis", 1)):
            dist = a * (1 + sign * ecc)
            speed = np.sqrt(G * total / a * (1 - sign * ecc) / (1 + sign * ecc))
            flux = p["lum"] / (4 * np.pi * dist**2)
            temp = (flux * (1 - p["albedo"]) * (1 + p["gh"])
                    / (4 * SIGMA_SB * p["emissivity"])) ** 0.25
            print(f"-- {point}")
            show("Distance", dist / AU, "AU")
            show("Orbital speed", speed / 1000, "km/s")
            show("Stellar flux", flux, "W/m^2")
            show("Effective temperature", temp, "K")
            show("Peak emission wavelength", 2.89777e-3 / temp * 1e6, "um")
            show("Gravitational force", G * p["star_mass"] * p["mass"] / dist**2, "N")
