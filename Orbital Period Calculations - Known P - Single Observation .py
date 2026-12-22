import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import brentq

import csv
import io
import urllib.parse
import urllib.request
import urllib.error

from pathlib import Path

G = 6.67430e-11  # m^3 kg^-1 s^-2
M_S = 1.989e30  # kg
R_S = 6.9634e8  # m

R_ = 0.8734180 * R_S  # m
M_ = 0.96900000 * M_S  # kg

exoplanet_name = "WASP-36 b"

RESULT_K = 0.069
ERR_K = 0.043

RESULT_INC = 82.27
ERR_INC = 2.96

RESULT_DUR = 0.053
ERR_DUR = 0.029

PRIOR_P = 1.537365595  # Convert seconds to days
ERR_PRIOR_P = 9.4e-08

N = 100000  # Number of samples

R_data = np.array([
    [0.84,0.03],
    [0.8734180, 0.0453186],
])

M_data = np.array([
    [0.89, 0.08],
    [0.96900000, 0.14486300],
])

def fetch_stellar_parameters(exoplanet):
    """Fetch all published host-star mass and radius measurements from the archive."""
    archive_url = "https://exoplanetarchive.ipac.caltech.edu/TAP/sync"

    safe_name = exoplanet.replace("'", "''")
    query = f"""
        SELECT pl_name, hostname, st_mass, st_masserr1, st_masserr2,
               st_rad, st_raderr1, st_raderr2, st_refname
        FROM ps
        WHERE pl_name = '{safe_name}' OR hostname = '{safe_name}'
    """
    params = urllib.parse.urlencode({
        "request": "doQuery",
        "lang": "ADQL",
        "format": "csv",
        "query": " ".join(query.split()),
    })

    request = urllib.request.Request(
        archive_url + "?" + params,
        headers={"User-Agent": "ExoplanetWatchParameterDerivation/1.0"},
    )
    with urllib.request.urlopen(request, timeout=30) as response:
        text = response.read().decode("utf-8")

    mass_data = []
    radius_data = []

    for row in csv.DictReader(io.StringIO(text)):
        mass = parse_archive_number(row.get("st_mass"))
        mass_uncertainties = [
            parse_archive_number(row.get("st_masserr1")),
            parse_archive_number(row.get("st_masserr2")),
        ]
        mass_uncertainty = symmetric_uncertainty(mass_uncertainties)
        if mass is not None and mass_uncertainty is not None:
            mass_data.append([mass, mass_uncertainty])

        radius = parse_archive_number(row.get("st_rad"))
        radius_uncertainties = [
            parse_archive_number(row.get("st_raderr1")),
            parse_archive_number(row.get("st_raderr2")),
        ]
        radius_uncertainty = symmetric_uncertainty(radius_uncertainties)
        if radius is not None and radius_uncertainty is not None:
            radius_data.append([radius, radius_uncertainty])

    mass_data = np.unique(np.asarray(mass_data, dtype=float), axis=0) if mass_data else np.empty((0, 2))
    radius_data = np.unique(np.asarray(radius_data, dtype=float), axis=0) if radius_data else np.empty((0, 2))

    if len(mass_data) == 0 or len(radius_data) == 0:
        raise RuntimeError(
            f"No complete mass/radius measurements with uncertainties found for {exoplanet}"
        )

    return radius_data, mass_data


def parse_archive_number(value):
    if value is None:
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return abs(number) if np.isfinite(number) else None


def symmetric_uncertainty(errors):
    """Convert optional positive/negative archive errors to a symmetric sigma."""
    finite_errors = [error for error in errors if error is not None and error > 0]
    if not finite_errors:
        return None
    if len(finite_errors) == 1:
        return finite_errors[0]
    return np.sqrt(np.mean(np.square(finite_errors)))

try:
    R_data, M_data = fetch_stellar_parameters(exoplanet_name)
    archive_source = "NASA Exoplanet Archive"
except (urllib.error.URLError, TimeoutError, RuntimeError, csv.Error) as exc:
    archive_source = f"offline fallback ({exc})"

def weighted_mean_and_err(data):
    """Returns (weighted_mean, uncertainty) from an Nx2 array of [value, sigma]."""
    if len(data) == 0:
        raise ValueError("Cannot calculate a weighted mean from an empty data array")

    values = data[:, 0]
    sigmas = data[:, 1]
    if np.any(~np.isfinite(values)) or np.any(~np.isfinite(sigmas)) or np.any(sigmas <= 0):
        raise ValueError("Weighted mean requires finite values and positive uncertainties")

    weights = 1.0 / (sigmas**2)
    
    w_mean = np.sum(weights * values) / np.sum(weights)
    w_err = np.sqrt(1.0 / np.sum(weights))
    return w_mean, w_err

M_solar, M_err = weighted_mean_and_err(M_data)
R_solar, R_err = weighted_mean_and_err(R_data)

M_ = M_solar * M_S
R_ = R_solar * R_S

ERR_M = M_err * M_S
ERR_R = R_err * R_S

def period_residual(period_days, k, inc_deg, duration_days, M_, R_):
    inc_rad = np.radians(inc_deg)
    angle = np.pi * duration_days / period_days

    a_over_r_from_transit = (1 + k) / np.sqrt(
        (np.sin(inc_rad) * np.sin(angle))**2
        + np.cos(inc_rad)**2
    )

    period_seconds = period_days * 86400
    a_over_r_from_kepler = (
        (G * M_ * period_seconds**2 / (4 * np.pi**2))**(1 / 3)
        / R_
    )

    return a_over_r_from_transit - a_over_r_from_kepler


def solve_period(k, inc_deg, duration_days, M_, R_):
    # Exclude solutions where the modeled transit lasts at least half an orbit.
    minimum_period = 2 * duration_days
    if minimum_period >= 50:
        return ()

    grid = np.logspace(np.log10(minimum_period), np.log10(50), 400)
    f = period_residual(grid, k, inc_deg, duration_days, M_, R_)

    crossings = np.flatnonzero(f[:-1] * f[1:] <= 0)
    return tuple(
        brentq(
            period_residual,
            grid[index],
            grid[index + 1],
            args=(k, inc_deg, duration_days, M_, R_),
        )
        for index in crossings
    )

k_samples = np.random.normal(RESULT_K, ERR_K, N)
inc_samples = np.random.normal(RESULT_INC, ERR_INC, N)
dur_samples = np.random.normal(RESULT_DUR, ERR_DUR, N)
M_samples = np.random.normal(M_, ERR_M, N)
R_samples = np.random.normal(R_, ERR_R, N)

valid = (
    (k_samples > 0)
    & (inc_samples > 0)
    & (inc_samples < 90)
    & (dur_samples > 0)
    & (M_samples > 0)
    & (R_samples > 0)
)

k_samples = k_samples[valid]
inc_samples = inc_samples[valid]
dur_samples = dur_samples[valid]
M_samples = M_samples[valid]
R_samples = R_samples[valid]


n_valid = len(k_samples)
if n_valid == 0:
    raise ValueError("No valid Monte Carlo samples")

prior_residuals = period_residual(
    PRIOR_P, k_samples, inc_samples, dur_samples, M_samples, R_samples
)
prior_residual_std = np.std(prior_residuals, ddof=1)
# This standardized residual is a compatibility diagnostic, not a formal p-value.
prior_geometry_z = (
    np.mean(prior_residuals) / prior_residual_std
    if np.isfinite(prior_residual_std) and prior_residual_std > 0
    else np.nan
)

roots_by_sample = [
    solve_period(k, inc, duration, mass, radius)
    for k, inc, duration, mass, radius in zip(
        k_samples, inc_samples, dur_samples, M_samples, R_samples
    )
]
good = np.array([bool(roots) for roots in roots_by_sample])
rooted_samples = np.count_nonzero(good)
multiple_root_samples = sum(len(roots) > 1 for roots in roots_by_sample)
if rooted_samples == 0:
    raise RuntimeError(
        "No physical single-transit period roots found; check the transit and stellar inputs"
    )

# Use the literature period only to choose among mathematical root branches.
P_samples = np.array([
    min(roots, key=lambda period: abs(period - PRIOR_P))
    for roots in roots_by_sample
    if roots
])

k_samples   = k_samples[good]
inc_samples = inc_samples[good]
dur_samples = dur_samples[good]
M_samples   = M_samples[good]
R_samples   = R_samples[good]

p16, p50, p84 = np.percentile(P_samples, [16, 50, 84])

RESULT_P = p50
ERR_P = (p84 - p16) / 2

print(
    f"Literature-selected single-transit period: "
    f"{RESULT_P:.6f} ± {ERR_P:.6f} days"
)
print(
    f"Roots found for {rooted_samples} of {n_valid} valid samples; "
    f"{multiple_root_samples} samples had multiple roots."
)
print("The reported uncertainty is conditional on the selected root branch.")

if np.isfinite(prior_geometry_z):
    print(
        "Transit/stellar standardized residual at PRIOR_P "
        f"(diagnostic): {prior_geometry_z:+.3f}"
    )
    if abs(prior_geometry_z) > 3:
        print(
            "WARNING: The literature period is in tension with the sampled "
            "transit and stellar parameters."
        )

a_R_ = ( 1 + k_samples ) * np.sqrt( ( np.sin(np.radians(inc_samples)) * np.sin(np.pi * dur_samples / P_samples) )**2 + ( np.cos(np.radians(inc_samples)) )**2 )**(-1)

p16, p50, p84 = np.percentile(a_R_, [16, 50, 84])

r = (len(P_samples) * np.sum(P_samples * a_R_) - np.sum(P_samples))*(np.sum(a_R_)  ) / ( (len(P_samples) * np.sum(P_samples**2) - (np.sum(P_samples))**2)*(len(P_samples) * np.sum(a_R_**2) - (np.sum(a_R_))**2) )

b = a_R_ * np.cos(np.radians(inc_samples))
b_p16, b_p50, b_p84 = np.percentile(b, [16, 50, 84])

plt.rcParams.update({
    'figure.facecolor': '#f4f6fa',
    'axes.facecolor': 'white',
    'axes.edgecolor': '#d5dce7',
    'axes.labelcolor': '#263449',
    'text.color': '#17243a',
    'xtick.color': '#526176',
    'ytick.color': '#526176',
    'font.size': 10,
})
fig, axes = plt.subplots(1, 2, figsize=(13, 5.8), constrained_layout=True)
fig.suptitle(f'{exoplanet_name} | Transit geometry', fontsize=16, fontweight='bold')

ax = axes[0]
mesh = ax.hist2d(P_samples, a_R_, bins=(180, 180), cmap='magma', cmin=1)
fig.colorbar(mesh[3], ax=ax, label='Sample count', pad=0.02)
ax.set_xlabel('Orbital period (days)')
ax.set_ylabel(r'Normalized semi-major axis, $a/R_\star$')
ax.set_title('Transit + stellar parameters', fontweight='bold', pad=10)
ax.axvline(
    RESULT_P,
    color='#31a6d8',
    linestyle='--',
    linewidth=1.5,
    label='Median, literature-selected branch',
)
ax.grid(True, color='#cbd3df', alpha=0.35, linewidth=0.6)
ax.legend(loc='best', fontsize=8, framealpha=0.9)
ax.text(0.03, 0.97,
        f'Literature-selected branch = {RESULT_P:.6f} ± {ERR_P:.6f} days\n'
        f'Roots for {rooted_samples}/{n_valid} samples; multiple: {multiple_root_samples}\n'
        f'Median $a/R_\\star$ = {p50:.3f} (+{p84-p50:.3f}/−{p50-p16:.3f})\n'
        f'Pearson r = {np.corrcoef(P_samples, a_R_)[0, 1]:.3f}\n'
        f'Median impact parameter $b$ = {b_p50:.3f} (+{b_p84-b_p50:.3f}/−{b_p50-b_p16:.3f})',
        transform=ax.transAxes, va='top', fontsize=8,
        bbox={'boxstyle': 'round,pad=0.4', 'facecolor': 'white', 'edgecolor': '#d5dce7', 'alpha': 0.92})

P_samples = np.random.normal(PRIOR_P, ERR_PRIOR_P, len(P_samples))

a_R_ = ((P_samples * 24 * 3600)**2 * G * M_samples / (4 * np.pi**2))**(1/3) / R_samples
p16, p50, p84 = np.percentile(a_R_, [16, 50, 84])

b = a_R_ * np.cos(np.radians(inc_samples))
b_p16, b_p50, b_p84 = np.percentile(b, [16, 50, 84])

ax = axes[1]
mesh = ax.hist2d(P_samples, a_R_, bins=(180, 180), cmap='magma', cmin=1)
fig.colorbar(mesh[3], ax=ax, label='Sample count', pad=0.02)
ax.set_xlabel('Orbital period (days)')
ax.set_ylabel(r'Normalized semi-major axis, $a/R_\star$')
ax.set_title('External period prior', fontweight='bold', pad=10)
ax.axvline(PRIOR_P, color='#31a6d8', linestyle='--', linewidth=1.5, label='Prior period')
ax.grid(True, color='#cbd3df', alpha=0.35, linewidth=0.6)
ax.legend(loc='best', fontsize=8, framealpha=0.9)
ax.text(0.03, 0.97,
    f'Prior period = {PRIOR_P:.6f} ± {ERR_PRIOR_P:.2g} days\n'
    f'Median $a/R_\\star$ = {p50:.3f} (+{p84-p50:.3f}/−{p50-p16:.3f})\n'
    f'Median impact parameter $b$ = {b_p50:.3f} (+{b_p84-b_p50:.3f}/−{b_p50-b_p16:.3f})',
    transform=ax.transAxes, va='top', fontsize=8,
    bbox={'boxstyle': 'round,pad=0.4', 'facecolor': 'white', 'edgecolor': '#d5dce7', 'alpha': 0.92})

plot_filename = f"{exoplanet_name}_18122026_transit_analysis.png"  # Change this name as desired
downloads_folder = Path.home() / "Downloads"
downloads_folder.mkdir(parents=True, exist_ok=True)

plot_path = downloads_folder / plot_filename
fig.savefig(plot_path, format="png", dpi=300, bbox_inches="tight")
print(f"Plot saved to: {plot_path}")

plt.show()