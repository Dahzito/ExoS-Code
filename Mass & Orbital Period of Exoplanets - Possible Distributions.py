import numpy as np
import matplotlib.pyplot as plt
from scipy.ndimage import gaussian_filter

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

result_NSA = np.array([3.112, 3.06, 3.03, 2.93, 3.07]) # Measurements of the Normalised Semi-major Axis (a/R*)
rerr_NSA = np.array([0.080, 0.11, 0.12, 0.13, 0.13])   # Errors from such measurements 

k = np.array([0.1177, 0.138, 0.1141, 0.105, 0.102])
err_k = np.array([0.0073, 0.018, 0.0087, 0.011, 0.013])

exoplanet_name = "WASP-12 b"

# https://ned.ipac.caltech.edu/level5/Leo/Stats4_5.html
# SOURCES

def weighted_mean_and_err_RESUL(data, err):
    """Returns (weighted_mean, uncertainty) from an Nx2 array of [value, sigma]."""
    if len(data) == 0 or len(err) == 0:
        print("Cannot calculate a weighted mean from an empty data array")

    values = data
    sigmas = err
    if np.any(~np.isfinite(values)) or np.any(~np.isfinite(sigmas)) or np.any(sigmas <= 0):
        raise ValueError("Weighted mean requires finite values and positive uncertainties")

    weights = 1.0 / (sigmas**2)
    
    w_mean = np.sum(weights * values) / np.sum(weights)
    w_err = np.sqrt(1.0 / np.sum(weights))
    return w_mean, w_err

NSA, ERR_NSA = weighted_mean_and_err_RESUL(result_NSA, rerr_NSA)
RESULT_k, ERR_k = weighted_mean_and_err_RESUL(k, err_k)

N = 100000  # Number of samples

R_data = np.array([
    [0.84, 0.03],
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

rng = np.random.default_rng()
NSA_samples = rng.normal(NSA, ERR_NSA, N)
M__samples = rng.normal(M_, ERR_M, N)
R__samples = rng.normal(R_, ERR_R, N)
k_samples = rng.normal(RESULT_k, ERR_k, N)
rho_p_samples = rng.uniform(0.1, 6.0, N)

valid = (
    (NSA_samples > 0)
    & (M__samples > 0)
    & (R__samples > 0)
    & (k_samples > 0)
)
NSA_samples = NSA_samples[valid]
M__samples = M__samples[valid]
R__samples = R__samples[valid]
k_samples = k_samples[valid]
rho_p_samples = rho_p_samples[valid]
if len(NSA_samples) == 0:
    raise ValueError("No valid samples for the mass and period distributions")

P_samples = (
    2 * np.pi * np.sqrt((NSA_samples * R__samples) ** 3 / (G * M__samples))
) / 86400
p16, p50, p84 = np.percentile(P_samples, [16, 50, 84])
P = p50
ERR_P = (p84 - p16) / 2

planet_radius_samples = k_samples * R__samples
M_p_samples = (
    (4 / 3)
    * np.pi
    * (rho_p_samples * 1000)
    * planet_radius_samples**3
)
M_J = 1.89813e27  # kg
M_p_jupiter = M_p_samples / M_J
mass_p16, mass_p50, mass_p84 = np.percentile(M_p_jupiter, [16, 50, 84])
rho_p16, rho_p50, rho_p84 = np.percentile(rho_p_samples, [16, 50, 84])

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
fig.suptitle(f'{exoplanet_name} | Mass and Period Distributions', fontsize=16, fontweight='bold')

ax = axes[0]

ylim_max = np.max(M_p_jupiter)
ylim_min = np.min(M_p_jupiter)

mesh = ax.hist2d(rho_p_samples, M_p_jupiter, bins=(180, 180), cmap='magma', cmin=1)
fig.colorbar(mesh[3], ax=ax, label='Sample count', pad=0.02)
ax.set_facecolor("#000000")
ax.set_xlabel(r'Assumed planetary density, $\rho_p$ (g cm$^{-3}$)')
ax.set_ylabel(r'Planetary mass, $M_p$ ($M_{\rm Jup}$)')
ax.set_title(f'{exoplanet_name}: Mass Possibilities', fontweight='bold', pad=10)
ax.set_xlim(0.1, 6.0)
ax.set_ylim(ylim_min, ylim_max)
ax.tick_params(colors='#263449')
ax.xaxis.label.set_color('#263449')
ax.yaxis.label.set_color('#263449')
ax.title.set_color('#263449')
ax.set_axisbelow(True)
ax.text(0.03, 0.97,
        f'Mass = [{ylim_min:.3f} ; {ylim_max:.3f}] $M_{{\\rm Jup}}$\n'
        f'Density sampled uniformly from 0.1 to 6.0 g cm$^{{-3}}$\n'
        f'Pearson r = {np.corrcoef(rho_p_samples, M_p_samples)[0, 1]:.3f}',
        transform=ax.transAxes, va='top', fontsize=8,
        bbox={'boxstyle': 'round,pad=0.4', 'facecolor': 'white', 'edgecolor': '#d5dce7', 'alpha': 0.92})

ax = axes[1]
mesh = ax.hist2d(NSA_samples, P_samples, bins=(180, 180), cmap='magma', cmin=1)
fig.colorbar(mesh[3], ax=ax, label='Sample count', pad=0.02)
ax.set_ylabel('Orbital period (days)')
ax.set_xlabel(r'Normalized semi-major axis, $a/R_\star$')
ax.set_title('Estimate of Orbital Period', fontweight='bold', pad=10)
ax.axvline(NSA, color='#31a6d8', linestyle='--', linewidth=1.5, label='Mean $a/R*$')
ax.axhline(P, color='#ed8b2f', linestyle='--', linewidth=1.5, label='Estimated Period, $P$')
ax.grid(True, color='#cbd3df', alpha=0.35, linewidth=0.6)
ax.legend(loc='best', fontsize=8, framealpha=0.9)
ax.text(0.03, 0.97,
    f'Median Period, $P$ = {P:.6f} ± {ERR_P:.2g} days\n'
    f'Median $a/R_\\star$ = {NSA:.3f} ± {ERR_NSA:.3f}\n',
    transform=ax.transAxes, va='top', fontsize=8,
    bbox={'boxstyle': 'round,pad=0.4', 'facecolor': 'white', 'edgecolor': '#d5dce7', 'alpha': 0.92})

plot_filename = f"{exoplanet_name}_Mass_Period_Distributions.png"  # Change this name as desired
downloads_folder = Path.home() / "Downloads"
downloads_folder.mkdir(parents=True, exist_ok=True)

plot_path = downloads_folder / plot_filename
fig.savefig(plot_path, format="png", dpi=300, bbox_inches="tight")
print(f"Plot saved to: {plot_path}")

plt.show()
