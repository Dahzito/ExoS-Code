import numpy as np
import matplotlib.pyplot as plt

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

exoplanet_name = "Qatar-1 b"

T0 = 2458589.9260 # BJD_TDB
ERR_T0 = 0.0033   # days

T1 = 2459207.55 # BJD_TDB
ERR_T1 = 0.26   # days

# FOR AT LEAST THREE NIGHT OBSERVATIONS OF THE SAME EXOPLANET
T2 = 2461381.6887 # BJD_TDB
ERR_T2 = 0.0022   # days

T3 = 2457659.8093 # BJD_TDB
ERR_T3 = 0.0041   # days

TRANSIT_TIMES = np.array([T0, T1, T2, T3], dtype=float)
TRANSIT_TIME_ERRORS = np.array([ERR_T0, ERR_T1, ERR_T2, ERR_T3], dtype=float)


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

#--------------------------------------------------------------
RESULT_K_samples = np.array([0.184, 0.15, 0.171, 0.154])
ERR_K_samples = np.array([0.022, 0.16, 0.016, 0.027])

RESULT_K, ERR_K = weighted_mean_and_err_RESUL(RESULT_K_samples, ERR_K_samples)

#--------------------------------------------------------------
RESULT_INC_samples = np.array([84.08, 84.08, 84.27, 84.08])
ERR_INC_samples = np.array([0.16, 0.15, 0.16, 0.15])

RESULT_INC, ERR_INC = weighted_mean_and_err_RESUL(RESULT_INC_samples, ERR_INC_samples)

#--------------------------------------------------------------
RESULT_DUR_samples = np.array([0.0701, 2.5*0.019, 0.0711, 3*0.0124])
ERR_DUR_samples = np.array([0.0043, 2.5*0.030, 0.0035, 3*0.0043])

RESULT_DUR, ERR_DUR = weighted_mean_and_err_RESUL(RESULT_DUR_samples, ERR_DUR_samples)

PRIOR_P = 1.420024443 # Convert seconds to days
ERR_PRIOR_P = 0.000000049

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

if len(TRANSIT_TIMES) < 3 or len(TRANSIT_TIMES) != len(TRANSIT_TIME_ERRORS):
    raise ValueError("At least three transit times with matching uncertainties are required")
if np.any(~np.isfinite(TRANSIT_TIMES)) or np.any(~np.isfinite(TRANSIT_TIME_ERRORS)):
    raise ValueError("Transit times and uncertainties must be finite")
if np.any(TRANSIT_TIME_ERRORS <= 0):
    raise ValueError("Transit-time uncertainties must be positive")

time_order = np.argsort(TRANSIT_TIMES)
transit_times = TRANSIT_TIMES[time_order]
transit_time_errors = TRANSIT_TIME_ERRORS[time_order]
time_gaps = np.diff(transit_times)
short_gap_index = int(np.argmin(time_gaps))
short_gap = time_gaps[short_gap_index]

# Exclude aliases with periods shorter than twice the longest measured transit.
minimum_period = 2 * np.max(RESULT_DUR_samples)
maximum_short_gap_cycles = int(np.floor(short_gap / minimum_period))

if maximum_short_gap_cycles < 1:
    raise ValueError("The closest pair of transit times is inconsistent with the transit durations")

weights = 1 / transit_time_errors**2
alias_candidates = []
for short_gap_cycles in range(1, maximum_short_gap_cycles + 1):
    trial_period = short_gap / short_gap_cycles
    cycle_numbers = np.rint(
        (transit_times - transit_times[0]) / trial_period
    ).astype(int)
    if (
        cycle_numbers[short_gap_index + 1] - cycle_numbers[short_gap_index]
        != short_gap_cycles
        or np.any(np.diff(cycle_numbers) <= 0)
    ):
        continue

    centered_cycles = cycle_numbers - np.average(cycle_numbers, weights=weights)
    design = np.column_stack((np.ones(len(cycle_numbers)), centered_cycles))
    covariance = np.linalg.inv(design.T @ (weights[:, None] * design))
    relative_times = transit_times - transit_times[0]
    epoch_and_period = covariance @ (design.T @ (weights * relative_times))
    fitted_times = design @ epoch_and_period
    timing_chi_squared = np.sum(
        ((relative_times - fitted_times) / transit_time_errors) ** 2
    )
    candidate_period = epoch_and_period[1]
    if candidate_period < minimum_period:
        continue

    residuals = period_residual(
        candidate_period, k_samples, inc_samples, dur_samples, M_samples, R_samples
    )
    residual_std = np.std(residuals, ddof=1)
    if not np.isfinite(residual_std) or residual_std == 0:
        continue

    geometry_z = np.mean(residuals) / residual_std
    # Combine the timing fit with consistency between transit and Keplerian geometry.
    alias_score = timing_chi_squared + geometry_z**2
    alias_candidates.append(
        (
            alias_score,
            timing_chi_squared,
            geometry_z,
            candidate_period,
            np.sqrt(covariance[1, 1]),
            cycle_numbers,
        )
    )

if not alias_candidates:
    raise RuntimeError("No multi-transit period aliases satisfy the timing and geometry constraints")

alias_candidates.sort(key=lambda candidate: candidate[0])
(
    _,
    best_timing_chi_squared,
    best_geometry_z,
    RESULT_P,
    ERR_P,
    RESULT_CYCLE_NUMBERS,
) = alias_candidates[0]
P_samples = np.random.normal(RESULT_P, ERR_P, n_valid)

print(f"Multi-transit period: {RESULT_P:.8f} ± {ERR_P:.8f} days")
print(f"Transit cycle numbers, earliest first: {RESULT_CYCLE_NUMBERS.tolist()}")
print(
    f"Best-alias timing chi-square={best_timing_chi_squared:.3g}, "
    f"geometry z={best_geometry_z:+.3f}"
)

next_alias = next(
    (
        candidate
        for candidate in alias_candidates[1:]
        if not np.array_equal(candidate[5], RESULT_CYCLE_NUMBERS)
    ),
    None,
)
if next_alias is not None:
    score_difference = next_alias[0] - alias_candidates[0][0]
    print(
        f"Next-best distinct alias: {next_alias[3]:.8f} days "
        f"(score difference {score_difference:.3g})"
    )
    if score_difference < 1:
        print(
            "WARNING: The alias ranking is not decisive; multiple cycle "
            "assignments are compatible with these observations."
        )
#--------------------------------------------------------------


a_R_ = ( 1 + k_samples ) * np.sqrt( ( np.sin(np.radians(inc_samples)) * np.sin(np.pi * dur_samples / P_samples) )**2 + ( np.cos(np.radians(inc_samples)) )**2 )**(-1)

p16, p50, p84 = np.percentile(a_R_, [16, 50, 84])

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
ax.axvline(RESULT_P, color='#31a6d8', linestyle='--', linewidth=1.5, label='Median period')
ax.grid(True, color='#cbd3df', alpha=0.35, linewidth=0.6)
ax.legend(loc='best', fontsize=8, framealpha=0.9)
ax.text(0.03, 0.97,
        f'Median period = {RESULT_P:.6f} ± {ERR_P:.6f} days\n'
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

plot_filename = f"{exoplanet_name}_20122026_transit_analysis.png"  # Change this name as desired
downloads_folder = Path.home() / "Downloads"
downloads_folder.mkdir(parents=True, exist_ok=True)

plot_path = downloads_folder / plot_filename
fig.savefig(plot_path, format="png", dpi=300, bbox_inches="tight")
print(f"Plot saved to: {plot_path}")

plt.show()
