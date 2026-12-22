import builtins
from math import*
from sys import*
from os import*
import os
import numpy as np
import matplotlib.pyplot as plt
from pprint import pprint
import time

import numpy.random as rng

import csv
import urllib.error

from yoshida_integrator import (
    compute_accelerations as gravitational_accelerations,
    propagate_yoshida_uncertainty,
)
from eccentricity_plots import plot_eccentricity_grid, print_derived_quantities


from StellarParametersFetching import fetch_stellar_parameters

Name_sys:str = "WASP-12 b"          # Name of the System that is going to be simulated, going to be shown on the program and window of the same.

                                    # The name of the system (preferably to be the name of one of the exoplanets in the system) 
                                    # will also be used to fetch data from the NASA Exoplanet Archive
                                    # to get values like mass, radius, temperature, and their respective uncertainties.

δt:float = 0.1         # Timestep
δt_default:float = 0.5 # default timestep for normal conditions
Δt:float = 50 #days    # Time duration of the whole simulation

t:float = 0 #days      # Current time of the simulation

eps = 0.0001     # Gravitational Softening factor

force_temp:float = 0 # Temporary variable for storing gravitational force

G = 6.67430 * 10**-11 #Gravitational constant
σ = 5.67037 * 10**-8  #Stefan-Boltzmann constant
b = 2.89777 * 10**-3 #Wien's displacement constant

M_Sun = 1.989e30   # Mass of Sun in kg
R_Sun = 6.96e8     # Radius of Sun in meters
L_Sun = 3.828e26   # Luminosity of Sun in watts

M_Jupiter = 1.898e27 # Mass of Jupiter in kg
R_Jupiter = 6.9911e7 # Radius of Jupiter in meters

au = 1.49597871e11 # Astronomical Unit in meters

_t = 24*3600 #Conversion factor from days to seconds

N = 10000  # Number of samples for each calculation that takes into account uncertainties

Radius_data = Mass_data = Temp_data = Lum_data = 0 # Stellar Parameters that will be fetched from the NASA Exoplanet Archive
Stellar_R = Stellar_M = Stellar_Teff = Stellar_Lum = np.zeros(2) # Weighted average of the Stellar Parameters fetched before

def weighted_mean_and_err(data):
    """Returns (weighted_mean, uncertainty) from an Nx2 array of [value, sigma]."""
    arr = np.asarray(data, dtype=float)
    if arr.ndim != 2 or arr.shape[1] != 2 or arr.shape[0] == 0:
        raise ValueError("Expected a non-empty (N, 2) array of [value, sigma]")

    values = arr[:, 0]
    sigmas = arr[:, 1]
    if np.any(~np.isfinite(values)) or np.any(~np.isfinite(sigmas)) or np.any(sigmas <= 0):
        raise ValueError("Weighted mean requires finite values and positive uncertainties")

    weights = 1.0 / (sigmas**2)
    w_mean = np.sum(weights * values) / np.sum(weights)
    w_err = np.sqrt(1.0 / np.sum(weights))
    return float(w_mean), float(w_err)

def median_and_symerr(samples):
    median = np.nanpercentile(samples, 50)
    
    err = (np.nanpercentile(samples, 84) - np.nanpercentile(samples, 16)) / 2

    return median, err

def median_and_asymerr(samples):
    median = np.nanpercentile(samples, 50)
    
    upper_err = np.nanpercentile(samples, 84) - np.nanpercentile(samples, 50)
    lower_err = np.nanpercentile(samples, 50) - np.nanpercentile(samples, 16)

    return median, upper_err, lower_err

def draw_positive_samples(mean, error, count):
    """Draw positive log-normal samples matching a mean and standard deviation."""
    if not np.isfinite(mean) or mean < 0 or not np.isfinite(error) or error < 0:
        raise ValueError("positive samples require a nonnegative mean and error")
    if mean == 0 and error == 0:
        return np.zeros(count, dtype=float)
    if mean == 0:
        raise ValueError("a zero mean cannot have a positive-sample error")
    if error == 0:
        return np.full(count, mean, dtype=float)

    log_variance = np.log1p((error / mean) ** 2)
    return rng.lognormal(
        np.log(mean) - 0.5 * log_variance,
        np.sqrt(log_variance),
        count,
    )

def _is_weighted_table(val):
    if val is None or isinstance(val, (int, float, np.number)):
        return False
    arr = np.asarray(val, dtype=float)
    return arr.ndim == 2 and arr.shape[1] == 2 and arr.shape[0] > 0

try:
    Radius_data, Mass_data, Temp_data, Lum_data = fetch_stellar_parameters(Name_sys)
    archive_source = "NASA Exoplanet Archive"
except (urllib.error.URLError, TimeoutError, RuntimeError, csv.Error) as exc:
    archive_source = f"offline fallback ({exc})"

Stellar_R = np.array(weighted_mean_and_err(Radius_data))*R_Sun
Stellar_M = np.array(weighted_mean_and_err(Mass_data))*M_Sun
Stellar_Teff = np.array(weighted_mean_and_err(Temp_data))
Stellar_Lum = np.array(weighted_mean_and_err(Lum_data))

planet_parameters = [
    {
        "name": "WASP-12 b",
        "mass": [1.160, 0.379, 45.552], # MASS values of the exoplanet, on the form of [Guessed_best_estimate , Min_value , Max_value] 
                                        # Min_value and Max_value will be treated as measurement errors.
        "ecc": [0.0, 0.0250, 0.0500],
        "NSA": np.array([
            [3.112, 0.080],
            [3.06, 0.11],
            [3.03, 0.12],
            [2.93, 0.13],
            [3.07, 0.13],
        ]),
        "k": np.array([
            [0.1177, 0.0073],
            [0.138, 0.018],
            [0.1141, 0.0087],
            [0.105, 0.011],
            [0.102, 0.013],
        ]),
        "albedo": 0.31,
        "gh": 0.2,
        "emissivity": 0.9,

        "albedo_err": 0.05,       # PLACEHOLDER
        "gh_err": 0.05,           # PLACEHOLDER
        "emissivity_err": 0.05,   # PLACEHOLDER
    },
]

class Body:
        def __init__(self,
                     name, 
                     radii,
                     mass, 

                     cord,
                     ecc, 
                     NSA, 
                     k, 
                      
                     temperature,
                     albedo, 
                     temp_threshold,
                     lum, 

                     type,
                     gh=0, 
                     emissivity=0.9,
                     mass_err=0.0):

            samples = {}

            #Orbital Properties
            self.ecc = np.array(ecc)
            if isinstance(NSA, (np.ndarray, list)) and len(NSA) > 0:
                self.NSA = weighted_mean_and_err(NSA) if _is_weighted_table(NSA) else np.asarray(NSA, dtype=float)
            else:
                self.NSA = NSA  # Keeps 0 or None for stars

            if isinstance(k, (np.ndarray, list)) and len(k) > 0:
                self.k = weighted_mean_and_err(k) if _is_weighted_table(k) else np.asarray(k, dtype=float)
            else:
                self.k = k 

            #Dynamic Properties
            self.acceleration = [0, 0, 0]           # List as [acc_x, acc_y, acc_z]
            self.acceleration_err = np.zeros((2, 3))

            self.velocity = [0, 0, 0]       # List as [vel_x, vel_y, vel_z]
            self.velocity_err = np.zeros((2, 3))

            self.coordinates = np.asarray(cord, dtype=float)
            self.coordinates_err = np.zeros((2, 3))
            self.distance_err = [0, 0]      # Error on Distance, presented as [Upper_err, Lower_err]

            self.prev_acceleration = [0, 0, 0]      # Store previous acceleration for velocity Verlet
            self.prev_acceleration_err = np.zeros((2, 3))

            self.force = self.force_err = 0

            #Physical Properties 
            self.name = name

            self.radii = np.asarray(radii, dtype=float)
            self.mass = np.asarray(mass, dtype=float)

            self.temperature = np.asarray(temperature, dtype=float) # In Kelvin [temperature, Symetric_err]
            self.temp_threshold = temp_threshold  # Arbitrary threshold for temperature-based effects (e.g., radiation pressure)

            samples["masses"] = rng.normal(self.mass[0], self.mass[1], N)
            samples["radius"] = rng.normal(self.radii[0], self.radii[1], N)
            samples["temperature"] = rng.normal(self.temperature[0], self.temperature[1], N)
            samples["gravity"] = G * samples["masses"] / samples["radius"]**2

            self.gravity = median_and_asymerr(samples["gravity"])
            
            self.lum = lum

            self.albedo = albedo  # Albedo for energy absorption calculations
            self.flux = np.zeros(3)         # Flux received from other bodies (for energy balance calculations)

            #Other properties
            self.type = type
            # Type of body (e.g., "Main Sequence Star", "Planet", "Asteroid")
            # Star Tupes: SuperGiant, Main Sequence, Red Giant, Red Dwarf, White Dwarf, Neutron Star, Black Hole (for visualization purposes only, no relativistic effects)

            self.status = "Stable"  # Status can be "Stable", "Torn Apart", for Roche's limit effects

            self.wavelength = [0 , 0] #Wavelength of the radiation emitted by the body, using Wien's Law

            self.gh = gh   # Greenhouse effect factor for planets, where 0 means no greenhouse effect. 
                           # This is a simplified model and does not account for atmospheric composition or other factors that influence greenhouse effects.
            self.emissivity = emissivity  # Surface emissivity for thermal radiation calculations of planets.

            self.heat_capacity = 1000 * self.mass[0]  # Simplified heat capacity proportional to mass (J/K), for temperature change calculations
            self.heat_capacity_err = 1000 * self.mass[1]

bodies = []

print(f"#----------------------| {str.split(Name_sys, " ")[0]} Stellar Parameters |----------------------#\n\n")
print(f"Stellar Radius: {Stellar_R[0]} +/- {Stellar_R[1]} $R_sun$")
print(f"Stellar Mass: {Stellar_M[0]} +/- {Stellar_M[1]} $M_sun$")
print(f"Stellar Temperature: {Stellar_Teff[0]} +/- {Stellar_Teff[1]} Kelvin")
print(f"Stellar Luminosity: {Stellar_Lum[0]} +/- {Stellar_Lum[1]} $log_{10}(L/L_sun)$\n")

luminosity_log_sigma = log(10) * Stellar_Lum[1]
stellar_luminosity_median = 10**Stellar_Lum[0] * L_Sun
stellar_luminosity_mean = (
    stellar_luminosity_median * exp(0.5 * luminosity_log_sigma**2)
)
stellar_luminosity_err = (
    stellar_luminosity_mean * sqrt(expm1(luminosity_log_sigma**2))
)

bodies.append(
    Body(Name_sys.split(" ")[0],                        # Name
        Stellar_R,                                      # RADIUS
        [Stellar_M[0], Stellar_M[1], Stellar_M[1]],     # MASS [kg, upper error, lower error]

        [0, 0, 0],        # Coordinates
        0,                # Eccentricity 
        0,                # a/R*    
        0,                # Rp/R*   
        
        Stellar_Teff,                               # Temperature
        0.0,                                        # Albedo
        0,                                          # Temperature Threshold
        [stellar_luminosity_mean, stellar_luminosity_err],  # Luminosity [W, sigma]

        "Star",                        # Type
        0,                             # Greenhouse Effect
        1                              # Emissivity
        ))
# THE FIRST BODY APPENDED HERE IS ALWAYS GOING TO BE CONSIDERED AS THE HOST STAR OF THE EXOPLANETARY SYSTEM IN QUESTION

plot_eccentricity_grid(Name_sys, bodies[0], planet_parameters[0],
                       weighted_mean_and_err, M_Jupiter,
                       days=10, n_samples=20_000)

planet = planet_parameters[0]
k_mean, k_err = weighted_mean_and_err(planet["k"])
nsa_mean, nsa_err = weighted_mean_and_err(planet["NSA"])

planet_mass_estimate, planet_mass_min, planet_mass_max = planet["mass"]
if not planet_mass_min <= planet_mass_estimate <= planet_mass_max:
    raise ValueError("Planet mass must be specified as estimate, minimum, maximum")
planet_mass = np.array(
    [
        planet_mass_estimate,
        planet_mass_max - planet_mass_estimate,
        planet_mass_estimate - planet_mass_min,
    ],
    dtype=float,
) * M_Jupiter

# Rp = k * R*, with the two errors added in quadrature
planet_radius = [
    k_mean * Stellar_R[0],
    np.hypot(k_err * Stellar_R[0], k_mean * Stellar_R[1]),
]

bodies.append(
    Body(
        planet["name"],
        planet_radius,
        planet_mass,
        [nsa_mean * Stellar_R[0] * (1 - planet["ecc"][0]), 0.0, 0.0],
        planet["ecc"],
        [nsa_mean, nsa_err],
        [k_mean, k_err],
        np.zeros(2),             # Temperature
        planet["albedo"],
        0,                       # Temperature Threshold
        np.zeros(3),             # Luminosity
        "Planet",
        planet["gh"],
        planet["emissivity"],
    )
)

print_derived_quantities(Name_sys, bodies[0], planet, weighted_mean_and_err,
                         M_Jupiter, R_Jupiter)

fig = plot_eccentricity_grid(Name_sys, bodies[0], planet, weighted_mean_and_err,
                             M_Jupiter, days=10, n_samples=20_000)

save_png_template = os.path.join(
    os.path.expanduser("~"),
    "Desktop",
    "Programming Projects",
    "Python Projects",
    "Statistics - Exoplanetary Data"
    "{Name_sys} - Orbital Simulation - N = {N} samples - Time Period = {Δt}.png"
)

os.makedirs(os.path.dirname(save_png_template), exist_ok=True)
manager = plt.get_current_fig_manager()

try:
    manager.window.showMaximized()
except AttributeError:
    try:
        manager.window.state('zoomed')
    except AttributeError:
        manager.full_screen_toggle()

plt.show()