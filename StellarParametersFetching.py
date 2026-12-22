import numpy as np

import csv
import io
import urllib.parse
import urllib.request

exoplanet_name = "WASP-12 b"

def fetch_stellar_parameters(exoplanet):
    """Fetch all published host-star mass and radius measurements from the archive."""
    archive_url = "https://exoplanetarchive.ipac.caltech.edu/TAP/sync"

    safe_name = exoplanet.replace("'", "''")
    query = f"""
        SELECT pl_name, hostname, st_mass, st_masserr1, st_masserr2,
               st_rad, st_raderr1, st_raderr2, st_refname,
               st_teff, st_tefferr1, st_tefferr2,
               st_lum, st_lumerr1, st_lumerr2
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
    temperature_data = []
    luminosity_data = []

    for row in csv.DictReader(io.StringIO(text)):
        # STAR'S MASS AND UNCERTAINTY
        mass = parse_archive_number(row.get("st_mass"))
        mass_uncertainties = [
            parse_archive_number(row.get("st_masserr1")),
            parse_archive_number(row.get("st_masserr2")),
        ]
        mass_uncertainty = symmetric_uncertainty(mass_uncertainties)
        if mass is not None and mass_uncertainty is not None:
            mass_data.append([mass, mass_uncertainty])

        # STAR'S RADIUS AND UNCERTAINTY
        radius = parse_archive_number(row.get("st_rad"))
        radius_uncertainties = [
            parse_archive_number(row.get("st_raderr1")),
            parse_archive_number(row.get("st_raderr2")),
        ]
        radius_uncertainty = symmetric_uncertainty(radius_uncertainties)
        if radius is not None and radius_uncertainty is not None:
            radius_data.append([radius, radius_uncertainty])

        # STAR'S TEMPERATURE AND UNCERTAINTY
        temperature = parse_archive_number(row.get("st_teff"))
        temperature_uncertainties = [
            parse_archive_number(row.get("st_tefferr1")),
            parse_archive_number(row.get("st_tefferr2")),
        ]
        temperature_uncertainty = symmetric_uncertainty(temperature_uncertainties)
        if temperature is not None and temperature_uncertainty is not None:
            temperature_data.append([temperature, temperature_uncertainty])

        # STAR'S LUMINOSITY AND UNCERTAINTY
        luminosity = parse_archive_number(row.get("st_lum"))
        luminosity_uncertainties = [
            parse_archive_number(row.get("st_lumerr1")),
            parse_archive_number(row.get("st_lumerr2")),
        ]  
        luminosity_uncertainty = symmetric_uncertainty(luminosity_uncertainties)
        if luminosity is not None and luminosity_uncertainty is not None:
            luminosity_data.append([luminosity, luminosity_uncertainty])
        
    mass_data = np.unique(np.asarray(mass_data, dtype=float), axis=0) if mass_data else np.empty((0, 2))
    radius_data = np.unique(np.asarray(radius_data, dtype=float), axis=0) if radius_data else np.empty((0, 2))
    temperature_data = np.unique(np.array(temperature_data, dtype=float), axis=0) if temperature_data else np.empty((0, 2))
    luminosity_data = np.unique(np.array(luminosity_data, dtype=float), axis=0) if luminosity_data else np.empty((0, 2))
    
    if len(mass_data) == 0 or len(radius_data) == 0 or len(temperature_data) == 0 or len(luminosity_data) == 0:
        raise RuntimeError(
            f"No complete measurements with uncertainties found for {exoplanet}"
        )

    return radius_data, mass_data, temperature_data, luminosity_data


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