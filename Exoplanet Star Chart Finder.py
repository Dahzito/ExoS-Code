import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from io import BytesIO
from itertools import combinations
import math
from pathlib import Path
import re
import xml.etree.ElementTree as ET

import matplotlib.pyplot as plt
import numpy as np
import requests
from astropy import units as u
from astropy.coordinates import SkyCoord
from astropy.coordinates.name_resolve import NameResolveError
from astropy.io import fits
from astropy.stats import sigma_clipped_stats
from astropy.table import Table
from astroquery.gaia import Gaia
from astroquery.vizier import VizierClass
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.widgets import Button, RadioButtons, TextBox
from photutils.detection import DAOStarFinder
from scipy.spatial import cKDTree


TARGET_NAME = "WASP-50"
LOCAL_GAIA_SOURCE = "Local Gaia (GRAPPA3E)"
GRAPPA3E_DIRECTORY = Path(
    r"D:\Astronomy Research - NUCLIO IASC Campaigns, Exoplanets,\STAR CATALOGS\GRAPPA3E"
)
GRAPPA3E_RECORD_DTYPE = np.dtype(
    {
        "names": (
            "source_id",
            "ra_mas",
            "ra_sub_mas",
            "dec_mas_from_south_pole",
            "dec_sub_mas",
            "flags",
            "phot_g",
            "phot_bp",
            "phot_rp",
        ),
        "formats": ("<u8", "<i4", "u1", "<i4", "u1", "u1", "<u4", "<u4", "<u4"),
        "offsets": (0, 8, 12, 15, 19, 39, 40, 44, 48),
        "itemsize": 52,
    }
)
FOV_ARCMIN = 56
MAGNITUDE_LIMIT = 16.0
ROW_LIMIT = 5000
VIZIER_TIMEOUT_SECONDS = 20
REFERENCE_CATALOG_TIMEOUT_SECONDS = 30
SERVER_STATUS_TIMEOUT_SECONDS = 5
ALIGNMENT_MAGNITUDE_LIMIT = 14.0
KNOWN_TARGET_PIXEL_POSITIONS = { 
}

FITS_DISPLAY_MIN = 398.0
FITS_DISPLAY_MAX = 420.0
MAX_IMAGE_SOURCES = 150
MATCH_TOLERANCE_PIXELS = 4.0
VIZIER_CATALOG = "I/322A/out"  # UCAC4
VIZIER_SERVERS = (
    ("CDS Strasbourg VizieR", "vizier.cds.unistra.fr"),
    ("CfA VizieR mirror", "vizier.cfa.harvard.edu"),
    ("NAO Japan VizieR mirror", "vizier.nao.ac.jp"),
    ("CADC VizieR mirror", "vizier.hia.nrc.ca"),
    ("IDIA South Africa VizieR mirror", "https://vizier.idia.ac.za"),
)
GAIA_AIP_TAP_URL = "https://gaia.aip.de/tap/sync"
SERVER_STATUS_ENDPOINTS = (
    ("CDS Strasbourg VizieR", "https://vizier.cds.unistra.fr/"),
    ("CfA VizieR mirror", "https://vizier.cfa.harvard.edu/"),
    ("NAO Japan VizieR mirror", "https://vizier.nao.ac.jp/"),
    ("CADC VizieR mirror", "https://vizier.hia.nrc.ca/"),
    ("IDIA South Africa VizieR mirror", "https://vizier.idia.ac.za"),
    ("ESA Gaia Archive", "https://gea.esac.esa.int/tap-server/tap/"),
    ("Gaia@AIP TAP", "https://gaia.aip.de/tap/"),
    ("AAVSO VSP", "https://apps.aavso.org/vsp/api/chart/"),
    ("AAVSO VSX", "https://vsx.aavso.org/index.php"),
)
SERVER_STATUS_PARAMS = {
    "AAVSO VSP": {
        "format": "json",
        "ra": "267.28497000",
        "dec": "29.87909000",
        "fov": "1.0000",
        "maglimit": "12.00",
    },
    "AAVSO VSX": {"view": "api.object", "ident": TARGET_NAME},
}


@dataclass
class StarField:
    ra_deg: np.ndarray
    dec_deg: np.ndarray
    magnitudes: np.ndarray
    source: str
    magnitude_name: str
    color_index: np.ndarray | None = None
    color_name: str | None = None
    names: tuple[str, ...] | None = None
    variability_types: tuple[str, ...] | None = None


@dataclass
class FitsImage:
    path: str
    data: np.ndarray
    center: SkyCoord
    pixel_scale_arcsec: float


@dataclass
class ImageSources:
    xy: np.ndarray
    flux: np.ndarray


@dataclass
class ImageAlignment:
    catalog_xy: np.ndarray
    detected_xy: np.ndarray
    detected_flux: np.ndarray
    matched_catalog_indices: np.ndarray
    matched_detection_indices: np.ndarray
    residuals: np.ndarray
    matrix: np.ndarray
    translation: np.ndarray
    rotation_degrees: float
    pixel_scale_arcsec: float
    reflection: int
    photometric_zero_point: float
    photometric_scatter: float
    target_matched: bool
    target_pixel_xy: np.ndarray | None = None
    methods_agree: bool = False
    method: str = "pair-pattern"


@dataclass
class AlignmentResults:
    options: dict[str, ImageAlignment]
    default_choice: str


class CatalogLookupError(RuntimeError):
    pass

def print_server_statuses() -> None:
    def check_server(endpoint: tuple[str, str]) -> str:
        name, url = endpoint
        try:
            response = requests.get(
                url,
                params=SERVER_STATUS_PARAMS.get(name),
                timeout=SERVER_STATUS_TIMEOUT_SECONDS,
                allow_redirects=True,
                stream=True,
            )
            status_code = response.status_code
            response.close()
            return (
                f"ONLINE (HTTP {status_code})"
                if 200 <= status_code < 400
                else (
                    f"REACHABLE (HTTP {status_code})"
                    if status_code < 500
                    else f"OFFLINE (HTTP {status_code})"
                )
            )
        except requests.exceptions.RequestException as error:
            return f"OFFLINE ({type(error).__name__})"

    print("Astronomy server status:")
    with ThreadPoolExecutor(max_workers=len(SERVER_STATUS_ENDPOINTS)) as executor:
        statuses = executor.map(check_server, SERVER_STATUS_ENDPOINTS)
        for (name, url), status in zip(SERVER_STATUS_ENDPOINTS, statuses):
            print(f"  {name}: {status} - {url}")


def _column_values(column) -> np.ndarray:
    return np.asarray(np.ma.filled(np.ma.asarray(column), np.nan))


def _coordinates_in_degrees(ra_column, dec_column) -> tuple[np.ndarray, np.ndarray]:
    ra_values = _column_values(ra_column)
    dec_values = _column_values(dec_column)

    if ra_values.dtype.kind in "SUO":
        coordinates = SkyCoord(
            ra=ra_values.astype(str),
            dec=dec_values.astype(str),
            unit=(u.hourangle, u.deg),
            frame="icrs",
        )
        return coordinates.ra.deg, coordinates.dec.deg

    return ra_values.astype(float), dec_values.astype(float)


def _stars_from_table(
    table, ra_column: str, dec_column: str, magnitude_column: str,
    magnitude_limit: float, source: str, magnitude_name: str,
) -> StarField:
    ra_deg, dec_deg = _coordinates_in_degrees(
        table[ra_column], table[dec_column]
    )
    magnitudes = _column_values(table[magnitude_column]).astype(float)
    valid = (
        np.isfinite(ra_deg)
        & np.isfinite(dec_deg)
        & np.isfinite(magnitudes)
        & (magnitudes <= magnitude_limit)
    )
    return StarField(
        ra_deg[valid],
        dec_deg[valid],
        magnitudes[valid],
        source,
        magnitude_name,
    )


def _query_vizier(
    center_coord: SkyCoord, radius: u.Quantity, magnitude_limit: float
) -> StarField:
    failures = []
    for server_name, server_url in VIZIER_SERVERS:
        try:
            vizier = VizierClass(
                columns=["RAJ2000", "DEJ2000", "Vmag"],
                catalog=VIZIER_CATALOG,
                row_limit=ROW_LIMIT,
                timeout=VIZIER_TIMEOUT_SECONDS,
                vizier_server=server_url,
            )
            result = vizier.query_region(
                center_coord, radius=radius, catalog=VIZIER_CATALOG
            )
            if not result:
                raise CatalogLookupError("VizieR returned no catalog tables.")
            stars = _stars_from_table(
                result[0],
                "RAJ2000",
                "DEJ2000",
                "Vmag",
                magnitude_limit,
                f"UCAC4 via {server_name}",
                "V",
            )
            if not len(stars.ra_deg):
                raise CatalogLookupError(
                    "VizieR returned no stars within the selected magnitude limit."
                )
            return stars
        except (
            requests.exceptions.RequestException,
            OSError,
            TimeoutError,
            ValueError,
            KeyError,
            IndexError,
            CatalogLookupError,
        ) as error:
            failures.append(f"{server_name}: {error}")
            print(f"{server_name} unavailable; trying another catalog source.")

    raise CatalogLookupError("; ".join(failures))


def _gaia_stars_from_table(
    table: Table, magnitude_limit: float, source: str
) -> StarField:
    stars = _stars_from_table(
        table,
        "ra",
        "dec",
        "phot_g_mean_mag",
        magnitude_limit,
        source,
        "G",
    )
    ra_deg, dec_deg = _coordinates_in_degrees(table["ra"], table["dec"])
    color_index = (
        _column_values(table["phot_bp_mean_mag"]).astype(float)
        - _column_values(table["phot_rp_mean_mag"]).astype(float)
    )
    magnitudes = _column_values(table["phot_g_mean_mag"]).astype(float)
    valid = (
        np.isfinite(ra_deg)
        & np.isfinite(dec_deg)
        & np.isfinite(magnitudes)
        & (magnitudes <= magnitude_limit)
    )
    source_id_column = next(
        (column for column in table.colnames if column.casefold() == "source_id"),
        None,
    )
    if source_id_column is None:
        raise CatalogLookupError("Gaia DR3 response omitted the source_id column.")
    source_ids = np.ma.asarray(table[source_id_column])
    if np.ma.getmaskarray(source_ids)[valid].any():
        raise CatalogLookupError("Gaia DR3 returned stars without source identifiers.")
    names = tuple(str(value) for value in source_ids.data[valid])
    return StarField(
        ra_deg=stars.ra_deg,
        dec_deg=stars.dec_deg,
        magnitudes=stars.magnitudes,
        source=stars.source,
        magnitude_name=stars.magnitude_name,
        color_index=color_index[valid],
        color_name="BP-RP",
        names=names,
        variability_types=tuple("" for _ in names),
    )


def _query_gaia_aip(
    center_coord: SkyCoord, radius: u.Quantity, magnitude_limit: float
) -> StarField:
    radius_degrees = radius.to_value(u.deg)
    query = (
        f"SELECT TOP {ROW_LIMIT} source_id, ra, dec, phot_g_mean_mag, "
        "phot_bp_mean_mag, phot_rp_mean_mag FROM gaiadr3.gaia_source "
        "WHERE 1=CONTAINS(POINT('ICRS', ra, dec), "
        f"CIRCLE('ICRS', {center_coord.ra.deg:.10f}, "
        f"{center_coord.dec.deg:.10f}, {radius_degrees:.10f})) "
        f"AND phot_g_mean_mag <= {magnitude_limit:.4f}"
    )
    response = requests.get(
        GAIA_AIP_TAP_URL,
        params={
            "REQUEST": "doQuery",
            "LANG": "ADQL",
            "FORMAT": "votable",
            "QUERY": query,
        },
        timeout=REFERENCE_CATALOG_TIMEOUT_SECONDS,
    )
    response.raise_for_status()
    table = Table.read(BytesIO(response.content), format="votable")
    if "source_id" not in table.colnames and "datalinkID" in table.colnames:
        table.rename_column("datalinkID", "source_id")
    stars = _gaia_stars_from_table(
        table, magnitude_limit, "Gaia DR3 via Gaia@AIP"
    )
    if not len(stars.ra_deg):
        raise CatalogLookupError("Gaia@AIP returned no stars for this field.")
    return stars


def _query_local_gaia_edr3(
    center_coord: SkyCoord, radius: u.Quantity, magnitude_limit: float
) -> StarField:
    if not GRAPPA3E_DIRECTORY.is_dir():
        raise CatalogLookupError(
            f"Local Gaia EDR3 catalogue directory is unavailable: "
            f"{GRAPPA3E_DIRECTORY}"
        )

    radius_degrees = radius.to_value(u.deg)
    dec_min = max(-90.0, center_coord.dec.deg - radius_degrees)
    dec_max = min(90.0, center_coord.dec.deg + radius_degrees)
    dec_tiles = range(
        max(-85, math.floor(dec_min)),
        min(84, math.floor(dec_max)) + 1,
    )
    if abs(center_coord.dec.deg) + radius_degrees >= 90.0:
        ra_half_width = 180.0
        ra_tiles = range(360)
    else:
        ra_half_width = math.degrees(
            math.asin(
                min(
                    1.0,
                    math.sin(math.radians(radius_degrees))
                    / math.cos(math.radians(center_coord.dec.deg)),
                )
            )
        )
        ra_start = math.floor(center_coord.ra.deg - ra_half_width)
        ra_stop = math.floor(center_coord.ra.deg + ra_half_width)
        ra_tiles = sorted({tile % 360 for tile in range(ra_start, ra_stop + 1)})

    tile_paths = []
    if dec_min < -85.0:
        tile_paths.append(GRAPPA3E_DIRECTORY / "S85-90")
    if dec_max >= 85.0:
        tile_paths.append(GRAPPA3E_DIRECTORY / "N85-90")
    for dec_tile in dec_tiles:
        directory_index = dec_tile + 90
        tile_paths.extend(
            GRAPPA3E_DIRECTORY
            / str(directory_index)
            / f"{ra_tile}-{directory_index}"
            for ra_tile in ra_tiles
        )

    ra_values = []
    dec_values = []
    magnitudes = []
    color_indices = []
    source_ids = []
    missing_tiles = []
    for tile_path in tile_paths:
        if not tile_path.is_file():
            missing_tiles.append(tile_path)
            continue
        if tile_path.stat().st_size % GRAPPA3E_RECORD_DTYPE.itemsize:
            raise CatalogLookupError(
                f"Local Gaia catalogue tile has an incomplete record: {tile_path}"
            )

        records = np.fromfile(tile_path, dtype=GRAPPA3E_RECORD_DTYPE)
        has_g = (records["flags"] & (1 << 4)) != 0
        g_magnitude = (records["phot_g"] & 0x3FFFF).astype(float) / 10000.0
        candidate = has_g & np.isfinite(g_magnitude) & (g_magnitude <= magnitude_limit)
        if not np.any(candidate):
            continue

        candidates = records[candidate]
        candidate_magnitudes = g_magnitude[candidate]
        candidate_ra = (
            candidates["ra_mas"].astype(float)
            + candidates["ra_sub_mas"].astype(float) / 250.0
        ) / 3_600_000.0
        candidate_dec = (
            candidates["dec_mas_from_south_pole"].astype(float)
            + candidates["dec_sub_mas"].astype(float) / 250.0
        ) / 3_600_000.0 - 90.0
        delta_ra = (
            (candidate_ra - center_coord.ra.deg + 180.0) % 360.0
        ) - 180.0
        bounding_box = (
            (candidate_dec >= dec_min)
            & (candidate_dec <= dec_max)
            & (np.abs(delta_ra) <= ra_half_width)
        )
        if not np.any(bounding_box):
            continue
        candidates = candidates[bounding_box]
        candidate_ra = candidate_ra[bounding_box]
        candidate_dec = candidate_dec[bounding_box]
        candidate_magnitudes = candidate_magnitudes[bounding_box]
        sky_coordinates = SkyCoord(candidate_ra * u.deg, candidate_dec * u.deg)
        within_field = sky_coordinates.separation(center_coord) <= radius
        if not np.any(within_field):
            continue

        candidates = candidates[within_field]
        ra_values.append(candidate_ra[within_field])
        dec_values.append(candidate_dec[within_field])
        magnitudes.append(candidate_magnitudes[within_field])
        bp_valid = (candidates["flags"] & (1 << 5)) != 0
        rp_valid = (candidates["flags"] & (1 << 6)) != 0
        color_index = np.full(len(candidates), np.nan)
        valid_color = bp_valid & rp_valid
        color_index[valid_color] = (
            (candidates["phot_bp"][valid_color] & 0x3FFFF).astype(float)
            - (candidates["phot_rp"][valid_color] & 0x3FFFF).astype(float)
        ) / 10000.0
        color_indices.append(color_index)
        source_ids.extend(str(int(source_id)) for source_id in candidates["source_id"])

    if missing_tiles:
        examples = ", ".join(str(path) for path in missing_tiles[:3])
        print(
            f"Local Gaia EDR3 catalogue is incomplete for this field: "
            f"{len(missing_tiles)} tile(s) missing, including {examples}."
        )
    if not source_ids:
        raise CatalogLookupError(
            "The local Gaia EDR3 catalogue has no matching stars in the "
            "requested field and magnitude range."
        )

    return StarField(
        ra_deg=np.concatenate(ra_values),
        dec_deg=np.concatenate(dec_values),
        magnitudes=np.concatenate(magnitudes),
        source="Gaia EDR3 local GRAPPA3E",
        magnitude_name="G",
        color_index=np.concatenate(color_indices),
        color_name="BP-RP",
        names=tuple(source_ids),
        variability_types=tuple("" for _ in source_ids),
    )


def _query_gaia(
    center_coord: SkyCoord, radius: u.Quantity, magnitude_limit: float
) -> StarField:
    original_row_limit = Gaia.ROW_LIMIT
    try:
        Gaia.ROW_LIMIT = ROW_LIMIT
        job = Gaia.cone_search_async(
            center_coord,
            radius=radius,
            columns=[
                "ra",
                "dec",
                "phot_g_mean_mag",
                "phot_bp_mean_mag",
                "phot_rp_mean_mag",
                "source_id",
            ],
        )
        table = job.get_results()
        stars = _gaia_stars_from_table(
            table, magnitude_limit, "Gaia DR3 via ESA Gaia Archive"
        )
        if not len(stars.ra_deg):
            raise CatalogLookupError(
                "ESA Gaia Archive returned no stars for this field."
            )
        return stars
    except (
        requests.exceptions.RequestException,
        OSError,
        TimeoutError,
        ValueError,
        KeyError,
        IndexError,
        CatalogLookupError,
    ) as error:
        print(f"ESA Gaia Archive unavailable ({error}); trying Gaia@AIP.")
    finally:
        Gaia.ROW_LIMIT = original_row_limit

    try:
        return _query_gaia_aip(center_coord, radius, magnitude_limit)
    except (
        requests.exceptions.RequestException,
        OSError,
        TimeoutError,
        ValueError,
        KeyError,
        IndexError,
        CatalogLookupError,
    ) as error:
        print(f"Gaia@AIP unavailable ({error}); trying local Gaia EDR3.")

    return _query_local_gaia_edr3(center_coord, radius, magnitude_limit)


def _query_aavso_vsp(
    center_coord: SkyCoord, radius: u.Quantity, magnitude_limit: float
) -> StarField:
    response = requests.get(
        "https://apps.aavso.org/vsp/api/chart/",
        params={
            "format": "json",
            "ra": f"{center_coord.ra.deg:.8f}",
            "dec": f"{center_coord.dec.deg:.8f}",
            "fov": f"{(2 * radius).to_value(u.arcmin):.4f}",
            "maglimit": f"{magnitude_limit:.2f}",
        },
        timeout=REFERENCE_CATALOG_TIMEOUT_SECONDS,
    )
    response.raise_for_status()
    payload = response.json()

    ra_values = []
    dec_values = []
    magnitudes = []
    colors = []
    names = []
    selected_magnitude_name = "V"
    for item in payload.get("photometry", []):
        bands = {
            entry["band"]: entry.get("mag")
            for entry in item.get("bands", [])
            if entry.get("mag") is not None
        }
        magnitude = bands.get("V")
        magnitude_name = "V"
        if magnitude is None:
            magnitude_name, magnitude = next(iter(bands.items()), (None, None))
        if magnitude is None or float(magnitude) > magnitude_limit:
            continue
        selected_magnitude_name = magnitude_name
        try:
            ra_values.append(item["ra"])
            dec_values.append(item["dec"])
            magnitudes.append(float(magnitude))
            colors.append(
                float(bands["B"]) - float(bands["V"])
                if "B" in bands and "V" in bands
                else np.nan
            )
            names.append(str(item.get("auid") or item.get("label") or "AAVSO star"))
        except (KeyError, TypeError, ValueError):
            continue

    if not ra_values:
        raise CatalogLookupError(
            "AAVSO VSP returned no chart stars for this field and magnitude limit."
        )

    ra_deg, dec_deg = _coordinates_in_degrees(ra_values, dec_values)
    return StarField(
        ra_deg=ra_deg,
        dec_deg=dec_deg,
        magnitudes=np.asarray(magnitudes, dtype=float),
        source="AAVSO VSP",
        magnitude_name=selected_magnitude_name,
        color_index=np.asarray(colors, dtype=float),
        color_name="B-V",
        names=tuple(names),
        variability_types=tuple("" for _ in names),
    )


def _parse_magnitude(value: str | None) -> float:
    if not value:
        return float("nan")
    match = re.search(r"\d+(?:\.\d+)?", value.replace(",", "."))
    return float(match.group()) if match else float("nan")


def _query_vsx_region(
    center_coord: SkyCoord, radius: u.Quantity
) -> list[dict[str, str | float]]:
    response = requests.get(
        "https://vsx.aavso.org/index.php",
        params={
            "view": "api.list",
            "ra": f"{center_coord.ra.deg:.8f}",
            "dec": f"{center_coord.dec.deg:.8f}",
            "radius": f"{radius.to_value(u.deg):.6f}",
        },
        timeout=REFERENCE_CATALOG_TIMEOUT_SECONDS,
    )
    response.raise_for_status()
    root = ET.fromstring(response.content)
    variables = []
    for item in root.findall(".//VSXObject"):
        ra = item.findtext("RA2000")
        dec = item.findtext("Declination2000")
        if not ra or not dec:
            continue
        variables.append(
            {
                "ra": float(ra),
                "dec": float(dec),
                "magnitude": _parse_magnitude(item.findtext("MaxMag")),
                "name": item.findtext("Name") or "VSX variable",
                "variability": item.findtext("VariabilityType") or "Variable",
                "period": item.findtext("Period") or "",
            }
        )
    return variables


def _merge_vsx_variables(
    stars: StarField,
    variables: list[dict[str, str | float]],
    magnitude_limit: float,
) -> StarField:
    names = list(stars.names or ("" for _ in stars.ra_deg))
    variability = list(stars.variability_types or ("" for _ in stars.ra_deg))
    colors = (
        np.array(stars.color_index, dtype=float, copy=True)
        if stars.color_index is not None
        else np.full(len(stars.ra_deg), np.nan)
    )
    ra_deg = list(stars.ra_deg)
    dec_deg = list(stars.dec_deg)
    magnitudes = list(stars.magnitudes)

    if variables and len(stars.ra_deg):
        gaia_coordinates = SkyCoord(stars.ra_deg * u.deg, stars.dec_deg * u.deg)
        variable_coordinates = SkyCoord(
            [float(item["ra"]) for item in variables] * u.deg,
            [float(item["dec"]) for item in variables] * u.deg,
        )
        matched_indices, separations, _ = variable_coordinates.match_to_catalog_sky(
            gaia_coordinates
        )
    else:
        matched_indices = np.array([], dtype=int)
        separations = np.array([], dtype=float) * u.arcsec

    for index, variable in enumerate(variables):
        description = str(variable["variability"])
        if variable["period"]:
            description += f"; period {variable['period']} d"
        if index < len(matched_indices) and separations[index] <= 3 * u.arcsec:
            gaia_index = int(matched_indices[index])
            variability[gaia_index] = description
            names[gaia_index] = str(variable["name"])
            continue

        magnitude = float(variable["magnitude"])
        if np.isfinite(magnitude) and magnitude <= magnitude_limit:
            ra_deg.append(float(variable["ra"]))
            dec_deg.append(float(variable["dec"]))
            magnitudes.append(magnitude)
            colors = np.append(colors, np.nan)
            names.append(str(variable["name"]))
            variability.append(description)

    source = stars.source
    if variables:
        source += " + AAVSO VSX"
    return StarField(
        ra_deg=np.asarray(ra_deg, dtype=float),
        dec_deg=np.asarray(dec_deg, dtype=float),
        magnitudes=np.asarray(magnitudes, dtype=float),
        source=source,
        magnitude_name=stars.magnitude_name,
        color_index=colors,
        color_name=stars.color_name,
        names=tuple(names),
        variability_types=tuple(variability),
    )


def query_reference_field(
    source: str,
    center_coord: SkyCoord,
    radius: u.Quantity,
    magnitude_limit: float,
) -> StarField:
    if source == "AAVSO":
        return _query_aavso_vsp(center_coord, radius, magnitude_limit)

    if source == LOCAL_GAIA_SOURCE:
        return _query_local_gaia_edr3(center_coord, radius, magnitude_limit)

    if source != "NextFinder":
        raise ValueError(f"Unknown reference-chart source: {source}")

    stars = _query_gaia(center_coord, radius, magnitude_limit)
    try:
        variables = _query_vsx_region(center_coord, radius)
    except (requests.exceptions.RequestException, ET.ParseError, ValueError) as error:
        print(f"VSX data unavailable; showing Gaia only ({error}).")
        return StarField(
            ra_deg=stars.ra_deg,
            dec_deg=stars.dec_deg,
            magnitudes=stars.magnitudes,
            source="Gaia DR3 (VSX unavailable)",
            magnitude_name=stars.magnitude_name,
            color_index=stars.color_index,
            color_name=stars.color_name,
            names=stars.names,
            variability_types=stars.variability_types,
        )
    return _merge_vsx_variables(stars, variables, magnitude_limit)


def query_vsx_target(name: str) -> dict[str, str] | None:
    response = requests.get(
        "https://vsx.aavso.org/index.php",
        params={"view": "api.object", "ident": name},
        timeout=REFERENCE_CATALOG_TIMEOUT_SECONDS,
    )
    response.raise_for_status()
    root = ET.fromstring(response.content)
    if root.tag != "VSXObject" or not root.findtext("Name"):
        return None
    return {
        key: root.findtext(field, "")
        for key, field in (
            ("name", "Name"),
            ("ra", "RA2000"),
            ("dec", "Declination2000"),
            ("type", "VariabilityType"),
            ("max_magnitude", "MaxMag"),
            ("min_magnitude", "MinMag"),
            ("period", "Period"),
        )
    }


def query_star_field(
    center_coord: SkyCoord, radius: u.Quantity, magnitude_limit: float
) -> StarField:
    failures = []
    try:
        return _query_vizier(center_coord, radius, magnitude_limit)
    except (
        requests.exceptions.RequestException,
        OSError,
        TimeoutError,
        ValueError,
        KeyError,
        IndexError,
        CatalogLookupError,
    ) as error:
        failures.append(f"VizieR: {error}")
        print("VizieR failed; trying the independent ESA Gaia Archive.")

    try:
        return _query_gaia(center_coord, radius, magnitude_limit)
    except (
        requests.exceptions.RequestException,
        OSError,
        TimeoutError,
        ValueError,
        KeyError,
        IndexError,
    ) as error:
        failures.append(f"Gaia Archive: {error}")

    raise CatalogLookupError("\n".join(failures))


def resolve_target(
    name: str, target_info: dict[str, str] | None = None
) -> SkyCoord:
    if target_info and target_info.get("ra") and target_info.get("dec"):
        print(f"Using {name} coordinates from AAVSO VSX.")
        return SkyCoord(
            float(target_info["ra"]),
            float(target_info["dec"]),
            unit="deg",
            frame="icrs",
        )

    try:
        return SkyCoord.from_name(name)
    except (
        NameResolveError,
        requests.exceptions.RequestException,
        OSError,
        TimeoutError,
    ) as error:
        raise CatalogLookupError(
            f"Could not resolve coordinates for {name!r} ({error}). "
            "Check the target name and internet connection."
        ) from error


def choose_fits_file() -> str | None:
    import tkinter as tk
    from tkinter import filedialog

    root = tk.Tk()
    root.withdraw()
    try:
        selected_path = filedialog.askopenfilename(
            title="Choose an optional FITS image to align",
            filetypes=(
                ("FITS images", "*.fits *.fit *.fts *.FITS"),
                ("All files", "*.*"),
            ),
        )
    finally:
        root.destroy()
    return selected_path or None


def load_fits_image(path: str) -> FitsImage:
    with fits.open(path) as hdul:
        image_hdu = next(
            (
                hdu
                for hdu in hdul
                if hdu.data is not None and np.ndim(hdu.data) == 2
            ),
            None,
        )
        if image_hdu is None:
            raise ValueError("The FITS file has no two-dimensional image HDU.")

        header = image_hdu.header.copy()
        data = np.asarray(image_hdu.data, dtype=float)

    ra = header.get("RA", header.get("CRVAL1"))
    dec = header.get("DEC", header.get("CRVAL2"))
    pixel_scale = header.get("IM_SCALE")
    if ra is None or dec is None or pixel_scale is None:
        raise ValueError(
            "The image header must include RA, DEC, and IM_SCALE "
            "(arcseconds per pixel) for automatic alignment."
        )

    pixel_scale = float(pixel_scale)
    if not np.isfinite(pixel_scale) or pixel_scale <= 0:
        raise ValueError("IM_SCALE must be a positive number of arcseconds per pixel.")
    if not np.isfinite(data).any():
        raise ValueError("The FITS image contains no finite pixel values.")

    return FitsImage(
        path=str(path),
        data=data,
        center=SkyCoord(float(ra), float(dec), unit="deg", frame="icrs"),
        pixel_scale_arcsec=pixel_scale,
    )


def detect_image_stars(data: np.ndarray) -> ImageSources:
    _, median, standard_deviation = sigma_clipped_stats(data, sigma=3.0)
    if not np.isfinite(standard_deviation) or standard_deviation <= 0:
        raise ValueError("Could not estimate the FITS image background noise.")

    finder = DAOStarFinder(
        fwhm=3.0,
        threshold=max(5.0 * standard_deviation, 1.0),
        brightest=MAX_IMAGE_SOURCES,
        exclude_border=True,
    )
    sources = finder(
        np.nan_to_num(data - median, nan=0.0, posinf=0.0, neginf=0.0)
    )
    if sources is None:
        raise ValueError("No point sources were detected in the FITS image.")

    peak = np.asarray(sources["peak"], dtype=float)
    flux = np.asarray(sources["flux"], dtype=float)
    sharpness = np.asarray(sources["sharpness"], dtype=float)
    roundness = np.asarray(sources["roundness1"], dtype=float)
    valid = (
        np.isfinite(peak)
        & np.isfinite(flux)
        & (peak > 0)
        & (flux > 0)
        & (sharpness > 0.1)
        & (sharpness < 1.0)
        & (np.abs(roundness) < 1.0)
    )
    if not np.any(valid):
        raise ValueError("No usable stellar-looking sources were detected.")

    source_xy = np.column_stack(
        (
            np.asarray(sources["xcentroid"], dtype=float)[valid],
            np.asarray(sources["ycentroid"], dtype=float)[valid],
        )
    )
    source_flux = flux[valid]
    order = np.argsort(source_flux)[::-1]
    return ImageSources(xy=source_xy[order], flux=source_flux[order])


def _catalog_pixel_offsets(image: FitsImage, stars: StarField) -> np.ndarray:
    coordinates = SkyCoord(stars.ra_deg * u.deg, stars.dec_deg * u.deg)
    east, north = image.center.spherical_offsets_to(coordinates)
    return np.column_stack(
        (east.to_value(u.arcsec), north.to_value(u.arcsec))
    ) / image.pixel_scale_arcsec


def _similarity_transform(
    source_xy: np.ndarray,
    destination_xy: np.ndarray,
    reflection: int,
) -> tuple[np.ndarray, np.ndarray, float, float]:
    reflected_source = source_xy.copy()
    reflected_source[:, 0] *= reflection
    source_center = np.mean(reflected_source, axis=0)
    destination_center = np.mean(destination_xy, axis=0)
    source_relative = reflected_source - source_center
    destination_relative = destination_xy - destination_center

    cosine_term = np.sum(
        source_relative[:, 0] * destination_relative[:, 0]
        + source_relative[:, 1] * destination_relative[:, 1]
    )
    sine_term = np.sum(
        source_relative[:, 0] * destination_relative[:, 1]
        - source_relative[:, 1] * destination_relative[:, 0]
    )
    angle = float(np.arctan2(sine_term, cosine_term))
    rotation = np.array(
        [
            [np.cos(angle), -np.sin(angle)],
            [np.sin(angle), np.cos(angle)],
        ]
    )
    denominator = np.sum(source_relative**2)
    if denominator <= 0:
        raise ValueError("Cannot fit an alignment from coincident catalog stars.")
    scale = float(
        np.sum(destination_relative * (source_relative @ rotation.T))
        / denominator
    )
    matrix = scale * rotation @ np.diag([reflection, 1.0])
    translation = destination_center - matrix @ np.mean(source_xy, axis=0)
    return matrix, translation, scale, angle


def _unique_matches(
    catalog_xy: np.ndarray,
    detected_xy: np.ndarray,
    image_shape: tuple[int, int],
    tolerance: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    matrix_tree = cKDTree(detected_xy)
    predicted_xy = catalog_xy
    distances, nearest = matrix_tree.query(predicted_xy)
    height, width = image_shape
    inside = (
        (predicted_xy[:, 0] >= 0)
        & (predicted_xy[:, 0] < width)
        & (predicted_xy[:, 1] >= 0)
        & (predicted_xy[:, 1] < height)
        & (distances <= tolerance)
    )

    candidates = np.flatnonzero(inside)
    candidates = candidates[np.argsort(distances[candidates])]
    used_detections: set[int] = set()
    matched_catalog: list[int] = []
    matched_detection: list[int] = []
    residuals: list[float] = []
    for catalog_index in candidates:
        detection_index = int(nearest[catalog_index])
        if detection_index in used_detections:
            continue
        used_detections.add(detection_index)
        matched_catalog.append(int(catalog_index))
        matched_detection.append(detection_index)
        residuals.append(float(distances[catalog_index]))

    return (
        np.asarray(matched_catalog, dtype=int),
        np.asarray(matched_detection, dtype=int),
        np.asarray(residuals, dtype=float),
    )


def _triangle_alignment_candidates(
    catalog_xy: np.ndarray,
    detected_xy: np.ndarray,
    seed_catalog_indices: np.ndarray,
    score_catalog_indices: np.ndarray,
    image_shape: tuple[int, int],
    target_offset: np.ndarray | None,
    target_pixel_xy: np.ndarray | None,
) -> list[tuple[int, float, float, int, np.ndarray, str]]:
    detection_seed_count = min(55, len(detected_xy))
    if len(seed_catalog_indices) < 3 or detection_seed_count < 3:
        return []

    catalog_triangles = np.asarray(
        list(combinations(range(len(seed_catalog_indices)), 3)), dtype=int
    )
    detection_triangles = np.asarray(
        list(combinations(range(detection_seed_count), 3)), dtype=int
    )

    def triangle_signatures(
        points: np.ndarray, triangles: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        vertices = points[triangles]
        opposite_sides = np.stack(
            (
                np.linalg.norm(vertices[:, 1] - vertices[:, 2], axis=1),
                np.linalg.norm(vertices[:, 0] - vertices[:, 2], axis=1),
                np.linalg.norm(vertices[:, 0] - vertices[:, 1], axis=1),
            ),
            axis=1,
        )
        longest_side = np.max(opposite_sides, axis=1)
        shortest_side = np.min(opposite_sides, axis=1)
        twice_area = np.abs(
            (vertices[:, 1, 0] - vertices[:, 0, 0])
            * (vertices[:, 2, 1] - vertices[:, 0, 1])
            - (vertices[:, 1, 1] - vertices[:, 0, 1])
            * (vertices[:, 2, 0] - vertices[:, 0, 0])
        )
        valid = (
            (longest_side >= 12.0)
            & (shortest_side >= 5.0)
            & (twice_area / np.maximum(longest_side**2, 1.0) > 0.015)
        )
        signatures = np.sort(
            opposite_sides / np.maximum(longest_side[:, None], 1.0),
            axis=1,
        )
        return signatures, opposite_sides, valid

    catalog_signatures, catalog_sides, valid_catalog = triangle_signatures(
        catalog_xy[seed_catalog_indices], catalog_triangles
    )
    detection_signatures, detection_sides, valid_detections = triangle_signatures(
        detected_xy[:detection_seed_count], detection_triangles
    )
    if not np.any(valid_catalog) or not np.any(valid_detections):
        return []

    valid_detection_triangle_indices = np.flatnonzero(valid_detections)
    signature_tree = cKDTree(detection_signatures[valid_detections])
    detected_tree = cKDTree(detected_xy)
    height, width = image_shape
    reference_pixel = np.array([(width - 1) / 2, (height - 1) / 2])
    candidates: list[tuple[int, float, float, int, np.ndarray, str]] = []

    for catalog_triangle_index in np.flatnonzero(valid_catalog):
        distances, neighbors = signature_tree.query(
            catalog_signatures[catalog_triangle_index],
            k=4,
            distance_upper_bound=0.015,
        )
        for signature_distance, neighbor in zip(
            np.atleast_1d(distances), np.atleast_1d(neighbors)
        ):
            if not np.isfinite(signature_distance) or neighbor >= len(
                valid_detection_triangle_indices
            ):
                continue
            detection_triangle_index = valid_detection_triangle_indices[neighbor]
            catalog_triangle = catalog_triangles[catalog_triangle_index]
            detection_triangle = detection_triangles[detection_triangle_index]
            catalog_order = np.argsort(catalog_sides[catalog_triangle_index])
            detection_order = np.argsort(detection_sides[detection_triangle_index])
            source_points = catalog_xy[
                seed_catalog_indices[catalog_triangle[catalog_order]]
            ]
            destination_points = detected_xy[
                detection_triangle[detection_order]
            ]

            for reflection in (1, -1):
                try:
                    matrix, translation, scale, angle = _similarity_transform(
                        source_points, destination_points, reflection
                    )
                except ValueError:
                    continue
                if not 0.7 <= scale <= 1.3:
                    continue

                if target_pixel_xy is not None and target_offset is not None:
                    translation = target_pixel_xy - matrix @ target_offset
                elif (
                    abs(translation[0] - reference_pixel[0]) >= width * 0.3
                    or abs(translation[1] - reference_pixel[1]) >= height * 0.3
                ):
                    continue

                predicted = catalog_xy[score_catalog_indices] @ matrix.T + translation
                inside = (
                    (predicted[:, 0] >= 0)
                    & (predicted[:, 0] < width)
                    & (predicted[:, 1] >= 0)
                    & (predicted[:, 1] < height)
                )
                residuals, _ = detected_tree.query(
                    predicted,
                    distance_upper_bound=MATCH_TOLERANCE_PIXELS,
                )
                inliers = inside & (residuals <= MATCH_TOLERANCE_PIXELS)
                match_count = int(np.count_nonzero(inliers))
                if match_count < 6:
                    continue
                pixel_rms = float(np.sqrt(np.mean(residuals[inliers] ** 2)))
                candidates.append(
                    (
                        match_count,
                        pixel_rms,
                        angle,
                        reflection,
                        np.array([scale, translation[0], translation[1]]),
                        "triangle-pattern",
                    )
                )

    candidates.sort(key=lambda model: (-model[0], model[1]))
    return candidates[:150]


def align_catalog_to_image(
    image: FitsImage,
    stars: StarField,
    target_coord: SkyCoord | None = None,
    target_pixel_xy: tuple[float, float] | None = None,
) -> AlignmentResults:
    if target_pixel_xy is not None:
        target_pixel_xy = np.asarray(target_pixel_xy, dtype=float)
        if (
            target_pixel_xy.shape != (2,)
            or not np.isfinite(target_pixel_xy).all()
            or target_coord is None
            or not (
                0 <= target_pixel_xy[0] < image.data.shape[1]
                and 0 <= target_pixel_xy[1] < image.data.shape[0]
            )
        ):
            raise ValueError(
                "A target pixel anchor must contain finite x/y coordinates "
                "inside the image and requires target coordinates."
            )

    detected_sources = detect_image_stars(image.data)
    detected_xy = detected_sources.xy
    if len(detected_xy) < 3 or len(stars.ra_deg) < 3:
        raise ValueError("At least three image sources and catalog stars are needed.")

    catalog_xy = _catalog_pixel_offsets(image, stars)
    target_index = None
    target_offset = None
    if target_coord is not None:
        east, north = image.center.spherical_offsets_to(target_coord)
        target_offset = np.array(
            [
                east.to_value(u.arcsec) / image.pixel_scale_arcsec,
                north.to_value(u.arcsec) / image.pixel_scale_arcsec,
            ]
        )
        catalog_coordinates = SkyCoord(stars.ra_deg * u.deg, stars.dec_deg * u.deg)
        if stars.names is not None and TARGET_NAME in stars.names:
            target_index = stars.names.index(TARGET_NAME)
        else:
            nearest_index, separation, _ = target_coord.match_to_catalog_sky(
                catalog_coordinates
            )
            if separation <= 5 * u.arcsec:
                target_index = int(nearest_index)

    brightness_order = np.argsort(stars.magnitudes)
    seed_catalog_indices = brightness_order[: min(24, len(brightness_order))]
    if target_index is not None and target_index not in seed_catalog_indices:
        seed_catalog_indices = np.append(seed_catalog_indices, target_index)
    seed_catalog_xy = catalog_xy[seed_catalog_indices]
    seed_detected_xy = detected_xy[: min(100, len(detected_xy))]

    catalog_pairs = np.array(
        list(combinations(range(len(seed_catalog_xy)), 2)), dtype=int
    )
    detection_pairs = np.array(
        list(combinations(range(len(seed_detected_xy)), 2)), dtype=int
    )
    catalog_vectors = (
        seed_catalog_xy[catalog_pairs[:, 1]]
        - seed_catalog_xy[catalog_pairs[:, 0]]
    )
    detection_vectors = (
        seed_detected_xy[detection_pairs[:, 1]]
        - seed_detected_xy[detection_pairs[:, 0]]
    )
    catalog_lengths = np.linalg.norm(catalog_vectors, axis=1)
    detection_lengths = np.linalg.norm(detection_vectors, axis=1)

    pair_catalog_indices, pair_detection_indices = np.where(
        (catalog_lengths[:, None] > 12.0)
        & (detection_lengths[None, :] >= catalog_lengths[:, None] * 0.7)
        & (detection_lengths[None, :] <= catalog_lengths[:, None] * 1.3)
    )
    if not len(pair_catalog_indices):
        raise ValueError("No plausible star-pair patterns were found to align.")

    reference_pixel = np.array(
        [(image.data.shape[1] - 1) / 2, (image.data.shape[0] - 1) / 2]
    )
    score_count = min(80, len(brightness_order))
    candidate_models: list[
        tuple[int, float, float, int, np.ndarray, str]
    ] = []
    detection_tree = cKDTree(detected_xy)
    triangle_executor = ThreadPoolExecutor(max_workers=1)
    triangle_future = triangle_executor.submit(
        _triangle_alignment_candidates,
        catalog_xy,
        detected_xy,
        seed_catalog_indices,
        brightness_order[:score_count],
        image.data.shape,
        target_offset,
        target_pixel_xy,
    )

    for reflection in (1, -1):
        vectors = catalog_vectors[pair_catalog_indices].copy()
        vectors[:, 0] *= reflection
        image_vectors = detection_vectors[pair_detection_indices]
        angles = np.arctan2(
            vectors[:, 0] * image_vectors[:, 1]
            - vectors[:, 1] * image_vectors[:, 0],
            np.sum(vectors * image_vectors, axis=1),
        )
        scales = (
            detection_lengths[pair_detection_indices]
            / catalog_lengths[pair_catalog_indices]
        )
        catalog_pair_starts = seed_catalog_indices[
            catalog_pairs[pair_catalog_indices, 0]
        ]
        detection_pair_starts = detection_pairs[pair_detection_indices, 0]

        for start in range(0, len(pair_catalog_indices), 1024):
            stop = min(start + 1024, len(pair_catalog_indices))
            sl = slice(start, stop)
            cosine = np.cos(angles[sl])
            sine = np.sin(angles[sl])
            reflected_x = catalog_xy[:score_count, 0] * reflection
            catalog_y = catalog_xy[:score_count, 1]
            transformed_x = scales[sl, None] * (
                cosine[:, None] * reflected_x[None, :]
                - sine[:, None] * catalog_y[None, :]
            )
            transformed_y = scales[sl, None] * (
                sine[:, None] * reflected_x[None, :]
                + cosine[:, None] * catalog_y[None, :]
            )

            seed_catalog = catalog_pair_starts[sl]
            seed_detection = detection_pair_starts[sl]
            translated_x = (
                seed_detected_xy[seed_detection, 0]
                - scales[sl]
                * (
                    cosine * catalog_xy[seed_catalog, 0] * reflection
                    - sine * catalog_xy[seed_catalog, 1]
                )
            )
            translated_y = (
                seed_detected_xy[seed_detection, 1]
                - scales[sl]
                * (
                    sine * catalog_xy[seed_catalog, 0] * reflection
                    + cosine * catalog_xy[seed_catalog, 1]
                )
            )
            plausible = (scales[sl] >= 0.7) & (scales[sl] <= 1.3)
            if target_pixel_xy is not None and target_offset is not None:
                target_x = target_offset[0] * reflection
                anchored_target_x = scales[sl] * (
                    cosine * target_x - sine * target_offset[1]
                )
                anchored_target_y = scales[sl] * (
                    sine * target_x + cosine * target_offset[1]
                )
                translated_x = target_pixel_xy[0] - anchored_target_x
                translated_y = target_pixel_xy[1] - anchored_target_y
            else:
                plausible &= (
                    (np.abs(translated_x - reference_pixel[0]) < image.data.shape[1] * 0.3)
                    & (np.abs(translated_y - reference_pixel[1]) < image.data.shape[0] * 0.3)
                )
            if not np.any(plausible):
                continue

            transformed_x = (
                transformed_x[plausible] + translated_x[plausible, None]
            )
            transformed_y = (
                transformed_y[plausible] + translated_y[plausible, None]
            )
            predicted = np.stack((transformed_x, transformed_y), axis=-1)
            height, width = image.data.shape
            inside = (
                (predicted[:, :, 0] >= 0)
                & (predicted[:, :, 0] < width)
                & (predicted[:, :, 1] >= 0)
                & (predicted[:, :, 1] < height)
            )
            distances, _ = detection_tree.query(
                predicted.reshape(-1, 2), distance_upper_bound=MATCH_TOLERANCE_PIXELS
            )
            distances = distances.reshape(predicted.shape[:2])
            distances[~inside] = np.inf
            inliers = distances <= MATCH_TOLERANCE_PIXELS
            counts = np.sum(inliers, axis=1)
            residual_sums = np.sum(np.where(inliers, distances**2, 0.0), axis=1)
            rms = np.sqrt(residual_sums / np.maximum(counts, 1))

            candidate_indices = np.flatnonzero(counts >= 3)
            if len(candidate_indices):
                candidate_indices = candidate_indices[
                    np.lexsort((rms[candidate_indices], -counts[candidate_indices]))[
                        :20
                    ]
                ]
                plausible_scales = scales[sl][plausible]
                plausible_angles = angles[sl][plausible]
                plausible_x = translated_x[plausible]
                plausible_y = translated_y[plausible]
                for candidate_index in candidate_indices:
                    candidate_models.append(
                        (
                            int(counts[candidate_index]),
                            float(rms[candidate_index]),
                            float(plausible_angles[candidate_index]),
                            reflection,
                            np.array(
                                [
                                    plausible_scales[candidate_index],
                                    plausible_x[candidate_index],
                                    plausible_y[candidate_index],
                                ]
                            ),
                            "pair-pattern",
                        )
                    )

    try:
        candidate_models.extend(triangle_future.result())
    finally:
        triangle_executor.shutdown(wait=True)

    if not candidate_models:
        raise ValueError(
            "Could not find a reliable star-pattern alignment. "
            "Check that the FITS header coordinates and pixel scale are correct."
        )

    candidate_models.sort(key=lambda model: (-model[0], model[1]))
    candidate_models = [
        model
        for method in ("pair-pattern", "triangle-pattern")
        for model in [
            candidate
            for candidate in candidate_models
            if candidate[5] == method
        ][:150]
    ]
    refined_models: list[
        tuple[
            int,
            float,
            float,
            float,
            float,
            int,
            np.ndarray,
            np.ndarray,
            np.ndarray,
            np.ndarray,
            str,
        ]
    ] = []
    seen_models: list[tuple[float, float, float, float, int, str]] = []
    refined_count_by_method = {"pair-pattern": 0, "triangle-pattern": 0}
    for _, _, angle, reflection, parameters, method in candidate_models:
        if refined_count_by_method[method] >= 20:
            continue
        scale, tx, ty = parameters
        normalized_angle = float(angle % (2 * np.pi))
        if any(
            prior_reflection == reflection
            and prior_method == method
            and abs(prior_scale - scale) < 0.015
            and min(
                abs(prior_angle - normalized_angle),
                2 * np.pi - abs(prior_angle - normalized_angle),
            )
            < np.deg2rad(1.5)
            and np.hypot(prior_tx - tx, prior_ty - ty) < 3.0
            for (
                prior_scale,
                prior_angle,
                prior_tx,
                prior_ty,
                prior_reflection,
                prior_method,
            )
            in seen_models
        ):
            continue
        seen_models.append(
            (scale, normalized_angle, tx, ty, reflection, method)
        )

        rotation = np.array(
            [
                [np.cos(angle), -np.sin(angle)],
                [np.sin(angle), np.cos(angle)],
            ]
        )
        matrix = scale * rotation @ np.diag([reflection, 1.0])
        translation = np.array([tx, ty])

        for _ in range(5):
            predicted = catalog_xy @ matrix.T + translation
            matched_catalog, matched_detection, residuals = _unique_matches(
                predicted,
                detected_xy,
                image.data.shape,
                tolerance=6.0,
            )
            if len(matched_catalog) < 3:
                break

            median_residual = float(np.median(residuals))
            mad = float(np.median(np.abs(residuals - median_residual)))
            robust_limit = min(
                MATCH_TOLERANCE_PIXELS,
                max(1.5, median_residual + 3.0 * 1.4826 * mad),
            )
            inliers = residuals <= robust_limit
            if np.count_nonzero(inliers) < 3:
                break
            fit_catalog_xy = catalog_xy[matched_catalog[inliers]]
            fit_detected_xy = detected_xy[matched_detection[inliers]]
            if target_pixel_xy is not None and target_offset is not None:
                non_target = (
                    matched_catalog[inliers] != target_index
                    if target_index is not None
                    else np.ones(np.count_nonzero(inliers), dtype=bool)
                )
                fit_catalog_xy = np.vstack(
                    (fit_catalog_xy[non_target], target_offset)
                )
                fit_detected_xy = np.vstack(
                    (fit_detected_xy[non_target], target_pixel_xy)
                )
            try:
                matrix, translation, scale, angle = _similarity_transform(
                    fit_catalog_xy,
                    fit_detected_xy,
                    reflection,
                )
            except ValueError:
                break
            if not 0.7 <= scale <= 1.3:
                break
            if target_pixel_xy is not None and target_offset is not None:
                translation = target_pixel_xy - matrix @ target_offset

        predicted = catalog_xy @ matrix.T + translation
        matched_catalog, matched_detection, residuals = _unique_matches(
            predicted,
            detected_xy,
            image.data.shape,
            tolerance=MATCH_TOLERANCE_PIXELS,
        )
        if len(matched_catalog) >= 3:
            instrumental_magnitudes = -2.5 * np.log10(
                detected_sources.flux[matched_detection]
            )
            magnitude_offsets = (
                stars.magnitudes[matched_catalog] - instrumental_magnitudes
            )
            photometric_zero_point = float(np.median(magnitude_offsets))
            photometric_scatter = float(
                1.4826
                * np.median(np.abs(magnitude_offsets - photometric_zero_point))
            )
            refined_models.append(
                (
                    len(matched_catalog),
                    float(np.sqrt(np.mean(residuals**2))),
                    photometric_scatter,
                    photometric_zero_point,
                    angle,
                    reflection,
                    matrix,
                    translation,
                    matched_catalog,
                    matched_detection,
                    method,
                )
            )
            refined_count_by_method[method] += 1

    if not refined_models:
        raise ValueError(
            "A star-pattern candidate was found, but fewer than three unique "
            "catalog-to-image matches could be confirmed."
        )

    reliable_models = [model for model in refined_models if model[0] >= 6]
    if not reliable_models:
        raise ValueError(
            "Fewer than six catalog stars matched image detections. "
            "The FITS overlay is omitted rather than showing an unreliable alignment."
        )

    def candidate_score(model) -> tuple[float, float, int]:
        match_count, pixel_rms, magnitude_scatter = model[:3]
        target_penalty = 0.0
        if target_index is not None and target_index not in model[8]:
            target_xy = catalog_xy[target_index] @ model[6].T + model[7]
            target_distance = float(
                np.min(np.linalg.norm(detected_xy - target_xy, axis=1))
            )
            target_penalty = 1.5 + 0.1 * min(target_distance, 20.0)
        return (
            magnitude_scatter
            + 0.1 * pixel_rms
            + 0.15 * max(0, 12 - match_count)
            + target_penalty,
            pixel_rms,
            -match_count,
        )

    best_by_method = {
        method: min(
            (model for model in reliable_models if model[10] == method),
            key=candidate_score,
        )
        for method in ("pair-pattern", "triangle-pattern")
        if any(model[10] == method for model in reliable_models)
    }
    methods_agree = False
    if len(best_by_method) == 2:
        pair_model = best_by_method["pair-pattern"]
        triangle_model = best_by_method["triangle-pattern"]
        pair_xy = catalog_xy @ pair_model[6].T + pair_model[7]
        triangle_xy = catalog_xy @ triangle_model[6].T + triangle_model[7]
        height, width = image.data.shape
        pair_inside = (
            (pair_xy[:, 0] >= 0)
            & (pair_xy[:, 0] < width)
            & (pair_xy[:, 1] >= 0)
            & (pair_xy[:, 1] < height)
        )
        triangle_inside = (
            (triangle_xy[:, 0] >= 0)
            & (triangle_xy[:, 0] < width)
            & (triangle_xy[:, 1] >= 0)
            & (triangle_xy[:, 1] < height)
        )
        shared_inside = pair_inside & triangle_inside
        if np.count_nonzero(shared_inside) >= 6:
            model_separations = np.linalg.norm(
                pair_xy[shared_inside] - triangle_xy[shared_inside],
                axis=1,
            )
            target_reference = (
                target_offset
                if target_offset is not None
                else np.zeros(2, dtype=float)
            )
            target_separation = float(
                np.linalg.norm(
                    (pair_model[6] @ target_reference + pair_model[7])
                    - (triangle_model[6] @ target_reference + triangle_model[7])
                )
            )
            methods_agree = (
                float(np.median(model_separations)) <= 2.5
                and float(np.percentile(model_separations, 90)) <= 5.0
                and target_separation <= 4.0
            )
    def make_alignment(model, method_name: str) -> ImageAlignment:
        (
            _,
            _,
            photometric_scatter,
            photometric_zero_point,
            angle,
            reflection,
            matrix,
            translation,
            matched_catalog,
            matched_detection,
            _,
        ) = model
        predicted_xy = catalog_xy @ matrix.T + translation
        residuals = np.linalg.norm(
            predicted_xy[matched_catalog] - detected_xy[matched_detection],
            axis=1,
        )
        fitted_pixel_scale = image.pixel_scale_arcsec / np.linalg.norm(matrix[0])
        return ImageAlignment(
            catalog_xy=predicted_xy,
            detected_xy=detected_xy,
            detected_flux=detected_sources.flux,
            matched_catalog_indices=matched_catalog,
            matched_detection_indices=matched_detection,
            residuals=residuals,
            matrix=matrix,
            translation=translation,
            rotation_degrees=float(np.rad2deg(angle) % 360.0),
            pixel_scale_arcsec=float(fitted_pixel_scale),
            reflection=reflection,
            photometric_zero_point=photometric_zero_point,
            photometric_scatter=photometric_scatter,
            target_matched=(
                target_index is not None and target_index in matched_catalog
            ),
            target_pixel_xy=target_pixel_xy,
            methods_agree=methods_agree,
            method=method_name,
        )

    options: dict[str, ImageAlignment] = {}
    if "pair-pattern" in best_by_method:
        options["Pair patterns"] = make_alignment(
            best_by_method["pair-pattern"],
            "Pair-pattern candidate",
        )
    if "triangle-pattern" in best_by_method:
        options["Triangle patterns"] = make_alignment(
            best_by_method["triangle-pattern"],
            "Triangle-pattern candidate",
        )
    if methods_agree:
        consensus_model = min(best_by_method.values(), key=candidate_score)
        options["Consensus"] = make_alignment(
            consensus_model,
            "Pair + triangle consensus",
        )
        default_choice = "Consensus"
    else:
        default_choice = "None"

    return AlignmentResults(options=options, default_choice=default_choice)


def _filter_stars(stars: StarField, magnitude_limit: float) -> StarField:
    visible = stars.magnitudes <= magnitude_limit
    return StarField(
        ra_deg=stars.ra_deg[visible],
        dec_deg=stars.dec_deg[visible],
        magnitudes=stars.magnitudes[visible],
        source=stars.source,
        magnitude_name=stars.magnitude_name,
        color_index=stars.color_index[visible] if stars.color_index is not None else None,
        color_name=stars.color_name,
        names=(
            tuple(name for name, keep in zip(stars.names, visible) if keep)
            if stars.names is not None
            else None
        ),
        variability_types=(
            tuple(value for value, keep in zip(stars.variability_types, visible) if keep)
            if stars.variability_types is not None
            else None
        ),
    )


def _star_tooltip(stars: StarField, index: int) -> str:
    lines = []
    if stars.names and stars.names[index]:
        lines.append(stars.names[index])
    lines.append(f"{stars.magnitude_name} = {stars.magnitudes[index]:.2f}")
    if (
        stars.color_index is not None
        and np.isfinite(stars.color_index[index])
        and stars.color_name
    ):
        lines.append(f"{stars.color_name} = {stars.color_index[index]:.2f}")
    if stars.variability_types and stars.variability_types[index]:
        lines.append(stars.variability_types[index])
    return "\n".join(lines)


def _attach_hover(
    figure,
    ax,
    artist,
    tooltip_for_index,
) -> None:
    annotation = ax.annotate(
        "",
        xy=(0, 0),
        xytext=(12, 12),
        textcoords="offset points",
        bbox={"boxstyle": "round", "fc": "white", "alpha": 0.95},
        arrowprops={"arrowstyle": "->"},
        zorder=10,
    )
    annotation.set_visible(False)

    def show_tooltip(event) -> None:
        if event.inaxes is not ax:
            if annotation.get_visible():
                annotation.set_visible(False)
                figure.canvas.draw_idle()
            return
        contains, details = artist.contains(event)
        indices = details.get("ind")
        if not contains or indices is None or len(indices) == 0:
            if annotation.get_visible():
                annotation.set_visible(False)
                figure.canvas.draw_idle()
            return

        offsets = artist.get_offsets()
        candidates = np.asarray(indices, dtype=int)
        cursor = np.array([event.x, event.y])
        pixels = ax.transData.transform(np.asarray(offsets)[candidates])
        index = int(candidates[np.argmin(np.sum((pixels - cursor) ** 2, axis=1))])
        annotation.xy = offsets[index]
        annotation.set_text(tooltip_for_index(index))
        annotation.set_visible(True)
        figure.canvas.draw_idle()

    figure.canvas.mpl_connect("motion_notify_event", show_tooltip)


def _plot_finder_chart(
    figure,
    ax,
    stars: StarField,
    chart_center: SkyCoord,
    target_coord: SkyCoord,
    field_radius_arcmin: float,
    target_info: dict[str, str] | None = None,
) -> None:
    coordinates = SkyCoord(stars.ra_deg * u.deg, stars.dec_deg * u.deg)
    east, north = chart_center.spherical_offsets_to(coordinates)
    sizes = np.clip((MAGNITUDE_LIMIT - stars.magnitudes) * 15, 8, 180)
    color_values = stars.color_index
    if color_values is not None and np.isfinite(color_values).any():
        color_map = plt.get_cmap("RdYlBu_r").copy()
        color_map.set_bad("#555555")
        star_artist = ax.scatter(
            east.to_value(u.arcmin),
            north.to_value(u.arcmin),
            s=sizes,
            c=np.ma.masked_invalid(color_values),
            cmap=color_map,
            edgecolors="black",
            linewidths=0.25,
            alpha=0.9,
            label=f"Catalog stars ({stars.magnitude_name} magnitude)",
        )
    else:
        star_artist = ax.scatter(
            east.to_value(u.arcmin),
            north.to_value(u.arcmin),
            s=sizes,
            color="black",
            alpha=0.85,
            label=f"Catalog stars ({stars.magnitude_name} magnitude)",
        )
    _attach_hover(
        figure,
        ax,
        star_artist,
        lambda index: _star_tooltip(stars, index),
    )
    if stars.variability_types is not None:
        variable_indices = np.array(
            [
                index
                for index, variability in enumerate(stars.variability_types)
                if variability
            ],
            dtype=int,
        )
        if len(variable_indices):
            variable_artist = ax.scatter(
                east.to_value(u.arcmin)[variable_indices],
                north.to_value(u.arcmin)[variable_indices],
                marker="D",
                s=42,
                facecolors="none",
                edgecolors="magenta",
                linewidths=1.1,
                label="VSX variable",
                zorder=4,
            )
            _attach_hover(
                figure,
                ax,
                variable_artist,
                lambda index: _star_tooltip(
                    stars, int(variable_indices[index])
                ),
            )

    target_east, target_north = chart_center.spherical_offsets_to(target_coord)
    target_artist = ax.scatter(
        target_east.to_value(u.arcmin),
        target_north.to_value(u.arcmin),
        color="red",
        marker="x",
        s=160,
        label=TARGET_NAME,
    )
    target_lines = [TARGET_NAME, f"RA {target_coord.ra.deg:.5f}°, Dec {target_coord.dec.deg:.5f}°"]
    if target_info:
        variability = target_info.get("type")
        if variability:
            target_lines.append(f"Variability: {variability}")
        if target_info.get("max_magnitude"):
            target_lines.append(f"Maximum: {target_info['max_magnitude']}")
        if target_info.get("min_magnitude"):
            target_lines.append(f"Minimum: {target_info['min_magnitude']}")
        if target_info.get("period"):
            target_lines.append(f"Period: {target_info['period']} d")
    _attach_hover(
        figure,
        ax,
        target_artist,
        lambda index: "\n".join(target_lines) if index == 0 else "",
    )

    ax.set_title(f"{stars.source} reference chart")
    ax.set_xlabel("East offset (arcmin)")
    ax.set_ylabel("North offset (arcmin)")
    ax.set_xlim(field_radius_arcmin, -field_radius_arcmin)
    ax.set_ylim(-field_radius_arcmin, field_radius_arcmin)
    ax.grid(True, linestyle="--", alpha=0.5)
    ax.legend()


def _plot_aligned_fits(
    figure,
    ax,
    image: FitsImage,
    stars: StarField,
    target_coord: SkyCoord,
    alignment: ImageAlignment,
    display_min: float = FITS_DISPLAY_MIN,
    display_max: float = FITS_DISPLAY_MAX,
    flip_horizontal: bool = False,
    flip_vertical: bool = False,
) -> None:
    _plot_fits_pixels(
        ax,
        image,
        display_min,
        display_max,
        flip_horizontal,
        flip_vertical,
    )
    inside = (
        (alignment.catalog_xy[:, 0] >= 0)
        & (alignment.catalog_xy[:, 0] < image.data.shape[1])
        & (alignment.catalog_xy[:, 1] >= 0)
        & (alignment.catalog_xy[:, 1] < image.data.shape[0])
    )
    matched_catalog_mask = np.zeros(len(stars.ra_deg), dtype=bool)
    matched_catalog_mask[alignment.matched_catalog_indices] = True
    unconfirmed_indices = np.flatnonzero(inside & ~matched_catalog_mask)
    matched_visible_indices = np.flatnonzero(inside & matched_catalog_mask)
    unconfirmed_artist = ax.scatter(
        alignment.catalog_xy[unconfirmed_indices, 0],
        alignment.catalog_xy[unconfirmed_indices, 1],
        s=22,
        facecolors="none",
        edgecolors="white",
        linewidths=0.7,
        alpha=0.35,
        label="Catalog only (not detected)",
    )
    matched_catalog_artist = ax.scatter(
        alignment.catalog_xy[matched_visible_indices, 0],
        alignment.catalog_xy[matched_visible_indices, 1],
        s=72,
        facecolors="none",
        edgecolors="orange",
        linewidths=1.2,
        label="Catalog stars matched to image",
    )
    matched_detection_by_catalog = {
        int(catalog_index): int(detection_index)
        for catalog_index, detection_index in zip(
            alignment.matched_catalog_indices,
            alignment.matched_detection_indices,
        )
    }

    def catalog_tooltip(catalog_index: int) -> str:
        lines = [_star_tooltip(stars, catalog_index)]
        detection_index = matched_detection_by_catalog.get(catalog_index)
        if detection_index is not None:
            flux = alignment.detected_flux[detection_index]
            estimated_magnitude = (
                -2.5 * np.log10(flux) + alignment.photometric_zero_point
            )
            magnitude_difference = estimated_magnitude - stars.magnitudes[catalog_index]
            lines.extend(
                (
                    f"FITS relative {stars.magnitude_name} = {estimated_magnitude:.2f}",
                    f"FITS - catalog {stars.magnitude_name} = {magnitude_difference:+.2f}",
                )
            )
        return "\n".join(lines)

    _attach_hover(
        figure,
        ax,
        unconfirmed_artist,
        lambda index: catalog_tooltip(int(unconfirmed_indices[index])),
    )
    _attach_hover(
        figure,
        ax,
        matched_catalog_artist,
        lambda index: catalog_tooltip(int(matched_visible_indices[index])),
    )

    catalog_indices = alignment.matched_catalog_indices
    detection_indices = alignment.matched_detection_indices
    matched_catalog_xy = alignment.catalog_xy[catalog_indices]
    matched_detection_xy = alignment.detected_xy[detection_indices]
    for catalog_xy, detected_xy in zip(matched_catalog_xy, matched_detection_xy):
        ax.plot(
            [catalog_xy[0], detected_xy[0]],
            [catalog_xy[1], detected_xy[1]],
            color="cyan",
            linewidth=0.8,
            alpha=0.8,
        )
    ax.scatter(
        matched_detection_xy[:, 0],
        matched_detection_xy[:, 1],
        marker="+",
        s=70,
        color="cyan",
        label="Detected/matched sources",
    )

    if alignment.target_pixel_xy is not None:
        target_xy = alignment.target_pixel_xy
    else:
        east, north = image.center.spherical_offsets_to(target_coord)
        target_offset = np.array(
            [
                east.to_value(u.arcsec) / image.pixel_scale_arcsec,
                north.to_value(u.arcsec) / image.pixel_scale_arcsec,
            ]
        )
        target_xy = alignment.matrix @ target_offset + alignment.translation
    target_label = (
        f"{TARGET_NAME} (known pixel)"
        if alignment.target_pixel_xy is not None
        else TARGET_NAME
    )
    ax.scatter(
        target_xy[0],
        target_xy[1],
        color="red",
        marker="x",
        s=140,
        label=target_label,
    )
    confidence = (
        "low confidence"
        if (
            not alignment.methods_agree
            or len(catalog_indices) < 8
            or alignment.photometric_scatter > 1.0
            or float(np.sqrt(np.mean(alignment.residuals**2))) > 1.5
        )
        else "matched"
    )
    target_status = (
        "host star matched"
        if alignment.target_matched and alignment.methods_agree
        else (
            "host candidate (single method)"
            if alignment.target_matched
            else "host position unconfirmed"
        )
    )
    anchor_status = (
        f"; known host pixel ({target_xy[0]:.0f}, {target_xy[1]:.0f})"
        if alignment.target_pixel_xy is not None
        else ""
    )
    ax.set_title(
        f"FITS alignment: {len(catalog_indices)} stars ({confidence})\n"
        f"Method: {alignment.method}; "
        f"Scale {alignment.pixel_scale_arcsec:.2f} arcsec/pixel, "
        f"rotation {alignment.rotation_degrees:.1f}°; "
        f"relative-{stars.magnitude_name} scatter "
        f"{alignment.photometric_scatter:.2f} mag; "
        f"{target_status}{anchor_status}\n"
        f"Pixel display: {display_min:g}–{display_max:g}"
    )
    ax.set_xlabel("Image X (pixels)")
    ax.set_ylabel("Image Y (pixels)")
    ax.legend(loc="upper right", fontsize="small")


def _plot_unaligned_fits(
    ax,
    image: FitsImage,
    reason: str,
    display_min: float = FITS_DISPLAY_MIN,
    display_max: float = FITS_DISPLAY_MAX,
    flip_horizontal: bool = False,
    flip_vertical: bool = False,
) -> None:
    _plot_fits_pixels(
        ax,
        image,
        display_min,
        display_max,
        flip_horizontal,
        flip_vertical,
    )
    ax.set_title(
        f"No FITS overlay\n{reason}\n"
        f"Pixel display: {display_min:g}–{display_max:g}"
    )
    ax.set_xlabel("Image X (pixels)")
    ax.set_ylabel("Image Y (pixels)")


def parse_display_limits(minimum_text: str, maximum_text: str) -> tuple[float, float]:
    try:
        display_min = float(minimum_text)
        display_max = float(maximum_text)
    except ValueError as error:
        raise ValueError("Display limits must be valid numbers.") from error
    if (
        not np.isfinite(display_min)
        or not np.isfinite(display_max)
        or display_min >= display_max
    ):
        raise ValueError("Display limits must be finite, with Min < Max.")
    return display_min, display_max


def _plot_fits_pixels(
    ax,
    image: FitsImage,
    display_min: float = FITS_DISPLAY_MIN,
    display_max: float = FITS_DISPLAY_MAX,
    flip_horizontal: bool = False,
    flip_vertical: bool = False,
) -> None:
    color_map = LinearSegmentedColormap.from_list(
        "fits_blue_to_yellow", ("#000058", "yellow")
    )
    color_map.set_under("#000058")
    color_map.set_over("yellow")
    color_map.set_bad("black")
    ax.imshow(
        image.data,
        origin="lower",
        cmap=color_map,
        vmin=display_min,
        vmax=display_max,
        interpolation="nearest",
    )
    height, width = image.data.shape
    ax.set_xlim(
        (width - 0.5, -0.5) if flip_horizontal else (-0.5, width - 0.5)
    )
    ax.set_ylim(
        (height - 0.5, -0.5) if flip_vertical else (-0.5, height - 0.5)
    )


def main() -> None:
    global TARGET_NAME
    parser = argparse.ArgumentParser(description="Create a star chart and align it to FITS.")
    parser.add_argument(
        "--target",
        help="Target name; if omitted, the program prompts for it.",
    )
    parser.add_argument(
        "--fits",
        metavar="PATH",
        help="FITS image to align with the star chart (a file picker opens if omitted).",
    )
    parser.add_argument(
        "--no-fits",
        action="store_true",
        help="Create only the finder chart without opening a FITS file picker.",
    )
    args = parser.parse_args()
    entered_name = args.target
    if entered_name is None:
        try:
            entered_name = input(f"Target name [{TARGET_NAME}]: ")
        except (EOFError, OSError) as error:
            raise SystemExit(
                "Could not read a target name from standard input. "
                "Run interactively or provide --target TARGET."
            ) from error
        except KeyboardInterrupt:
            raise SystemExit("\nTarget entry cancelled.") from None

    if args.target is not None and not entered_name.strip():
        parser.error("--target cannot be blank.")

    if entered_name.strip():
        TARGET_NAME = entered_name.strip()
    SERVER_STATUS_PARAMS["AAVSO VSX"]["ident"] = TARGET_NAME
    print_server_statuses()

    fits_path = args.fits
    if fits_path is None and not args.no_fits:
        fits_path = choose_fits_file()
    image = load_fits_image(fits_path) if fits_path else None

    target_info = None
    try:
        target_info = query_vsx_target(TARGET_NAME)
    except (
        requests.exceptions.RequestException,
        ET.ParseError,
        ValueError,
    ) as error:
        print(f"VSX target details unavailable ({error}).")

    print(f"Resolving coordinates for {TARGET_NAME}...")
    try:
        target_coord = resolve_target(TARGET_NAME, target_info)
    except CatalogLookupError as error:
        raise SystemExit(str(error)) from error
    chart_center = image.center if image is not None else target_coord
    print(
        f"Chart center: RA {chart_center.ra.deg:.4f}, "
        f"DEC {chart_center.dec.deg:.4f}"
    )

    print("Searching for background stars...")
    field_radius_arcmin = FOV_ARCMIN / 2.0
    if image is not None:
        height, width = image.data.shape
        half_diagonal = np.hypot(width, height) * image.pixel_scale_arcsec / 120.0
        field_radius_arcmin = max(field_radius_arcmin, half_diagonal)

    if image is not None:
        figure, (chart_ax, image_ax) = plt.subplots(1, 2, figsize=(14, 7))
    else:
        figure = plt.figure(figsize=(9, 8))
        chart_ax = figure.add_subplot(1, 1, 1)
        image_ax = None

    figure.subplots_adjust(left=0.2, bottom=0.22, right=0.98, top=0.9)
    figure.suptitle(f"{TARGET_NAME}: reference chart")
    source_axes = figure.add_axes([0.025, 0.08, 0.15, 0.18])
    source_toggle = RadioButtons(
        source_axes,
        ("AAVSO", "NextFinder", LOCAL_GAIA_SOURCE),
        active=1,
    )
    source_axes.set_title("Reference source", fontsize=9)
    alignment_selector = None
    if image_ax is not None:
        alignment_axes = figure.add_axes([0.025, 0.34, 0.16, 0.38])
        alignment_selector = RadioButtons(
            alignment_axes,
            ("Consensus", "Pair patterns", "Triangle patterns", "None"),
            active=3,
        )
        alignment_axes.set_title("FITS alignment", fontsize=9)
        display_min_axes = figure.add_axes([0.22, 0.115, 0.1, 0.045])
        display_max_axes = figure.add_axes([0.35, 0.115, 0.1, 0.045])
        apply_display_axes = figure.add_axes([0.48, 0.115, 0.09, 0.045])
        reset_display_axes = figure.add_axes([0.59, 0.115, 0.09, 0.045])
        flip_horizontal_axes = figure.add_axes([0.71, 0.115, 0.12, 0.045])
        flip_vertical_axes = figure.add_axes([0.85, 0.115, 0.12, 0.045])
        display_min_input = TextBox(
            display_min_axes, "Min", initial=f"{FITS_DISPLAY_MIN:g}"
        )
        display_max_input = TextBox(
            display_max_axes, "Max", initial=f"{FITS_DISPLAY_MAX:g}"
        )
        apply_display_button = Button(apply_display_axes, "Apply")
        reset_display_button = Button(reset_display_axes, "Reset")
        flip_horizontal_button = Button(flip_horizontal_axes, "Flip H: Off")
        flip_vertical_button = Button(flip_vertical_axes, "Flip V: Off")
    else:
        display_min_input = None
        display_max_input = None
        apply_display_button = None
        reset_display_button = None
        flip_horizontal_button = None
        flip_vertical_button = None
    status = figure.text(
        0.2,
        0.04,
        "Hover over stars for catalog details.",
        fontsize=9,
        va="bottom",
    )
    chart_cache: dict[str, StarField] = {}
    alignment_cache: dict[str, AlignmentResults | None] = {}
    alignment_errors: dict[str, str] = {}
    alignment_context: dict[str, object] = {
        "source": "NextFinder",
        "stars": None,
        "results": None,
    }
    selected_alignment = {"value": "None"}
    display_limits = {
        "min": float(FITS_DISPLAY_MIN),
        "max": float(FITS_DISPLAY_MAX),
    }
    image_flips = {"horizontal": False, "vertical": False}

    def render_alignment(choice: str) -> str:
        if image_ax is None or image is None:
            return ""
        image_ax.clear()
        stars = alignment_context["stars"]
        results = alignment_context["results"]
        source = str(alignment_context["source"])
        if not isinstance(stars, StarField):
            _plot_unaligned_fits(
                image_ax,
                image,
                "No reference catalog selected.",
                display_limits["min"],
                display_limits["max"],
                image_flips["horizontal"],
                image_flips["vertical"],
            )
            message = "No catalog alignment selected."
        elif choice == "None":
            _plot_unaligned_fits(
                image_ax,
                image,
                "Catalog overlay disabled.",
                display_limits["min"],
                display_limits["max"],
                image_flips["horizontal"],
                image_flips["vertical"],
            )
            message = "Catalog overlay disabled."
        elif not isinstance(results, AlignmentResults):
            reason = alignment_errors.get(source, "No alignment results available.")
            _plot_unaligned_fits(
                image_ax,
                image,
                reason,
                display_limits["min"],
                display_limits["max"],
                image_flips["horizontal"],
                image_flips["vertical"],
            )
            message = reason
        elif choice not in results.options:
            _plot_unaligned_fits(
                image_ax,
                image,
                f"{choice} result is unavailable for this catalog.",
                display_limits["min"],
                display_limits["max"],
                image_flips["horizontal"],
                image_flips["vertical"],
            )
            message = f"{choice} result unavailable."
        else:
            alignment_stars = _filter_stars(
                stars, ALIGNMENT_MAGNITUDE_LIMIT
            )
            alignment = results.options[choice]
            _plot_aligned_fits(
                figure,
                image_ax,
                image,
                alignment_stars,
                target_coord,
                alignment,
                display_limits["min"],
                display_limits["max"],
                image_flips["horizontal"],
                image_flips["vertical"],
            )
            message = (
                f"{len(alignment.matched_catalog_indices)} image matches; "
                f"{alignment.method}; "
                f"relative-{stars.magnitude_name} scatter "
                f"{alignment.photometric_scatter:.2f} mag; "
                f"host "
                f"{'confirmed' if alignment.target_matched and alignment.methods_agree else 'unconfirmed'}"
            )

        source_note = (
            (
                "\nNextFinder-style view: Gaia DR3 + AAVSO VSX public catalogues "
                "(not the private NextAstro cache)."
                if source == "NextFinder"
                else (
                    "\nLocal Gaia EDR3 data from the GRAPPA3E catalogue."
                    if source == LOCAL_GAIA_SOURCE
                    else "\nAAVSO reference field from VSP."
                )
            )
        )
        if isinstance(stars, StarField):
            status.set_text(
                f"{stars.source} · {len(stars.ra_deg)} stars. Hover for magnitude, "
                f"colour and variability. {message} {source_note}"
            )
        else:
            status.set_text(message)
        figure.canvas.draw_idle()
        return message

    def apply_display_limits(_event=None) -> None:
        _ = _event
        if display_min_input is None or display_max_input is None:
            return
        try:
            display_min, display_max = parse_display_limits(
                display_min_input.text,
                display_max_input.text,
            )
        except ValueError as error:
            status.set_color("red")
            status.set_text(str(error))
            figure.canvas.draw_idle()
            return

        display_limits.update(min=display_min, max=display_max)
        status.set_color("black")
        render_alignment(selected_alignment["value"])

    def reset_display_limits(_event=None) -> None:
        _ = _event
        if display_min_input is None or display_max_input is None:
            return
        display_min_input.set_val(f"{FITS_DISPLAY_MIN:g}")
        display_max_input.set_val(f"{FITS_DISPLAY_MAX:g}")
        apply_display_limits()

    def toggle_image_flip(direction: str) -> None:
        image_flips[direction] = not image_flips[direction]
        button = (
            flip_horizontal_button
            if direction == "horizontal"
            else flip_vertical_button
        )
        if button is not None:
            button.label.set_text(
                f"Flip {'H' if direction == 'horizontal' else 'V'}: "
                f"{'On' if image_flips[direction] else 'Off'}"
            )
        render_alignment(selected_alignment["value"])

    def toggle_horizontal_flip(_event=None) -> None:
        _ = _event
        toggle_image_flip("horizontal")

    def toggle_vertical_flip(_event=None) -> None:
        _ = _event
        toggle_image_flip("vertical")

    def on_alignment_selected(choice: str) -> None:
        selected_alignment["value"] = choice
        render_alignment(choice)

    if alignment_selector is not None:
        alignment_selector.on_clicked(on_alignment_selected)
    if apply_display_button is not None:
        apply_display_button.on_clicked(apply_display_limits)
    if reset_display_button is not None:
        reset_display_button.on_clicked(reset_display_limits)
    if flip_horizontal_button is not None:
        flip_horizontal_button.on_clicked(toggle_horizontal_flip)
    if flip_vertical_button is not None:
        flip_vertical_button.on_clicked(toggle_vertical_flip)

    def show_source(source: str) -> None:
        chart_ax.clear()
        if image_ax is not None:
            image_ax.clear()
        status.set_text(f"Loading {source} chart...")
        figure.canvas.draw_idle()
        try:
            if source not in chart_cache:
                chart_cache[source] = query_reference_field(
                    source,
                    chart_center,
                    radius=field_radius_arcmin * u.arcmin,
                    magnitude_limit=MAGNITUDE_LIMIT,
                )
            stars = chart_cache[source]
        except (
            CatalogLookupError,
            requests.exceptions.RequestException,
            OSError,
            TimeoutError,
            ValueError,
            KeyError,
        ) as error:
            chart_ax.text(
                0.5,
                0.5,
                f"{source} chart unavailable\n{error}",
                ha="center",
                va="center",
                transform=chart_ax.transAxes,
                wrap=True,
            )
            chart_ax.set_axis_off()
            status.set_text(
                "The coordinates are unchanged. Choose the other source or retry later."
            )
            if image_ax is not None and image is not None:
                alignment_context.update(
                    source=source,
                    stars=None,
                    results=None,
                )
                _plot_unaligned_fits(
                    image_ax,
                    image,
                    "Catalog query failed.",
                    display_limits["min"],
                    display_limits["max"],
                    image_flips["horizontal"],
                    image_flips["vertical"],
                )
            figure.canvas.draw_idle()
            print(f"{source} chart query failed: {error}")
            return

        chart_ax.set_axis_on()
        chart_stars = _filter_stars(stars, MAGNITUDE_LIMIT)
        _plot_finder_chart(
            figure,
            chart_ax,
            chart_stars,
            chart_center,
            target_coord,
            field_radius_arcmin,
            target_info,
        )

        alignment_context.update(
            source=source,
            stars=stars,
            results=None,
        )
        if image_ax is not None and image is not None:
            if source not in alignment_cache:
                try:
                    alignment_stars = _filter_stars(
                        stars, ALIGNMENT_MAGNITUDE_LIMIT
                    )
                    alignment_cache[source] = align_catalog_to_image(
                        image,
                        alignment_stars,
                        target_coord,
                        KNOWN_TARGET_PIXEL_POSITIONS.get(Path(image.path).name),
                    )
                except ValueError as error:
                    alignment_cache[source] = None
                    alignment_errors[source] = (
                        f"FITS alignment unavailable: {error}"
                    )

            results = alignment_cache[source]
            alignment_context["results"] = results
            if results is not None and alignment_selector is not None:
                choice = results.default_choice
                selected_alignment["value"] = choice
                alignment_selector.eventson = False
                alignment_selector.set_active(
                    (
                        "Consensus",
                        "Pair patterns",
                        "Triangle patterns",
                        "None",
                    ).index(choice)
                )
                alignment_selector.eventson = True
            render_alignment(selected_alignment["value"])

        figure.canvas.draw_idle()

    source_toggle.on_clicked(show_source)
    show_source("NextFinder")
    plt.show()


if __name__ == "__main__":
    main()
