import argparse
import csv
import gzip
import math
import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from io import BytesIO, StringIO
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import requests
from astropy import units as u
from astropy.coordinates import SkyCoord
from astropy.coordinates.name_resolve import NameResolveError
from astropy.table import Table
from astroquery.gaia import Gaia
from matplotlib.widgets import Button, RadioButtons


TARGET_NAME = "WASP-43"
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
REFERENCE_CATALOG_TIMEOUT_SECONDS = 30
GAIA_AIP_TAP_URL = "https://gaia.aip.de/tap/sync"
NASA_EXOPLANET_ARCHIVE_URL = "https://exoplanetarchive.ipac.caltech.edu/TAP/sync"
EXOPLANET_EU_TAP_URL = "https://voparis-tap-planeto.obspm.fr/tap/sync"
PLANET_PARAMETER_PAGE_SIZE = 16
PLANET_ARCHIVE_TIMEOUT_SECONDS = 12
OPEN_EXOPLANET_CATALOGUE_URL = (
    "https://github.com/OpenExoplanetCatalogue/oec_gzip/raw/master/systems.xml.gz"
)
_ACTIVE_WIDGETS: list[object] = []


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


class CatalogLookupError(RuntimeError):
    pass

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


def _stars_from_table(table, magnitude_limit: float, source: str) -> StarField:
    ra_deg, dec_deg = _coordinates_in_degrees(table["ra"], table["dec"])
    magnitudes = _column_values(table["phot_g_mean_mag"]).astype(float)
    valid = (
        np.isfinite(ra_deg)
        & np.isfinite(dec_deg)
        & np.isfinite(magnitudes)
        & (magnitudes <= magnitude_limit)
    )
    color_index = (
        _column_values(table["phot_bp_mean_mag"]).astype(float)
        - _column_values(table["phot_rp_mean_mag"]).astype(float)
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
        ra_deg=ra_deg[valid],
        dec_deg=dec_deg[valid],
        magnitudes=magnitudes[valid],
        source=source,
        magnitude_name="G",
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
    stars = _stars_from_table(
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
        stars = _stars_from_table(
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
        return stars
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


def _attach_hover(figure, ax, artist, tooltip_for_index) -> None:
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
    target_lines = [
        TARGET_NAME,
        f"RA {target_coord.ra.deg:.5f}°, Dec {target_coord.dec.deg:.5f}°",
    ]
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
    ax.set_aspect("equal", adjustable="box")
    ax.grid(True, linestyle="--", alpha=0.5)
    ax.legend()


def _archive_query(source: str) -> list[dict[str, str]]:
    target = TARGET_NAME.replace("'", "''")
    if source == "NASA Exoplanet Archive":
        response = _get_planet_archive_response(
            source,
            NASA_EXOPLANET_ARCHIVE_URL,
            params={
                "query": (
                    "select * from pscomppars "
                    f"where hostname = '{target}' order by pl_name"
                ),
                "format": "json",
            },
            timeout=PLANET_ARCHIVE_TIMEOUT_SECONDS,
        )
        response.raise_for_status()
        payload = response.json()
        if not isinstance(payload, list) or any(
            not isinstance(row, dict) or "pl_name" not in row for row in payload
        ):
            raise ValueError("NASA Exoplanet Archive returned an unexpected response.")
        return [
            {str(key): _format_archive_value(value) for key, value in row.items()}
            for row in payload
        ]

    if source == "Exoplanet.eu":
        response = _get_planet_archive_response(
            source,
            EXOPLANET_EU_TAP_URL,
            params={
                "REQUEST": "doQuery",
                "LANG": "ADQL",
                "FORMAT": "csv",
                "QUERY": (
                    "SELECT * FROM exoplanet.epn_core "
                    f"WHERE star_name = '{target}'"
                ),
            },
            timeout=PLANET_ARCHIVE_TIMEOUT_SECONDS,
        )
        response.raise_for_status()
        reader = csv.DictReader(StringIO(response.text))
        if not reader.fieldnames or "target_name" not in reader.fieldnames:
            raise ValueError("Exoplanet.eu returned an unexpected CSV response.")
        return [
            {
                str(key): _format_archive_value(value)
                for key, value in row.items()
                if key is not None
            }
            for row in csv.DictReader(StringIO(response.text))
        ]

    if source == "Open Exoplanet Catalogue":
        response = _get_planet_archive_response(
            source,
            OPEN_EXOPLANET_CATALOGUE_URL,
            timeout=PLANET_ARCHIVE_TIMEOUT_SECONDS,
        )
        response.raise_for_status()
        catalogue = ET.fromstring(gzip.decompress(response.content))
        target_name = _normalize_catalogue_name(TARGET_NAME)
        records = []
        seen_planets = set()
        for star in catalogue.iter("star"):
            aliases = {
                _normalize_catalogue_name(name.text or "")
                for name in star.findall("name")
            }
            if target_name not in aliases:
                continue
            for planet in star.iter("planet"):
                if id(planet) in seen_planets:
                    continue
                seen_planets.add(id(planet))
                record = {"host": TARGET_NAME}
                for child in planet:
                    _flatten_catalogue_element(child, "", record)
                if record.get("name"):
                    record["planet"] = record["name"]
                records.append(record)
        return records

    raise ValueError(f"Unknown planetary-parameter archive: {source}")


def _get_planet_archive_response(source: str, url: str, **kwargs):
    try:
        response = requests.get(url, **kwargs)
        response.raise_for_status()
    except requests.exceptions.RequestException as error:
        response = error.response
        if response is not None and response.status_code is not None:
            print(
                f"{source} server status: REACHABLE "
                f"(HTTP {response.status_code}; request failed)"
            )
        else:
            print(f"{source} server status: OFFLINE ({type(error).__name__})")
        raise

    print(f"{source} server status: ONLINE (HTTP {response.status_code})")
    return response


def _normalize_catalogue_name(value: str) -> str:
    return re.sub(r"[^a-z0-9]", "", value.casefold())


def _flatten_catalogue_element(
    element: ET.Element, prefix: str, record: dict[str, str]
) -> None:
    key = f"{prefix}.{element.tag}" if prefix else element.tag
    value = (element.text or "").strip()
    if element.attrib:
        attributes = ", ".join(
            f"{name}={attribute_value}"
            for name, attribute_value in sorted(element.attrib.items())
        )
        value = f"{value} ({attributes})" if value else attributes
    if value:
        record[key] = value
    for child in element:
        _flatten_catalogue_element(child, key, record)


def _format_archive_value(value) -> str:
    if value is None:
        return ""
    if isinstance(value, float) and not np.isfinite(value):
        return ""
    return str(value).strip()


def _planet_parameter_rows(
    record: dict[str, str], source: str
) -> list[tuple[str, str, str]]:
    preferred = ("pl_name", "target_name", "name", "hostname", "star_name")
    keys = [key for key in preferred if record.get(key)]
    keys.extend(
        sorted(
            key
            for key, value in record.items()
            if value and key not in keys
        )
    )
    comments = {
        "pl_name": "Planet designation used by the NASA Exoplanet Archive.",
        "target_name": "Planet designation used by the archive.",
        "hostname": "Name of the planet-hosting star.",
        "star_name": "Name of the planet-hosting star.",
        "discoverymethod": "Method used to discover the planet.",
        "disc_year": "Year the planet was discovered.",
        "disc_facility": "Facility credited with the discovery.",
        "disc_telescope": "Telescope used for the discovery.",
        "disc_instrument": "Instrument used for the discovery.",
        "pl_orbper": "Orbital period, in days.",
        "pl_orbpererr1": "Upper uncertainty on the orbital period.",
        "pl_orbpererr2": "Lower uncertainty on the orbital period.",
        "pl_orbsmax": "Planetary orbital semi-major axis, in astronomical units.",
        "pl_orbeccen": "Orbital eccentricity.",
        "pl_orbincl": "Orbital inclination, in degrees.",
        "pl_bmassj": "Planet mass, in Jupiter masses.",
        "pl_bmasse": "Planet mass, in Earth masses.",
        "pl_radj": "Planet radius, in Jupiter radii.",
        "pl_rade": "Planet radius, in Earth radii.",
        "pl_dens": "Planet bulk density, in grams per cubic centimetre.",
        "pl_eqt": "Estimated equilibrium temperature, in kelvin.",
        "pl_insol": "Incident stellar flux relative to Earth.",
        "st_spectype": "Spectral type of the host star.",
        "st_teff": "Effective temperature of the host star, in kelvin.",
        "st_mass": "Mass of the host star, in solar masses.",
        "st_rad": "Radius of the host star, in solar radii.",
        "st_met": "Metallicity of the host star, in dex.",
        "st_logg": "Surface gravity of the host star, in log10(cgs).",
        "sy_dist": "Distance to the planetary system, in parsecs.",
        "sy_vmag": "Apparent visual magnitude of the host star.",
        "mass": "Planet mass; units or measurement type may be shown in the value.",
        "radius": "Planet radius; units or measurement type may be shown in the value.",
        "period": "Planet orbital period; units may be shown in the value.",
        "semimajoraxis": "Orbital semi-major axis; units may be shown in the value.",
        "eccentricity": "Orbital eccentricity.",
        "inclination": "Orbital inclination; units may be shown in the value.",
    }

    rows = []
    for key in keys:
        normalized_key = key.casefold().split(".")[-1]
        comment = comments.get(
            normalized_key,
            f"No parameter description was supplied by {source}.",
        )
        if normalized_key.endswith("err1"):
            comment = "Upper uncertainty for the associated measurement."
        elif normalized_key.endswith("err2"):
            comment = "Lower uncertainty for the associated measurement."
        rows.append((key.replace("_", " ").replace(".", " / "), record[key], comment))
    return rows


def main() -> None:
    global TARGET_NAME
    parser = argparse.ArgumentParser(description="Create an interactive star chart.")
    parser.add_argument(
        "--target",
        help="Target name; if omitted, the program prompts for it.",
    )
    args = parser.parse_args()
    entered_name = args.target
    if entered_name is None:
        entered_name = input(f"Target name [{TARGET_NAME}]: ")
    if entered_name.strip():
        TARGET_NAME = entered_name.strip()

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
    chart_center = target_coord
    print(
        f"Chart center: RA {chart_center.ra.deg:.4f}, "
        f"DEC {chart_center.dec.deg:.4f}"
    )

    print("Searching for background stars...")
    field_radius_arcmin = FOV_ARCMIN / 2.0
    figure = plt.figure(figsize=(9, 8))
    chart_ax = figure.add_subplot(1, 1, 1)
    figure.subplots_adjust(left=0.2, bottom=0.22, right=0.98, top=0.9)
    figure.suptitle(f"{TARGET_NAME}: reference chart")
    source_axes = figure.add_axes([0.025, 0.08, 0.15, 0.18])
    source_toggle = RadioButtons(
        source_axes,
        ("AAVSO", "NextFinder", LOCAL_GAIA_SOURCE),
        active=1,
    )
    source_axes.set_title("Reference source", fontsize=9)
    planet_data_button = Button(
        figure.add_axes([0.025, 0.29, 0.15, 0.06]),
        "Planet parameters",
    )
    _ACTIVE_WIDGETS.extend((source_toggle, planet_data_button))
    status = figure.text(
        0.2,
        0.04,
        "Hover over stars for catalog details.",
        fontsize=9,
        va="bottom",
    )
    chart_cache: dict[str, StarField] = {}
    planet_data_window: dict[str, object] = {}

    def open_planet_data_window(_event=None) -> None:
        _ = _event
        existing_figure = planet_data_window.get("figure")
        if existing_figure is not None and plt.fignum_exists(existing_figure.number):
            plt.figure(existing_figure.number)
            existing_figure.canvas.manager.show()
            return

        data_figure = plt.figure(figsize=(10, 8))
        data_figure.canvas.manager.set_window_title(
            f"{TARGET_NAME} planetary parameters"
        )
        data_figure.subplots_adjust(left=0.045, right=0.97, top=0.92, bottom=0.17)
        data_ax = data_figure.add_axes([0.045, 0.17, 0.92, 0.74])
        data_ax.set_axis_off()
        data_figure.suptitle(
            f"Planetary parameters for {TARGET_NAME}",
            fontsize=14,
        )

        nasa_button = Button(
            data_figure.add_axes([0.045, 0.06, 0.22, 0.07]),
            "NASA Exoplanet Archive",
        )
        exoplanet_eu_button = Button(
            data_figure.add_axes([0.27, 0.06, 0.16, 0.07]),
            "Exoplanet.eu",
        )
        open_exoplanet_button = Button(
            data_figure.add_axes([0.44, 0.06, 0.22, 0.07]),
            "Open Exoplanet Catalogue",
        )
        previous_planet_button = Button(
            data_figure.add_axes([0.67, 0.06, 0.125, 0.07]),
            "Previous planet",
        )
        next_planet_button = Button(
            data_figure.add_axes([0.80, 0.06, 0.11, 0.07]),
            "Next planet",
        )
        previous_page_button = Button(
            data_figure.add_axes([0.915, 0.06, 0.035, 0.07]),
            "<",
        )
        next_page_button = Button(
            data_figure.add_axes([0.955, 0.06, 0.035, 0.07]),
            ">",
        )
        planet_data_window.update(
            figure=data_figure,
            axes=data_ax,
            source="NASA Exoplanet Archive",
            records=[],
            planet_index=0,
            page_index=0,
            status="",
            archive_cache={},
            widgets=(
                nasa_button,
                exoplanet_eu_button,
                open_exoplanet_button,
                previous_planet_button,
                next_planet_button,
                previous_page_button,
                next_page_button,
            ),
        )
        _ACTIVE_WIDGETS.extend(planet_data_window["widgets"])

        def render_planet_parameters() -> None:
            data_ax.clear()
            data_ax.set_axis_off()
            records = planet_data_window["records"]
            archive = planet_data_window["source"]
            message = planet_data_window["status"]
            if not records:
                data_ax.text(
                    0.01,
                    0.98,
                    message or "No planetary records are available.",
                    va="top",
                    wrap=True,
                    transform=data_ax.transAxes,
                    color="darkred" if message else "black",
                )
                data_figure.canvas.draw_idle()
                return

            planet_index = int(planet_data_window["planet_index"])
            page_index = int(planet_data_window["page_index"])
            record = records[planet_index]
            parameter_rows = _planet_parameter_rows(record, str(archive))
            page_count = max(
                1,
                (len(parameter_rows) + PLANET_PARAMETER_PAGE_SIZE - 1)
                // PLANET_PARAMETER_PAGE_SIZE,
            )
            page_index = min(page_index, page_count - 1)
            planet_data_window["page_index"] = page_index
            start = page_index * PLANET_PARAMETER_PAGE_SIZE
            page_rows = parameter_rows[start : start + PLANET_PARAMETER_PAGE_SIZE]
            planet_name = (
                record.get("pl_name")
                or record.get("target_name")
                or record.get("name")
                or f"Planet {planet_index + 1}"
            )
            data_ax.set_title(
                f"{archive} · {planet_name} "
                f"({planet_index + 1}/{len(records)}) "
                f"· Parameters {page_index + 1}/{page_count}",
                loc="left",
                fontsize=11,
            )
            table = data_ax.table(
                cellText=page_rows,
                colLabels=("Parameter", "Value", "Comment"),
                colWidths=(0.24, 0.29, 0.47),
                cellLoc="left",
                colLoc="left",
                bbox=(0.0, 0.02, 1.0, 0.86),
            )
            table.auto_set_font_size(False)
            table.set_fontsize(8)
            for row_index in range(len(page_rows) + 1):
                for column_index in range(3):
                    cell = table[(row_index, column_index)]
                    cell.PAD = 0.025
                    cell.get_text().set_wrap(True)
                    if row_index == 0:
                        cell.set_facecolor("#dce6f1")
                        cell.get_text().set_weight("bold")
                    elif row_index % 2 == 0:
                        cell.set_facecolor("#f2f5f8")
            if message:
                data_ax.text(
                    0.01,
                    0.01,
                    message,
                    va="bottom",
                    color="darkred",
                    fontsize=8,
                    transform=data_ax.transAxes,
                )
            data_figure.canvas.draw_idle()

        def select_archive(source: str) -> None:
            planet_data_window["source"] = source
            planet_data_window["status"] = (
                f"Loading {source}. The archive request may take up to "
                f"{PLANET_ARCHIVE_TIMEOUT_SECONDS} seconds..."
            )
            planet_data_window["records"] = []
            planet_data_window["planet_index"] = 0
            planet_data_window["page_index"] = 0
            render_planet_parameters()
            try:
                archive_cache = planet_data_window["archive_cache"]
                if source not in archive_cache:
                    data_figure.canvas.draw()
                    data_figure.canvas.flush_events()
                    fetched_records = _archive_query(source)
                    if not fetched_records:
                        raise ValueError(
                            f"No planets found for {TARGET_NAME} in {source}."
                        )
                    archive_cache[source] = fetched_records
                else:
                    print(
                        f"{source} server status: NOT CHECKED "
                        "(showing cached planetary references)"
                    )
                records = archive_cache[source]
                if not records:
                    raise ValueError(f"No planets found for {TARGET_NAME} in {source}.")
                planet_data_window["records"] = records
                planet_data_window["status"] = ""
            except (
                requests.exceptions.RequestException,
                OSError,
                TimeoutError,
                ValueError,
                csv.Error,
                ET.ParseError,
            ) as error:
                planet_data_window["status"] = (
                    f"{source} unavailable: {error}. You can try the other archive."
                )
            render_planet_parameters()

        def move_planet(step: int) -> None:
            records = planet_data_window["records"]
            if records:
                planet_data_window["planet_index"] = (
                    int(planet_data_window["planet_index"]) + step
                ) % len(records)
                planet_data_window["page_index"] = 0
                render_planet_parameters()

        def move_parameter_page(step: int) -> None:
            records = planet_data_window["records"]
            if not records:
                return
            parameter_rows = _planet_parameter_rows(
                records[int(planet_data_window["planet_index"])],
                str(planet_data_window["source"]),
            )
            page_count = max(
                1,
                (len(parameter_rows) + PLANET_PARAMETER_PAGE_SIZE - 1)
                // PLANET_PARAMETER_PAGE_SIZE,
            )
            planet_data_window["page_index"] = (
                int(planet_data_window["page_index"]) + step
            ) % page_count
            render_planet_parameters()

        def select_nasa_archive(_event) -> None:
            _ = _event
            select_archive("NASA Exoplanet Archive")

        def select_exoplanet_eu_archive(_event) -> None:
            _ = _event
            select_archive("Exoplanet.eu")

        def select_open_exoplanet_catalogue(_event) -> None:
            _ = _event
            select_archive("Open Exoplanet Catalogue")

        def previous_planet(_event) -> None:
            _ = _event
            move_planet(-1)

        def next_planet(_event) -> None:
            _ = _event
            move_planet(1)

        def previous_parameter_page(_event) -> None:
            _ = _event
            move_parameter_page(-1)

        def next_parameter_page(_event) -> None:
            _ = _event
            move_parameter_page(1)

        def close_planet_data_window(_event) -> None:
            _ = _event
            for widget in planet_data_window.get("widgets", ()):
                if widget in _ACTIVE_WIDGETS:
                    _ACTIVE_WIDGETS.remove(widget)
            planet_data_window.clear()

        nasa_button.on_clicked(select_nasa_archive)
        exoplanet_eu_button.on_clicked(select_exoplanet_eu_archive)
        open_exoplanet_button.on_clicked(select_open_exoplanet_catalogue)
        previous_planet_button.on_clicked(previous_planet)
        next_planet_button.on_clicked(next_planet)
        previous_page_button.on_clicked(previous_parameter_page)
        next_page_button.on_clicked(next_parameter_page)
        data_figure.canvas.mpl_connect("close_event", close_planet_data_window)
        select_archive("NASA Exoplanet Archive")

    def show_source(source: str) -> None:
        chart_ax.clear()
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
        source_note = (
            "NextFinder-style view: Gaia DR3 + AAVSO VSX public catalogues "
            "(not the private NextAstro cache)."
            if source == "NextFinder"
            else (
                "Local Gaia EDR3 data from the GRAPPA3E catalogue."
                if source == LOCAL_GAIA_SOURCE
                else "AAVSO reference field from VSP."
            )
        )
        status.set_text(
            f"{stars.source} · {len(stars.ra_deg)} stars. Hover for magnitude, "
            f"colour and variability. {source_note}"
        )
        figure.canvas.draw_idle()

    source_toggle.on_clicked(show_source)
    planet_data_button.on_clicked(open_planet_data_window)
    show_source("NextFinder")
    plt.show()


if __name__ == "__main__":
    main()
