#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
MFC / VIMFC Analysis using NOAA GFS 0.25-degree GRIB2 data
Arabian Gulf / Arabian Peninsula

Features:
    - Automatic latest GFS cycle detection (--auto-latest)
    - Single or batch forecast hours (--fhr 024 or --fhrs 000,006,012,024)
    - Surface MFC and Layer-integrated VIMFC (300-1000 hPa) with surface pressure interpolation
    - Optional MSLP (mean sea-level pressure) isobars and shaded terrain elevation
    - Station / city markers across the Arabian Gulf & Peninsula (including Al Jubail, Dammam, etc.)
    - Automatic UTC and Saudi Local Time (UTC+3) calculation in map titles and NetCDF metadata
    - Vector overlays (wind or moisture flux) and NetCDF export

Requirements:
    pip install xarray cfgrib eccodes matplotlib cartopy scipy metpy numpy netCDF4

Examples:
    python mfc_gulf.py --download vertical --auto-latest --fhrs 000,006,012,024
    python mfc_gulf.py --mode vertical --file gfs_vertical_f024.grib2 --smooth 1 --vectors flux --isobars --stations --nc-out vimfc_f024.nc
    python mfc_gulf.py --mode surface --file gfs_surface_f024.grib2 --vectors wind --isobars --stations --nc-out mfc_f024.nc
"""

import argparse
import datetime as dt
import subprocess
import sys
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np
import xarray as xr

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe

import cartopy.crs as ccrs
import cartopy.feature as cfeature

from scipy.ndimage import gaussian_filter
from metpy.calc import lat_lon_grid_deltas, divergence


G = 9.80665
BASE_URL = "https://nomads.ncep.noaa.gov/cgi-bin/filter_gfs_0p25.pl"

DOMAIN = (
    "subregion=&leftlon=30&rightlon=70"
    "&toplat=40&bottomlat=10"
)

PRESSURE_LEVELS = [
    1000, 975, 950, 925, 900, 850, 800, 750,
    700, 650, 600, 550, 500, 450, 400, 350, 300
]

PRESSURE_LEVELS_QUERY = "&".join(
    f"lev_{level}_mb=on" for level in PRESSURE_LEVELS
)

SURFACE_LEVELS_QUERY = (
    "lev_10_m_above_ground=on&"
    "lev_2_m_above_ground=on&"
    "lev_surface=on&"
    "lev_mean_sea_level=on"
)

SURFACE_VARIABLES_QUERY = (
    "var_UGRD=on&var_VGRD=on&var_TMP=on&"
    "var_RH=on&var_PRES=on&var_PRMSL=on&var_HGT=on"
)

VERTICAL_VARIABLES_QUERY = (
    "var_UGRD=on&var_VGRD=on&var_SPFH=on&var_PRES=on&var_PRMSL=on&var_HGT=on"
)

DEFAULT_STATIONS = [
    ("Al Jubail", 49.65, 27.01),
    ("Dammam", 50.10, 26.43),
    ("Riyadh", 46.72, 24.71),
    ("Kuwait", 47.98, 29.38),
    ("Manama", 50.58, 26.22),
    ("Doha", 51.53, 25.29),
    ("Abu Dhabi", 54.37, 24.45),
    ("Muscat", 58.38, 23.59),
    ("Jeddah", 39.19, 21.49),
    ("Basra", 47.78, 30.51),
]


def format_fhr(fhr):
    s = str(fhr).strip()
    return f"{int(s):03d}" if s.isdigit() else s


def parse_fhr_list(fhr_single, fhrs_csv):
    if fhrs_csv:
        items = [format_fhr(x) for x in fhrs_csv.split(",") if x.strip()]
        if not items:
            raise ValueError("No valid forecast hours provided in --fhrs.")
        return items
    return [format_fhr(fhr_single)]


def build_gfs_url(mode, date_str, cycle_str, fhr_str):
    cycle_fmt = f"{int(cycle_str):02d}"
    fhr_fmt = format_fhr(fhr_str)

    if mode == "surface":
        levels = SURFACE_LEVELS_QUERY
        variables = SURFACE_VARIABLES_QUERY
    elif mode == "vertical":
        levels = PRESSURE_LEVELS_QUERY + "&lev_surface=on&lev_mean_sea_level=on"
        variables = VERTICAL_VARIABLES_QUERY
    else:
        raise ValueError("Unknown download mode")

    return (
        f"{BASE_URL}?file=gfs.t{cycle_fmt}z.pgrb2.0p25.f{fhr_fmt}"
        f"&{levels}&{variables}&{DOMAIN}"
        f"&dir=%2Fgfs.{date_str}%2F{cycle_fmt}%2Fatmos"
    )


def url_exists(url, timeout=10):
    req = urllib.request.Request(url, method="HEAD")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return 200 <= resp.status < 400
    except urllib.error.HTTPError as e:
        if e.code in (405, 403):
            try:
                get_req = urllib.request.Request(
                    url, headers={"Range": "bytes=0-1024"}
                )
                with urllib.request.urlopen(get_req, timeout=timeout) as r2:
                    data = r2.read(1024)
                    return len(data) > 0 and b"404 Not Found" not in data
            except Exception:
                return False
        return False
    except Exception:
        return False


def find_latest_available_cycle(mode, fhr_str, start_date=None, lookback_days=2):
    fhr_fmt = format_fhr(fhr_str)
    if start_date:
        base_dt = dt.datetime.strptime(start_date, "%Y%m%d").date()
    else:
        base_dt = dt.datetime.now(dt.timezone.utc).date()

    cycles = ["18", "12", "06", "00"]
    for day_offset in range(lookback_days + 1):
        cand_date = (base_dt - dt.timedelta(days=day_offset)).strftime("%Y%m%d")
        for cyc in cycles:
            url = build_gfs_url(mode, cand_date, cyc, fhr_fmt)
            if url_exists(url):
                return cand_date, cyc, url

    raise RuntimeError(
        f"No available GFS cycle found for mode={mode}, fhr={fhr_fmt} "
        f"within {lookback_days + 1} days from {base_dt}."
    )


def download_batch(mode, date, cycle, fhr_list, out_prefix=None, auto_latest=False):
    cycle_fmt = f"{int(cycle):02d}"
    if auto_latest:
        # Use the largest fhr in the batch to confirm the full run is available
        check_fhr = max(fhr_list, key=lambda x: int(x) if x.isdigit() else 0)
        date, cycle_fmt, _ = find_latest_available_cycle(
            mode, check_fhr, start_date=date
        )
        print(f"Latest available GFS run found: date={date}, cycle={cycle_fmt}z")

    downloaded_files = []
    for fhr_fmt in fhr_list:
        url = build_gfs_url(mode, date, cycle_fmt, fhr_fmt)
        if out_prefix:
            if len(fhr_list) == 1 and out_prefix.endswith(".grib2"):
                outfile = out_prefix
            else:
                stem = Path(out_prefix).stem
                outfile = f"{stem}_f{fhr_fmt}.grib2"
        else:
            outfile = (
                f"gfs_{mode}_f{fhr_fmt}.grib2"
                if len(fhr_list) > 1
                else f"gfs_{mode}.grib2"
            )

        print(f"Downloading GFS data (f{fhr_fmt}):")
        print(url)
        subprocess.run(["curl", "-fL", "-o", outfile, url], check=True)

        file_path = Path(outfile)
        if not file_path.exists() or file_path.stat().st_size == 0:
            raise RuntimeError(f"Download failed or file is empty: {outfile}")
        print(f"Downloaded: {outfile} ({file_path.stat().st_size:,} bytes)")
        downloaded_files.append(outfile)

    return downloaded_files


def open_grib(path, filter_keys=None):
    backend_kwargs = {"indexpath": ""}
    if filter_keys:
        backend_kwargs["filter_by_keys"] = filter_keys
    return xr.open_dataset(
        path, engine="cfgrib", backend_kwargs=backend_kwargs
    )


def try_open_grib(path, filter_keys):
    try:
        ds = open_grib(path, filter_keys)
        if len(ds.data_vars) == 0:
            ds.close()
            return None
        return ds
    except Exception:
        return None


def print_dataset_info(ds, title):
    print("\n" + "=" * 60)
    print(title)
    print("=" * 60)
    print("Variables:", list(ds.data_vars))
    print("Coordinates:", list(ds.coords))
    print("Dimensions:", ds.sizes)
    for name in ds.data_vars:
        print(
            name,
            "| shortName:",
            ds[name].attrs.get("shortName", ""),
            "| units:",
            ds[name].attrs.get("units", "")
        )


def find_variable(ds, candidates):
    for name in candidates:
        if name in ds.data_vars:
            return ds[name]
    for name in ds.data_vars:
        short_name = ds[name].attrs.get("shortName", "")
        if short_name in candidates:
            return ds[name]
    raise KeyError(
        f"Variable not found. Candidates={candidates}; "
        f"available={list(ds.data_vars)}"
    )


def extract_time_strings(ds):
    """Extract run time and valid time in UTC and Saudi Arabia Local Time (UTC+3)."""
    run_utc = None
    valid_utc = None

    if "time" in ds.coords:
        t_val = ds["time"].values
        if np.ndim(t_val) > 0:
            t_val = t_val.flat[0]
        run_utc = dt.datetime.fromtimestamp(
            np.datetime64(t_val, "s").astype("int64"), tz=dt.timezone.utc
        )

    if "valid_time" in ds.coords:
        vt_val = ds["valid_time"].values
        if np.ndim(vt_val) > 0:
            vt_val = vt_val.flat[0]
        valid_utc = dt.datetime.fromtimestamp(
            np.datetime64(vt_val, "s").astype("int64"), tz=dt.timezone.utc
        )
    elif run_utc is not None and "step" in ds.coords:
        st_val = ds["step"].values
        if np.ndim(st_val) > 0:
            st_val = st_val.flat[0]
        step_sec = int(np.timedelta64(st_val, "s").astype("int64"))
        valid_utc = run_utc + dt.timedelta(seconds=step_sec)

    if run_utc is None and valid_utc is None:
        return "", "", ""

    ksa_tz = dt.timezone(dt.timedelta(hours=3))
    parts = []
    if run_utc is not None:
        parts.append(f"Run: {run_utc.strftime('%Y-%m-%d %H:%M UTC')}")
    if valid_utc is not None:
        valid_ksa = valid_utc.astimezone(ksa_tz)
        parts.append(
            f"Valid: {valid_utc.strftime('%Y-%m-%d %H:%M UTC')} "
            f"({valid_ksa.strftime('%H:%M KSA / UTC+3')})"
        )
        valid_iso_utc = valid_utc.strftime("%Y-%m-%dT%H:%M:%SZ")
        valid_iso_ksa = valid_ksa.strftime("%Y-%m-%dT%H:%M:%S+03:00")
    else:
        valid_iso_utc = ""
        valid_iso_ksa = ""

    return " | ".join(parts), valid_iso_utc, valid_iso_ksa


def get_lat_lon(ds):
    return ds["longitude"].values, ds["latitude"].values


def get_surface_pressure(ds):
    pressure = find_variable(ds, ["sp", "pres", "surface_pressure"])
    values = pressure.values.astype(float)
    units = pressure.attrs.get("units", "").lower()

    if units in ("hpa", "mb", "mbar"):
        values *= 100.0
    elif units in ("pa", "pascal", "pascals"):
        pass
    else:
        if np.nanmedian(values) < 2000:
            values *= 100.0
    return values


def get_mslp_hpa(grib_path, fallback_ds=None):
    msl_ds = try_open_grib(grib_path, {"typeOfLevel": "meanSea"})
    target_ds = msl_ds if msl_ds is not None else fallback_ds
    if target_ds is None:
        return None
    try:
        msl_var = find_variable(target_ds, ["prmsl", "msl", "mslet"])
        vals = msl_var.values.astype(float)
        units = msl_var.attrs.get("units", "").lower()
        if units in ("pa", "pascal", "pascals") or np.nanmedian(vals) > 2000:
            vals = vals / 100.0
        return vals
    except KeyError:
        return None
    finally:
        if msl_ds is not None:
            msl_ds.close()


def get_terrain_height_m(surface_ds):
    try:
        orog_var = find_variable(surface_ds, ["orog", "hgt", "z"])
        vals = orog_var.values.astype(float)
        units = orog_var.attrs.get("units", "").lower()
        if "m**2" in units or "m2" in units:
            vals = vals / G
        return vals
    except KeyError:
        return None


def get_grid_deltas(ds):
    return lat_lon_grid_deltas(
        ds["longitude"].values, ds["latitude"].values
    )


def _load_10m_wind(ds, grib_path=None):
    try:
        u = find_variable(ds, ["u10", "10u", "u"]).values.astype(float)
        v = find_variable(ds, ["v10", "10v", "v"]).values.astype(float)
        return u, v
    except KeyError:
        if not grib_path:
            raise

    wind_ds = try_open_grib(
        grib_path,
        {"typeOfLevel": "heightAboveGround", "level": 10},
    )
    if wind_ds is None:
        raise KeyError(
            f"10m wind variables (u10/v10) not found in {grib_path}; "
            f"available in main dataset={list(ds.data_vars)}"
        )
    try:
        u = find_variable(wind_ds, ["u10", "10u", "u"]).values.astype(float)
        v = find_variable(wind_ds, ["v10", "10v", "v"]).values.astype(float)
        return u, v
    finally:
        wind_ds.close()


def compute_surface_mfc(ds, smooth_sigma=0, grib_path=None):
    u, v = _load_10m_wind(ds, grib_path=grib_path)
    t2m = find_variable(ds, ["t2m", "2t", "t"]).values.astype(float)
    rh2m = find_variable(ds, ["r2", "2r", "r"]).values.astype(float)
    surface_pressure = get_surface_pressure(ds)

    t_c = t2m - 273.15
    es_hpa = 6.112 * np.exp(17.67 * t_c / (t_c + 243.5))
    e_hpa = (rh2m / 100.0) * es_hpa
    p_hpa = surface_pressure / 100.0

    q = 0.622 * e_hpa / (p_hpa - 0.378 * e_hpa)

    qu = q * u
    qv = q * v

    dx, dy = get_grid_deltas(ds)
    div_qv = divergence(qu, qv, dx=dx, dy=dy)
    mfc = -div_qv * 1000.0  # kg/kg/s -> g/kg/s

    if smooth_sigma > 0:
        mfc = gaussian_filter(mfc, sigma=smooth_sigma)

    return {
        "mfc": mfc,
        "u_vec": u,
        "v_vec": v,
        "qu_vec": qu * 1000.0,  # g/kg * m/s
        "qv_vec": qv * 1000.0,
        "q": q,
    }


def compute_vimfc(pressure_ds, surface_ds, smooth_sigma=0, clamp_to_surface=True):
    u_var = find_variable(pressure_ds, ["u"])
    v_var = find_variable(pressure_ds, ["v"])
    q_var = find_variable(pressure_ds, ["q", "spfh"])

    if "isobaricInhPa" not in pressure_ds.coords:
        raise KeyError("isobaricInhPa pressure coordinate is missing.")

    p_hpa = pressure_ds["isobaricInhPa"].values.astype(float)
    order = np.argsort(p_hpa)  # ascending pressure: e.g. 300 -> 1000 hPa
    p_hpa = p_hpa[order]

    u_var = u_var.isel(isobaricInhPa=order)
    v_var = v_var.isel(isobaricInhPa=order)
    q_var = q_var.isel(isobaricInhPa=order)

    u = u_var.values.astype(float)
    v = v_var.values.astype(float)
    q = q_var.values.astype(float)

    ps_pa = get_surface_pressure(surface_ds)
    ps_hpa = ps_pa / 100.0
    dx, dy = get_grid_deltas(pressure_ds)

    qu_levels = q * u
    qv_levels = q * v

    mfc_levels = []
    for k in range(len(p_hpa)):
        div_qv = divergence(qu_levels[k], qv_levels[k], dx=dx, dy=dy)
        mfc_levels.append(-div_qv)
    mfc_levels = np.asarray(mfc_levels)

    finite_mask = np.isfinite(mfc_levels) & np.isfinite(q) & np.isfinite(u) & np.isfinite(v)
    integrated_mfc = np.zeros(mfc_levels.shape[1:], dtype=float)
    integrated_qu = np.zeros(mfc_levels.shape[1:], dtype=float)
    integrated_qv = np.zeros(mfc_levels.shape[1:], dtype=float)
    segment_count = np.zeros(mfc_levels.shape[1:], dtype=int)

    for k in range(len(p_hpa) - 1):
        p_top = p_hpa[k]
        p_bot = p_hpa[k + 1]
        m_top, m_bot = mfc_levels[k], mfc_levels[k + 1]
        qu_top, qu_bot = qu_levels[k], qu_levels[k + 1]
        qv_top, qv_bot = qv_levels[k], qv_levels[k + 1]

        both_finite = finite_mask[k] & finite_mask[k + 1]

        if clamp_to_surface:
            full_above = both_finite & (p_bot <= ps_hpa)
            dp_full = (p_bot - p_top) * 100.0
            seg_mfc_full = 0.5 * (m_top + m_bot) * dp_full
            seg_qu_full = 0.5 * (qu_top + qu_bot) * dp_full
            seg_qv_full = 0.5 * (qv_top + qv_bot) * dp_full

            cross_surface = both_finite & (p_top < ps_hpa) & (ps_hpa < p_bot)
            denom = np.where(p_bot != p_top, p_bot - p_top, 1.0)
            w = np.clip((ps_hpa - p_top) / denom, 0.0, 1.0)

            m_ps = m_top + w * (m_bot - m_top)
            qu_ps = qu_top + w * (qu_bot - qu_top)
            qv_ps = qv_top + w * (qv_bot - qv_top)

            dp_part = (ps_hpa - p_top) * 100.0
            seg_mfc_part = 0.5 * (m_top + m_ps) * dp_part
            seg_qu_part = 0.5 * (qu_top + qu_ps) * dp_part
            seg_qv_part = 0.5 * (qv_top + qv_ps) * dp_part

            active = full_above | cross_surface
            seg_mfc = np.where(full_above, seg_mfc_full, np.where(cross_surface, seg_mfc_part, 0.0))
            seg_qu = np.where(full_above, seg_qu_full, np.where(cross_surface, seg_qu_part, 0.0))
            seg_qv = np.where(full_above, seg_qv_full, np.where(cross_surface, seg_qv_part, 0.0))
        else:
            active = both_finite & (p_bot <= ps_hpa)
            dp = (p_bot - p_top) * 100.0
            seg_mfc = np.where(active, 0.5 * (m_top + m_bot) * dp, 0.0)
            seg_qu = np.where(active, 0.5 * (qu_top + qu_bot) * dp, 0.0)
            seg_qv = np.where(active, 0.5 * (qv_top + qv_bot) * dp, 0.0)

        integrated_mfc += np.where(active, seg_mfc, 0.0)
        integrated_qu += np.where(active, seg_qu, 0.0)
        integrated_qv += np.where(active, seg_qv, 0.0)
        segment_count += active.astype(int)

    vimfc = (integrated_mfc / G) * 1000.0  # kg/m2/s -> g/m2/s
    ivt_u = integrated_qu / G               # kg/m/s
    ivt_v = integrated_qv / G               # kg/m/s

    vimfc = np.where(segment_count > 0, vimfc, np.nan)
    ivt_u = np.where(segment_count > 0, ivt_u, np.nan)
    ivt_v = np.where(segment_count > 0, ivt_v, np.nan)

    if smooth_sigma > 0:
        mask = np.isfinite(vimfc)
        numerator = gaussian_filter(np.nan_to_num(vimfc), sigma=smooth_sigma)
        denominator = gaussian_filter(mask.astype(float), sigma=smooth_sigma)
        vimfc = np.where(
            denominator > 0,
            numerator / np.maximum(denominator, 1e-12),
            np.nan
        )

    idx_850 = int(np.argmin(np.abs(p_hpa - 850.0)))
    u_850 = np.where(p_hpa[idx_850] <= ps_hpa, u[idx_850], np.nan)
    v_850 = np.where(p_hpa[idx_850] <= ps_hpa, v[idx_850], np.nan)

    return {
        "vimfc": vimfc,
        "qu_vec": ivt_u,
        "qv_vec": ivt_v,
        "u_vec": u_850,
        "v_vec": v_850,
        "wind_level_hpa": float(p_hpa[idx_850]),
    }


def save_netcdf(
    nc_path, mode, lon, lat, results, source_file,
    mslp_hpa=None, terrain_m=None, valid_utc="", valid_ksa=""
):
    if mode == "surface":
        data_vars = {
            "surface_mfc": (
                ("latitude", "longitude"),
                results["mfc"],
                {
                    "long_name": "Near-surface Moisture Flux Convergence",
                    "units": "g kg-1 s-1",
                },
            ),
            "qu": (
                ("latitude", "longitude"),
                results["qu_vec"],
                {
                    "long_name": "Near-surface Zonal Moisture Flux",
                    "units": "g kg-1 m s-1",
                },
            ),
            "qv": (
                ("latitude", "longitude"),
                results["qv_vec"],
                {
                    "long_name": "Near-surface Meridional Moisture Flux",
                    "units": "g kg-1 m s-1",
                },
            ),
            "u10": (
                ("latitude", "longitude"),
                results["u_vec"],
                {"long_name": "10m Zonal Wind", "units": "m s-1"},
            ),
            "v10": (
                ("latitude", "longitude"),
                results["v_vec"],
                {"long_name": "10m Meridional Wind", "units": "m s-1"},
            ),
        }
        title = "GFS Near-Surface MFC Analysis"
    else:
        data_vars = {
            "vimfc": (
                ("latitude", "longitude"),
                results["vimfc"],
                {
                    "long_name": "Vertically Integrated Moisture Flux Convergence (300-1000 hPa)",
                    "units": "g m-2 s-1",
                },
            ),
            "ivt_u": (
                ("latitude", "longitude"),
                results["qu_vec"],
                {
                    "long_name": "Integrated Zonal Vapor Transport",
                    "units": "kg m-1 s-1",
                },
            ),
            "ivt_v": (
                ("latitude", "longitude"),
                results["qv_vec"],
                {
                    "long_name": "Integrated Meridional Vapor Transport",
                    "units": "kg m-1 s-1",
                },
            ),
            "u850": (
                ("latitude", "longitude"),
                results["u_vec"],
                {"long_name": "850 hPa Zonal Wind", "units": "m s-1"},
            ),
            "v850": (
                ("latitude", "longitude"),
                results["v_vec"],
                {"long_name": "850 hPa Meridional Wind", "units": "m s-1"},
            ),
        }
        title = "GFS Layer-Integrated VIMFC Analysis"

    if mslp_hpa is not None:
        data_vars["mslp"] = (
            ("latitude", "longitude"),
            mslp_hpa,
            {"long_name": "Mean Sea Level Pressure", "units": "hPa"},
        )
    if terrain_m is not None:
        data_vars["terrain_height"] = (
            ("latitude", "longitude"),
            terrain_m,
            {"long_name": "Surface Orography Height", "units": "m"},
        )

    ds_out = xr.Dataset(
        data_vars=data_vars,
        coords={
            "latitude": ("latitude", lat, {"units": "degrees_north"}),
            "longitude": ("longitude", lon, {"units": "degrees_east"}),
        },
        attrs={
            "title": title,
            "source_grib": str(source_file),
            "valid_time_utc": valid_utc,
            "valid_time_ksa_utc_plus_3": valid_ksa,
        },
    )

    ds_out.to_netcdf(nc_path)
    print(f"Saved NetCDF: {nc_path}")


def plot_field(
    field, lon, lat, title, subtitle, cbar_label, outfile,
    levels, cmap, contour_levels,
    u_vec=None, v_vec=None, vector_label=None, vector_step=6,
    mslp_hpa=None, terrain_m=None, stations=None
):
    fig = plt.figure(figsize=(13.5, 9.5))
    ax = plt.axes(projection=ccrs.PlateCarree())
    ax.set_extent([30, 70, 10, 40], crs=ccrs.PlateCarree())

    # Subtle terrain elevation shading in the background / high elevations
    if terrain_m is not None:
        ax.contourf(
            lon, lat, terrain_m,
            levels=[500, 1000, 1500, 2000, 2500, 3500],
            colors=["#e5e7eb", "#d1d5db", "#9ca3af", "#6b7280", "#4b5563"],
            alpha=0.22,
            extend="max",
            transform=ccrs.PlateCarree(),
            zorder=1,
        )

    cf = ax.contourf(
        lon, lat, field, levels=levels, cmap=cmap, extend="both",
        transform=ccrs.PlateCarree(), zorder=2
    )

    cs = ax.contour(
        lon, lat, field, levels=contour_levels, colors="#111827",
        linewidths=0.65, transform=ccrs.PlateCarree(), zorder=3
    )
    ax.clabel(cs, inline=True, fontsize=7.5, fmt="%.1f")

    # MSLP Isobars (dashed purple/navy contours every 2 hPa)
    if mslp_hpa is not None and np.any(np.isfinite(mslp_hpa)):
        mslp_smooth = gaussian_filter(mslp_hpa, sigma=1.2)
        p_min = np.floor(np.nanmin(mslp_smooth) / 2.0) * 2.0
        p_max = np.ceil(np.nanmax(mslp_smooth) / 2.0) * 2.0
        isobar_levels = np.arange(p_min, p_max + 2.0, 2.0)
        cs_p = ax.contour(
            lon, lat, mslp_smooth,
            levels=isobar_levels,
            colors="#4c1d95",
            linestyles="--",
            linewidths=0.85,
            alpha=0.85,
            transform=ccrs.PlateCarree(),
            zorder=4,
        )
        ax.clabel(cs_p, inline=True, fontsize=7.5, fmt="%d hPa")

    if u_vec is not None and v_vec is not None:
        step = max(1, int(vector_step))
        lon_sub = lon[::step]
        lat_sub = lat[::step]
        u_sub = u_vec[::step, ::step]
        v_sub = v_vec[::step, ::step]

        mag = np.hypot(u_sub, v_sub)
        ref_val = float(np.nanpercentile(mag, 85)) if np.any(np.isfinite(mag)) else 10.0
        ref_val = max(round(ref_val, 1), 1.0)

        q_plot = ax.quiver(
            lon_sub, lat_sub, u_sub, v_sub,
            color="#1f2937", alpha=0.85,
            scale=ref_val * 22.0, width=0.0022,
            headwidth=3.8, headlength=4.5,
            transform=ccrs.PlateCarree(),
            zorder=5
        )
        if vector_label:
            ax.quiverkey(
                q_plot, X=0.86, Y=1.015, U=ref_val,
                label=f"{ref_val:g} {vector_label}",
                labelpos="E", coordinates="axes",
                fontproperties={"size": 8.5}
            )

    ax.add_feature(cfeature.COASTLINE, linewidth=0.85, zorder=6)
    ax.add_feature(cfeature.BORDERS, linewidth=0.55, zorder=6)

    # Station / City markers
    if stations:
        for name, st_lon, st_lat in stations:
            if 30 <= st_lon <= 70 and 10 <= st_lat <= 40:
                ax.plot(
                    st_lon, st_lat,
                    marker="o", markersize=4.5,
                    markerfacecolor="#dc2626", markeredgecolor="white",
                    markeredgewidth=0.8,
                    transform=ccrs.PlateCarree(),
                    zorder=7,
                )
                txt = ax.text(
                    st_lon + 0.35, st_lat + 0.25, name,
                    fontsize=8, fontweight="bold", color="#111827",
                    transform=ccrs.PlateCarree(),
                    zorder=8,
                )
                txt.set_path_effects([
                    pe.withStroke(linewidth=2.0, foreground="white", alpha=0.85)
                ])

    gl = ax.gridlines(draw_labels=True, linewidth=0.3, alpha=0.5)
    gl.top_labels = False
    gl.right_labels = False

    cbar = plt.colorbar(cf, ax=ax, pad=0.03, shrink=0.84)
    cbar.set_label(cbar_label)

    full_title = f"{title}\n{subtitle}" if subtitle else title
    ax.set_title(full_title, fontsize=12.5, fontweight="bold", pad=16)
    plt.tight_layout()
    plt.savefig(outfile, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved figure: {outfile}")


def process_single_file(grib_path, args, out_png=None, out_nc=None):
    if not Path(grib_path).exists():
        raise FileNotFoundError(f"File not found: {grib_path}")

    mslp_hpa = get_mslp_hpa(grib_path) if args.isobars else None

    if args.mode == "surface":
        ds = open_grib(grib_path)
        print_dataset_info(ds, f"SURFACE DATA ({grib_path})")
        if mslp_hpa is None and args.isobars:
            mslp_hpa = get_mslp_hpa(grib_path, fallback_ds=ds)
        terrain_m = get_terrain_height_m(ds) if args.terrain else None
        time_sub, valid_utc, valid_ksa = extract_time_strings(ds)

        res = compute_surface_mfc(ds, smooth_sigma=args.smooth, grib_path=grib_path)
        lon, lat = get_lat_lon(ds)

        if out_nc:
            save_netcdf(
                out_nc, "surface", lon, lat, res, grib_path,
                mslp_hpa=mslp_hpa, terrain_m=terrain_m,
                valid_utc=valid_utc, valid_ksa=valid_ksa
            )

        u_vec, v_vec, vec_label = None, None, None
        if args.vectors == "wind":
            u_vec, v_vec, vec_label = res["u_vec"], res["v_vec"], "m/s (10m wind)"
        elif args.vectors == "flux":
            u_vec, v_vec, vec_label = res["qu_vec"], res["qv_vec"], "g/kg·m/s"

        plot_field(
            res["mfc"], lon, lat,
            "Surface Moisture Flux Convergence - GFS 0.25°",
            time_sub,
            "MFC (g kg-1 s-1)",
            out_png or "mfc_gulf_surface.png",
            np.arange(-2, 2.01, 0.2), "RdBu_r",
            np.arange(-1.5, 1.51, 0.5),
            u_vec=u_vec, v_vec=v_vec, vector_label=vec_label,
            vector_step=args.vector_step,
            mslp_hpa=mslp_hpa,
            terrain_m=terrain_m,
            stations=DEFAULT_STATIONS if args.stations else None,
        )
        ds.close()

    elif args.mode == "vertical":
        pds = open_grib(grib_path, {"typeOfLevel": "isobaricInhPa"})
        sds = open_grib(grib_path, {"typeOfLevel": "surface"})
        print_dataset_info(pds, f"PRESSURE LEVEL DATA ({grib_path})")
        print_dataset_info(sds, f"SURFACE DATA ({grib_path})")

        if mslp_hpa is None and args.isobars:
            mslp_hpa = get_mslp_hpa(grib_path, fallback_ds=sds)
        terrain_m = get_terrain_height_m(sds) if args.terrain else None
        time_sub, valid_utc, valid_ksa = extract_time_strings(pds)

        res = compute_vimfc(
            pds, sds,
            smooth_sigma=args.smooth,
            clamp_to_surface=not args.no_clamp_surface
        )
        lon, lat = get_lat_lon(pds)

        if out_nc:
            save_netcdf(
                out_nc, "vertical", lon, lat, res, grib_path,
                mslp_hpa=mslp_hpa, terrain_m=terrain_m,
                valid_utc=valid_utc, valid_ksa=valid_ksa
            )

        u_vec, v_vec, vec_label = None, None, None
        if args.vectors == "wind":
            u_vec, v_vec = res["u_vec"], res["v_vec"]
            vec_label = f"m/s ({int(res['wind_level_hpa'])} hPa)"
        elif args.vectors == "flux":
            u_vec, v_vec = res["qu_vec"], res["qv_vec"]
            vec_label = "kg/m/s (IVT)"

        plot_field(
            res["vimfc"], lon, lat,
            "Layer-integrated Moisture Flux Convergence (300-1000 hPa) - GFS 0.25°",
            time_sub,
            "VIMFC (g m-2 s-1)",
            out_png or "vimfc_gulf.png",
            np.arange(-5, 5.01, 0.5), "BrBG",
            np.arange(-4, 4.01, 1),
            u_vec=u_vec, v_vec=v_vec, vector_label=vec_label,
            vector_step=args.vector_step,
            mslp_hpa=mslp_hpa,
            terrain_m=terrain_m,
            stations=DEFAULT_STATIONS if args.stations else None,
        )
        pds.close()
        sds.close()


def main():
    parser = argparse.ArgumentParser(
        description="GFS MFC / VIMFC for the Arabian Gulf and Peninsula"
    )
    parser.add_argument("--mode", choices=["surface", "vertical"], default="surface")
    parser.add_argument("--file", help="Single input GRIB2 file")
    parser.add_argument("--files", help="Comma-separated GRIB2 files for batch processing")
    parser.add_argument("--download", choices=["surface", "vertical"])
    parser.add_argument("--auto-latest", action="store_true",
                        help="Automatically find latest available GFS cycle on NOMADS")
    parser.add_argument("--date", default=None, help="Date YYYYMMDD (defaults to UTC today when --auto-latest is used)")
    parser.add_argument("--cycle", default="00", help="GFS cycle 00/06/12/18")
    parser.add_argument("--fhr", default="024", help="Single forecast hour, e.g. 024 or 24")
    parser.add_argument("--fhrs", default=None, help="Comma-separated forecast hours, e.g. 000,006,012,024")
    parser.add_argument("--out", default=None, help="Output filename or prefix for batch mode")
    parser.add_argument("--nc-out", default=None, help="Output NetCDF (.nc) filename or prefix for batch mode")
    parser.add_argument("--smooth", type=float, default=0,
                       help="Gaussian smoothing sigma in grid points; 0 disables")
    parser.add_argument("--vectors", choices=["none", "wind", "flux"], default="none",
                        help="Overlay wind or moisture-flux vectors on the map")
    parser.add_argument("--vector-step", type=int, default=6,
                        help="Grid stride for plotting vectors (default: 6)")
    parser.add_argument("--isobars", action="store_true",
                        help="Overlay MSLP isobar contours (every 2 hPa)")
    parser.add_argument("--terrain", action="store_true",
                        help="Overlay subtle terrain elevation shading")
    parser.add_argument("--stations", action="store_true",
                        help="Plot key Gulf & Arabian Peninsula station/city markers")
    parser.add_argument("--no-clamp-surface", action="store_true",
                        help="Drop partial layer crossing surface pressure instead of interpolating to ps")
    args = parser.parse_args()

    if args.download:
        date_val = args.date or dt.datetime.now(dt.timezone.utc).strftime("%Y%m%d")
        fhr_list = parse_fhr_list(args.fhr, args.fhrs)
        download_batch(
            args.download, date_val, args.cycle, fhr_list,
            out_prefix=args.out, auto_latest=args.auto_latest
        )
        return

    file_list = []
    if args.files:
        file_list = [f.strip() for f in args.files.split(",") if f.strip()]
    elif args.file:
        file_list = [args.file]
    else:
        parser.error("--file or --files is required unless --download is used")

    for idx, grib_path in enumerate(file_list):
        if len(file_list) == 1:
            out_png = args.out
            out_nc = args.nc_out
        else:
            stem = Path(grib_path).stem
            png_prefix = Path(args.out).stem if args.out else args.mode
            out_png = f"{png_prefix}_{stem}.png"
            if args.nc_out:
                nc_prefix = Path(args.nc_out).stem
                out_nc = f"{nc_prefix}_{stem}.nc"
            else:
                out_nc = None

        process_single_file(grib_path, args, out_png=out_png, out_nc=out_nc)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print("\nERROR:")
        print(exc)
        sys.exit(1)
