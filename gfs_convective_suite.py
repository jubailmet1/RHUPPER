import os
import sys
import urllib.request
from datetime import datetime, timedelta, timezone
import numpy as np
import xarray as xr
import matplotlib.pyplot as plt
import cartopy.crs as ccrs
import cartopy.feature as cfeature
from scipy.ndimage import gaussian_filter

STATIONS = {
    "Al Jubail": (49.65, 27.01),
    "Dammam": (50.10, 26.43),
    "Riyadh": (46.72, 24.69),
    "Kuwait": (47.98, 29.37),
    "Manama": (50.58, 26.22),
    "Doha": (51.53, 25.29),
    "Abu Dhabi": (54.37, 24.45),
    "Muscat": (58.38, 23.59),
    "Jeddah": (39.19, 21.49),
    "Basra": (47.78, 30.51),
}

EXTENT = [30, 70, 10, 40]  # [lon_min, lon_max, lat_min, lat_max]


def find_latest_gfs():
    now = datetime.now(timezone.utc)
    for back_hours in range(0, 30, 6):
        dt = now - timedelta(hours=back_hours)
        cycle = (dt.hour // 6) * 6
        date_str = dt.strftime("%Y%m%d")
        cyc_str = f"{cycle:02d}"
        test_url = (
            f"https://nomads.ncep.noaa.gov/cgi-bin/filter_gfs_0p25.pl?"
            f"file=gfs.t{cyc_str}z.pgrb2.0p25.f000&lev_surface=on&var_PRES=on"
            f"&subregion=&leftlon=45&rightlon=55&toplat=30&bottomlat=20"
            f"&dir=%2Fgfs.{date_str}%2F{cyc_str}%2Fatmos"
        )
        try:
            req = urllib.request.urlopen(test_url, timeout=12)
            if req.status == 200 and len(req.read(200)) > 50:
                return date_str, cyc_str
        except Exception:
            continue
    raise RuntimeError("No recent GFS cycle found on NOMADS.")


def download_suite_grib(date_str, cyc_str, fhr, out_file):
    url = (
        f"https://nomads.ncep.noaa.gov/cgi-bin/filter_gfs_0p25.pl?"
        f"file=gfs.t{cyc_str}z.pgrb2.0p25.f{fhr}"
        f"&lev_850_mb=on&lev_700_mb=on&lev_500_mb=on&lev_250_mb=on&lev_200_mb=on"
        f"&lev_surface=on"
        f"&lev_entire_atmosphere=on&lev_entire_atmosphere_%5C%28considered_as_a_single_layer%5C%29=on"
        f"&lev_mean_sea_level=on"
        f"&var_PWAT=on&var_VVEL=on&var_CAPE=on&var_CIN=on&var_APCP=on&var_PRMSL=on"
        f"&var_UGRD=on&var_VGRD=on"
        f"&subregion=&leftlon=30&rightlon=70&toplat=40&bottomlat=10"
        f"&dir=%2Fgfs.{date_str}%2F{cyc_str}%2Fatmos"
    )
    print(f"Downloading convective suite f{fhr} -> {out_file}")
    urllib.request.urlretrieve(url, out_file)


def setup_map(ax):
    ax.set_extent(EXTENT, crs=ccrs.PlateCarree())
    ax.add_feature(cfeature.COASTLINE.with_scale("50m"), linewidth=0.9, edgecolor="#1e293b", zorder=5)
    ax.add_feature(cfeature.BORDERS.with_scale("50m"), linewidth=0.6, linestyle=":", edgecolor="#475569", zorder=5)
    gl = ax.gridlines(draw_labels=True, linewidth=0.4, color="#94a3b8", alpha=0.5, linestyle="--")
    gl.top_labels = False
    gl.right_labels = False
    for name, (lon, lat) in STATIONS.items():
        ax.plot(lon, lat, "ko", markersize=3.2, transform=ccrs.PlateCarree(), zorder=7)
        ax.text(lon + 0.35, lat + 0.25, name, fontsize=6.8, color="#0f172a",
                weight="bold", transform=ccrs.PlateCarree(), zorder=7)


def format_titles(date_str, cyc_str, fhr):
    init_dt = datetime.strptime(f"{date_str}{cyc_str}", "%Y%m%d%H").replace(tzinfo=timezone.utc)
    valid_utc = init_dt + timedelta(hours=int(fhr))
    valid_ksa = valid_utc + timedelta(hours=3)
    return (
        f"Init: {init_dt.strftime('%Y-%m-%d %H:%MZ')} | +{fhr}h | "
        f"Valid: {valid_utc.strftime('%Y-%m-%d %H:%MZ')} ({valid_ksa.strftime('%H:%M KSA')})"
    )


def open_var(grib_path, filter_keys):
    try:
        ds = xr.open_dataset(
            grib_path,
            engine="cfgrib",
            backend_kwargs={"filter_by_keys": filter_keys, "indexpath": ""},
        )
        return ds
    except Exception as e:
        print(f"Skip {filter_keys}: {e}")
        return None


def save_fig(fig, out_path):
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    fig.savefig(out_path, dpi=160, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Saved: {out_path}")


def generate_for_fhr(date_str, cyc_str, fhr):
    grib_file = f"gfs_suite_f{fhr}.grib2"
    download_suite_grib(date_str, cyc_str, fhr, grib_file)
    subtitle = format_titles(date_str, cyc_str, fhr)

    mslp_ds = open_var(grib_file, {"shortName": "prmsl"})
    mslp = None
    if mslp_ds is not None and "prmsl" in mslp_ds:
        mslp = gaussian_filter(mslp_ds["prmsl"].values / 100.0, sigma=1.2)
        lats_m, lons_m = mslp_ds["latitude"].values, mslp_ds["longitude"].values

    # 1. PWAT
    pwat_ds = open_var(grib_file, {"shortName": "pwat"})
    if pwat_ds is not None and "pwat" in pwat_ds:
        fig = plt.figure(figsize=(10, 7.2))
        ax = plt.axes(projection=ccrs.PlateCarree())
        setup_map(ax)
        lats, lons = pwat_ds["latitude"].values, pwat_ds["longitude"].values
        pwat = gaussian_filter(pwat_ds["pwat"].values, sigma=0.8)
        levels = np.arange(5, 65, 5)
        cf = ax.contourf(lons, lats, pwat, levels=levels, cmap="YlGnBu", extend="max", transform=ccrs.PlateCarree())
        plt.colorbar(cf, ax=ax, orientation="horizontal", pad=0.06, aspect=35, label="Precipitable Water — PWAT (mm)")
        if mslp is not None:
            cs = ax.contour(lons_m, lats_m, mslp, levels=np.arange(980, 1040, 2), colors="#334155", linewidths=0.7, linestyles="--", transform=ccrs.PlateCarree())
            ax.clabel(cs, inline=True, fontsize=6.5, fmt="%d")
        ax.set_title(f"1. Total Column Precipitable Water (PWAT) + MSLP\n{subtitle}", fontsize=10.5, weight="bold")
        save_fig(fig, f"public/maps/pwat_f{fhr}.png")

    # 2. Omega 700 & 500 hPa
    omega_ds = open_var(grib_file, {"shortName": "w", "typeOfLevel": "isobaricInhPa"})
    if omega_ds is not None and "w" in omega_ds:
        for lvl in [700, 500]:
            try:
                w_lvl = omega_ds["w"].sel(isobaricInhPa=lvl).values
                w_smooth = gaussian_filter(w_lvl, sigma=1.0)
                lats, lons = omega_ds["latitude"].values, omega_ds["longitude"].values
                fig = plt.figure(figsize=(10, 7.2))
                ax = plt.axes(projection=ccrs.PlateCarree())
                setup_map(ax)
                levels = np.linspace(-1.5, 1.5, 25)
                cf = ax.contourf(lons, lats, w_smooth, levels=levels, cmap="RdBu", extend="both", transform=ccrs.PlateCarree())
                plt.colorbar(cf, ax=ax, orientation="horizontal", pad=0.06, aspect=35, label=f"Omega {lvl} hPa (Pa/s) — Negative (Red) = Upward Motion")
                ax.contour(lons, lats, w_smooth, levels=[-0.8, -0.4, -0.2], colors="#7f1d1d", linewidths=0.8, transform=ccrs.PlateCarree())
                ax.set_title(f"4. Vertical Velocity (Omega) at {lvl} hPa\n{subtitle}", fontsize=10.5, weight="bold")
                save_fig(fig, f"public/maps/omega_{lvl}_f{fhr}.png")
            except Exception as e:
                print(f"Omega {lvl} error: {e}")

    # 3. CAPE & CIN
    cape_ds = open_var(grib_file, {"shortName": "cape", "typeOfLevel": "surface"})
    cin_ds = open_var(grib_file, {"shortName": "cin", "typeOfLevel": "surface"})
    if cape_ds is not None and "cape" in cape_ds:
        fig = plt.figure(figsize=(10, 7.2))
        ax = plt.axes(projection=ccrs.PlateCarree())
        setup_map(ax)
        lats, lons = cape_ds["latitude"].values, cape_ds["longitude"].values
        cape = gaussian_filter(cape_ds["cape"].values, sigma=0.8)
        levels = [100, 250, 500, 750, 1000, 1500, 2000, 2500, 3000, 3500]
        cf = ax.contourf(lons, lats, cape, levels=levels, cmap="YlOrRd", extend="max", transform=ccrs.PlateCarree())
        plt.colorbar(cf, ax=ax, orientation="horizontal", pad=0.06, aspect=35, label="Surface CAPE (J/kg) & CIN Contours (J/kg)")
        if cin_ds is not None and "cin" in cin_ds:
            cin = gaussian_filter(np.abs(cin_ds["cin"].values), sigma=1.0)
            cs = ax.contour(lons, lats, cin, levels=[50, 100, 200], colors="#1d4ed8", linewidths=0.9, linestyles="--", transform=ccrs.PlateCarree())
            ax.clabel(cs, inline=True, fontsize=6.5, fmt="CIN %d")
        ax.set_title(f"5. Convective Instability: CAPE & CIN\n{subtitle}", fontsize=10.5, weight="bold")
        save_fig(fig, f"public/maps/cape_cin_f{fhr}.png")

    # 4. Precipitation Accumulation
    apcp_ds = open_var(grib_file, {"shortName": "tp"})
    if apcp_ds is not None and "tp" in apcp_ds:
        fig = plt.figure(figsize=(10, 7.2))
        ax = plt.axes(projection=ccrs.PlateCarree())
        setup_map(ax)
        lats, lons = apcp_ds["latitude"].values, apcp_ds["longitude"].values
        tp = apcp_ds["tp"].values
        levels = [0.5, 2, 5, 10, 15, 25, 40, 60, 80, 100]
        cf = ax.contourf(lons, lats, tp, levels=levels, cmap="gist_ncar", extend="max", transform=ccrs.PlateCarree())
        plt.colorbar(cf, ax=ax, orientation="horizontal", pad=0.06, aspect=35, label="Precipitation Accumulation (mm)")
        ax.set_title(f"6. Model Precipitation Accumulation (APCP)\n{subtitle}", fontsize=10.5, weight="bold")
        save_fig(fig, f"public/maps/apcp_f{fhr}.png")
    elif fhr == "000":
        fig = plt.figure(figsize=(10, 7.2))
        ax = plt.axes(projection=ccrs.PlateCarree())
        setup_map(ax)
        ax.text(50, 25, "Analysis Step (+00h)\nAccumulated Precipitation starts from +06h",
                ha="center", va="center", fontsize=12, weight="bold",
                bbox=dict(boxstyle="round,pad=0.6", facecolor="#f8fafc", edgecolor="#0284c7"),
                transform=ccrs.PlateCarree())
        ax.set_title(f"6. Model Precipitation Accumulation (APCP)\n{subtitle}", fontsize=10.5, weight="bold")
        save_fig(fig, f"public/maps/apcp_f{fhr}.png")

    # 5. Jet Coupling Index (Upper Jet 250/200 hPa + LLJ 850 hPa)
    u_ds = open_var(grib_file, {"shortName": "u", "typeOfLevel": "isobaricInhPa"})
    v_ds = open_var(grib_file, {"shortName": "v", "typeOfLevel": "isobaricInhPa"})
    if u_ds is not None and v_ds is not None and "u" in u_ds and "v" in v_ds:
        try:
            u850 = gaussian_filter(u_ds["u"].sel(isobaricInhPa=850).values, sigma=1.0)
            v850 = gaussian_filter(v_ds["v"].sel(isobaricInhPa=850).values, sigma=1.0)
            spd850 = np.hypot(u850, v850)

            up_levels = [lvl for lvl in [250, 200] if lvl in u_ds["isobaricInhPa"].values]
            u_up_list = [gaussian_filter(u_ds["u"].sel(isobaricInhPa=lvl).values, sigma=1.2) for lvl in up_levels]
            v_up_list = [gaussian_filter(v_ds["v"].sel(isobaricInhPa=lvl).values, sigma=1.2) for lvl in up_levels]
            u_up = np.mean(u_up_list, axis=0)
            v_up = np.mean(v_up_list, axis=0)
            spd_up = np.hypot(u_up, v_up)

            upper_factor = np.clip((spd_up - 25.0) / 25.0, 0.0, 1.5)
            llj_factor = np.clip((spd850 - 10.0) / 10.0, 0.0, 1.5)
            coupling_idx = gaussian_filter(upper_factor * llj_factor * 10.0, sigma=1.0)

            lats, lons = u_ds["latitude"].values, u_ds["longitude"].values
            fig = plt.figure(figsize=(10, 7.2))
            ax = plt.axes(projection=ccrs.PlateCarree())
            setup_map(ax)

            levels = np.linspace(0.5, 10.0, 20)
            cf = ax.contourf(
                lons, lats, coupling_idx,
                levels=levels, cmap="inferno", extend="max",
                transform=ccrs.PlateCarree()
            )
            plt.colorbar(
                cf, ax=ax, orientation="horizontal", pad=0.06, aspect=35,
                label="Jet Coupling Index (Upper 250/200 hPa × LLJ 850 hPa)"
            )

            cs_up = ax.contour(
                lons, lats, spd_up,
                levels=[30, 40, 50], colors="#38bdf8", linewidths=1.0,
                transform=ccrs.PlateCarree()
            )
            ax.clabel(cs_up, inline=True, fontsize=6.5, fmt="Jet %d m/s")

            step = 6
            ax.quiver(
                lons[::step], lats[::step], u850[::step, ::step], v850[::step, ::step],
                color="#ffffff", scale=260, width=0.0024, headwidth=3.5,
                transform=ccrs.PlateCarree(), zorder=6
            )

            ax.set_title(
                f"Jet Coupling Index (Upper Jet 250/200 hPa + LLJ 850 hPa)\n{subtitle}",
                fontsize=10.5, weight="bold"
            )
            save_fig(fig, f"public/maps/jet_coupling_f{fhr}.png")
        except Exception as e:
            print(f"Jet Coupling error: {e}")

    if os.path.exists(grib_file):
        os.remove(grib_file)


if __name__ == "__main__":
    fhrs = sys.argv[1].split(",") if len(sys.argv) > 1 else ["000", "006", "012", "018", "024", "036", "048"]
    date_str, cyc_str = find_latest_gfs()
    print(f"Latest GFS cycle for convective suite: {date_str} {cyc_str}z")
    for fhr in fhrs:
        generate_for_fhr(date_str, cyc_str, fhr.strip().zfill(3))
