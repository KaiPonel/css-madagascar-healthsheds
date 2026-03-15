"""
Data loading and processing functions for building the healthshed-level dataset.

Pipeline:
    1. Load healthshed polygons → compute area, centroids
    2. Build clinic → healthshed mapping (via fs_name join)
    3. Extract disease variables from feather files → aggregate to healthshed annual rates
    4. Spatial-join wealth points → aggregate IWI and infrastructure vars per healthshed
    5. Parse GRIB → area-weighted climate per healthshed per month → annual summaries
    6. Merge population, compute density and growth
    7. Compute distance to coast
    8. Merge everything → healthshed_dataset.csv
"""

import warnings
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
from shapely.geometry import box

from shared.config import (
    ANALYSIS_YEAR,
    CLIMATE_GRIB,
    CLIMATE_YEARS,
    CLINIC_META_CSV,
    COASTAL_THRESHOLD_KM,
    COASTLINE_SHP,
    DIAGNOSIS_DICT_CSV,
    DISEASE_CATEGORIES,
    FEATHER_DIR,
    GRIB_PARAMS,
    HEALTHSHED_DATASET,
    HEALTHSHEDS_SHP,
    MATERNAL_VARS,
    OUTPUT_DATA_DIR,
    POP_COL,
    POP_CSV,
    WARM_MONTHS,
    WEALTH_SHP,
    WEALTH_VARS,
    CLIMATE_MONTHLY,
)

warnings.filterwarnings("ignore", category=FutureWarning)


# ═══════════════════════════════════════════════════════════════════════════════
# 1. HEALTHSHEDS
# ═══════════════════════════════════════════════════════════════════════════════

def load_healthsheds() -> gpd.GeoDataFrame:
    """Load healthshed polygons and compute area (km²) and centroids."""
    print("[1/7] Loading healthshed shapefile...")
    hs = gpd.read_file(HEALTHSHEDS_SHP)
    # Project to UTM 38S (EPSG:32738) for accurate area in m²
    hs_proj = hs.to_crs(epsg=32738)
    hs["area_km2"] = hs_proj.geometry.area / 1e6
    hs["centroid_lon"] = hs.geometry.centroid.x
    hs["centroid_lat"] = hs.geometry.centroid.y
    print(f"  Loaded {len(hs)} healthsheds, area range: "
          f"{hs['area_km2'].min():.1f}–{hs['area_km2'].max():.1f} km²")
    return hs


# ═══════════════════════════════════════════════════════════════════════════════
# 2. CLINIC → HEALTHSHED MAPPING
# ═══════════════════════════════════════════════════════════════════════════════

def build_clinic_healthshed_map(hs: gpd.GeoDataFrame) -> pd.DataFrame:
    """
    Map clinic_ID → fs_uid using fs_name matching between clinic metadata
    and healthshed shapefile.
    Returns DataFrame with columns: clinic_ID, fs_uid
    """
    print("[2/7] Building clinic → healthshed mapping...")
    cm = pd.read_csv(CLINIC_META_CSV, encoding="latin-1")
    # Only clinics that have a healthshed
    cm_with_hs = cm[cm["has_healthshed"] == True].copy()

    # Normalise names for matching
    cm_with_hs["fn_key"] = cm_with_hs["fs_name"].str.lower().str.strip()
    hs_lookup = hs[["fs_uid", "fs_name"]].copy()
    hs_lookup["fn_key"] = hs_lookup["fs_name"].str.lower().str.strip()

    merged = cm_with_hs.merge(hs_lookup[["fs_uid", "fn_key"]], on="fn_key", how="left")
    matched = merged["fs_uid"].notna().sum()
    print(f"  Matched {matched}/{len(cm_with_hs)} clinics to healthsheds "
          f"({matched/len(cm_with_hs)*100:.1f}%)")

    # For unmatched: try spatial join as fallback
    unmatched = merged[merged["fs_uid"].isna()]
    if len(unmatched) > 0 and "clinic_x" in cm.columns:
        print(f"  Attempting spatial join for {len(unmatched)} unmatched clinics...")
        has_coords = unmatched["clinic_x"].notna() & unmatched["clinic_y"].notna()
        if has_coords.any():
            pts = gpd.GeoDataFrame(
                unmatched[has_coords],
                geometry=gpd.points_from_xy(
                    unmatched.loc[has_coords, "clinic_x"],
                    unmatched.loc[has_coords, "clinic_y"],
                ),
                crs="EPSG:4326",
            )
            spatial = gpd.sjoin(pts, hs[["fs_uid", "geometry"]], how="left", predicate="within")
            for idx in spatial.index:
                if pd.notna(spatial.loc[idx, "fs_uid_right"]):
                    merged.loc[idx, "fs_uid"] = spatial.loc[idx, "fs_uid_right"]
            extra = spatial["fs_uid_right"].notna().sum()
            print(f"  Spatial join recovered {extra} additional matches")

    result = merged[["clinic_ID", "fs_uid"]].dropna(subset=["fs_uid"])
    print(f"  Final mapping: {len(result)} clinics → {result['fs_uid'].nunique()} healthsheds")
    return result


# ═══════════════════════════════════════════════════════════════════════════════
# 3. HEALTH DATA
# ═══════════════════════════════════════════════════════════════════════════════

def _map_diagnosis_to_categories() -> dict:
    """
    Parse the diagnosis dictionary and return:
        { category_key: { "var_names": [V1, V2, ...], "files": {file1, file2, ...} } }
    Also returns unmatched variables for validation.
    """
    diag = pd.read_csv(DIAGNOSIS_DICT_CSV, encoding="latin-1")
    code_col = "cCode_description_en"
    desc_col = "description_en"

    category_vars = {}
    matched_vars = set()

    # Standard disease categories (matched via keyword search)
    for cat_key, cat_info in DISEASE_CATEGORIES.items():
        primary_kw = cat_info["primary_kw"]
        fallback_kw = cat_info["fallback_kw"]
        exclude_kw = cat_info["exclude_kw"]

        mask_primary = diag[code_col].fillna("").apply(
            lambda x: any(kw in x for kw in primary_kw)
        )
        mask_fallback = diag[desc_col].fillna("").apply(
            lambda x: any(kw.lower() in x.lower() for kw in fallback_kw)
        )
        mask_exclude = diag[desc_col].fillna("").apply(
            lambda x: any(kw.lower() in x.lower() for kw in exclude_kw)
        ) if exclude_kw else pd.Series(False, index=diag.index)

        mask = (mask_primary | mask_fallback) & ~mask_exclude

        # Exclude referral variables (we want case counts, not referrals)
        is_referral = diag[desc_col].fillna("").str.contains(
            "Referral|referral|Referred|referred|Références|références",
            case=False, regex=True,
        )
        mask = mask & ~is_referral

        matched = diag[mask]
        category_vars[cat_key] = {
            "var_names": list(matched["var"]),
            "files": set(matched["filename"].unique()),
            "n_vars": len(matched),
        }
        matched_vars.update(matched["var"])

    # Maternal/neonatal (keyword search on description_en, not referrals)
    maternal_var_list = []
    maternal_files = set()
    for sub_key, sub_info in MATERNAL_VARS.items():
        kws = sub_info["keywords"]
        mask = diag[desc_col].fillna("").apply(
            lambda x, k=kws: any(kw.lower() in x.lower() for kw in k)
        )
        matched = diag[mask]
        maternal_var_list.extend(list(matched["var"]))
        maternal_files.update(matched["filename"].unique())
        matched_vars.update(matched["var"])

    category_vars["maternal"] = {
        "var_names": maternal_var_list,
        "files": maternal_files,
        "n_vars": len(maternal_var_list),
    }

    # Print summary
    total = sum(v["n_vars"] for v in category_vars.values())
    print(f"  Disease variable mapping: {total} variables across {len(category_vars)} categories")
    for cat_key, info in category_vars.items():
        label = DISEASE_CATEGORIES.get(cat_key, {}).get("label", "Maternal/Neonatal")
        print(f"    {label}: {info['n_vars']} vars in {len(info['files'])} files")

    # Validation: print count of unmapped variables
    n_unmapped = len(diag) - len(matched_vars)
    print(f"  Unmapped variables: {n_unmapped}/{len(diag)} "
          f"(not needed for our 10 categories)")

    return category_vars


def load_health_data(clinic_hs_map: pd.DataFrame) -> pd.DataFrame:
    """
    Load feather files, extract disease-category variables, and aggregate
    to healthshed-level annual case counts for ANALYSIS_YEAR.

    Returns DataFrame with columns: fs_uid, <category>_cases, plus maternal sub-vars.
    """
    print("[3/7] Loading health data...")
    category_vars = _map_diagnosis_to_categories()

    # Determine which feather files we actually need
    all_files_needed = set()
    for info in category_vars.values():
        all_files_needed.update(info["files"])
    print(f"  Need to load {len(all_files_needed)} feather files")

    # Load all needed feather files and merge on clinic_ID, cAnnee, cPeriode
    all_dfs = []
    for fname in sorted(all_files_needed):
        fpath = FEATHER_DIR / f"{fname}.feather"
        if not fpath.exists():
            print(f"  WARNING: {fpath} not found, skipping")
            continue
        df = pd.read_feather(fpath)
        # Keep only analysis year
        df = df[df["cAnnee"] == ANALYSIS_YEAR].copy()
        all_dfs.append(df)
        print(f"    Loaded {fname}: {len(df)} rows, {len(df.columns)-4} variables")

    if not all_dfs:
        raise RuntimeError("No feather files loaded!")

    # Merge all feather dataframes on clinic_ID + cAnnee + cPeriode
    # Each file has the same rows (clinic × month) but different V-columns
    combined = all_dfs[0]
    for df in all_dfs[1:]:
        v_cols = [c for c in df.columns if c.startswith("V")]
        combined = combined.merge(
            df[["clinic_ID", "cAnnee", "cPeriode"] + v_cols],
            on=["clinic_ID", "cAnnee", "cPeriode"],
            how="outer",
        )
    print(f"  Combined: {combined.shape[0]} rows, {combined.shape[1]} columns")

    # Map clinic_ID to fs_uid
    combined = combined.merge(clinic_hs_map, on="clinic_ID", how="inner")
    print(f"  After healthshed join: {len(combined)} rows, "
          f"{combined['fs_uid'].nunique()} healthsheds")

    # Aggregate: sum case counts per healthshed per year (across all months and clinics)
    result_parts = []

    for cat_key, info in category_vars.items():
        v_cols = [v for v in info["var_names"] if v in combined.columns]
        if not v_cols:
            print(f"  WARNING: No variables found in data for '{cat_key}'")
            continue

        if cat_key == "maternal":
            # For maternal, we need sub-aggregations
            for sub_key, sub_info in MATERNAL_VARS.items():
                sub_kws = sub_info["keywords"]
                diag = pd.read_csv(DIAGNOSIS_DICT_CSV, encoding="latin-1")
                mask = diag["description_en"].fillna("").apply(
                    lambda x, k=sub_kws: any(kw.lower() in x.lower() for kw in k)
                )
                sub_vars = [v for v in diag[mask]["var"] if v in combined.columns]
                if sub_vars:
                    agg = (combined.groupby("fs_uid")[sub_vars]
                           .sum().sum(axis=1).reset_index())
                    agg.columns = ["fs_uid", f"{sub_key}_cases"]
                    result_parts.append(agg)
        else:
            agg = (combined.groupby("fs_uid")[v_cols]
                   .sum().sum(axis=1).reset_index())
            agg.columns = ["fs_uid", f"{cat_key}_cases"]
            result_parts.append(agg)

    # Merge all category aggregations
    if not result_parts:
        raise RuntimeError("No health data aggregated!")

    health = result_parts[0]
    for part in result_parts[1:]:
        health = health.merge(part, on="fs_uid", how="outer")

    print(f"  Health data: {len(health)} healthsheds, "
          f"{len(health.columns)-1} variables")
    return health


# ═══════════════════════════════════════════════════════════════════════════════
# 4. WEALTH DATA
# ═══════════════════════════════════════════════════════════════════════════════

def load_wealth_data(hs: gpd.GeoDataFrame) -> pd.DataFrame:
    """
    Spatial-join wealth points to healthsheds, aggregate IWI and
    infrastructure variables.
    """
    print("[4/7] Loading wealth data...")
    wealth = gpd.read_file(WEALTH_SHP)
    print(f"  Loaded {len(wealth)} wealth points")

    # Spatial join: which healthshed does each point fall in?
    joined = gpd.sjoin(wealth, hs[["fs_uid", "geometry"]], how="inner", predicate="within")
    print(f"  Points inside healthsheds: {len(joined)}")

    # Aggregate per healthshed
    agg_funcs = {}
    rename_map = {}
    for orig_col, new_name in WEALTH_VARS.items():
        if orig_col in joined.columns:
            agg_funcs[orig_col] = ["mean", "std", "count"]
            rename_map[orig_col] = new_name

    grouped = joined.groupby("fs_uid").agg(agg_funcs)
    # Flatten multi-level columns
    flat_cols = []
    for col, stat in grouped.columns:
        new_name = rename_map.get(col, col)
        if stat == "mean":
            flat_cols.append(f"{new_name}")
        elif stat == "std":
            flat_cols.append(f"{new_name}_std")
        elif stat == "count":
            flat_cols.append(f"{new_name}_n")
    grouped.columns = flat_cols
    grouped = grouped.reset_index()

    # Keep only the main variables (not all the std/count variants)
    keep_cols = ["fs_uid"]
    for new_name in WEALTH_VARS.values():
        if new_name in grouped.columns:
            keep_cols.append(new_name)
        if f"{new_name}_std" in grouped.columns and new_name == "iwi":
            keep_cols.append(f"{new_name}_std")

    result = grouped[keep_cols]
    n_covered = len(result)
    print(f"  Wealth aggregated: {n_covered} healthsheds ({n_covered/len(hs)*100:.1f}%)")
    return result


# ═══════════════════════════════════════════════════════════════════════════════
# 5. CLIMATE DATA (using xarray/cfgrib for reliable GRIB parsing)
# ═══════════════════════════════════════════════════════════════════════════════

def load_climate_data(hs: gpd.GeoDataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Load ERA5 GRIB via xarray/cfgrib, compute area-weighted climate per
    healthshed per month, then derive annual summaries (2016–2024 averages).

    Returns:
        summary_df: healthshed-level climate summary
        monthly_df: healthshed × year × month level data (for future panel analysis)
    """
    import xarray as xr

    print("[5/7] Loading climate data...")
    print("  Opening GRIB with xarray/cfgrib...")
    ds = xr.open_dataset(str(CLIMATE_GRIB), engine="cfgrib")
    print(f"  Dataset: {dict(ds.dims)}")
    print(f"  Variables: {list(ds.data_vars)}")
    print(f"  Time range: {ds.time.values[0]} to {ds.time.values[-1]}")

    lats = ds.latitude.values   # shape (65,), descending: -11.0 to -27.0
    lons = ds.longitude.values  # shape (33,), ascending: 43.0 to 51.0
    dlat = abs(lats[1] - lats[0])  # 0.25
    dlon = abs(lons[1] - lons[0])  # 0.25

    # Build ERA5 grid cell polygons (centered on grid points)
    print("  Building ERA5 grid cell polygons...")
    grid_cells = []
    for j, lat in enumerate(lats):
        for i, lon in enumerate(lons):
            cell_geom = box(
                lon - dlon/2, lat - dlat/2,
                lon + dlon/2, lat + dlat/2,
            )
            grid_cells.append({"grid_j": j, "grid_i": i, "geometry": cell_geom})
    era5_grid = gpd.GeoDataFrame(grid_cells, crs="EPSG:4326")

    # Intersect ERA5 grid with healthsheds → compute area weights
    print("  Computing area-weighted intersection (this may take a few minutes)...")
    hs_proj = hs[["fs_uid", "geometry"]].to_crs(epsg=32738)
    grid_proj = era5_grid.to_crs(epsg=32738)

    overlay = gpd.overlay(hs_proj, grid_proj, how="intersection")
    overlay["intersect_area"] = overlay.geometry.area

    hs_areas = hs_proj.copy()
    hs_areas["total_area"] = hs_areas.geometry.area
    overlay = overlay.merge(hs_areas[["fs_uid", "total_area"]], on="fs_uid")
    overlay["weight"] = overlay["intersect_area"] / overlay["total_area"]

    # Build weight lookup: fs_uid → [(grid_j, grid_i, weight), ...]
    weight_lookup = {}
    for _, row in overlay.iterrows():
        uid = row["fs_uid"]
        if uid not in weight_lookup:
            weight_lookup[uid] = []
        weight_lookup[uid].append((int(row["grid_j"]), int(row["grid_i"]), row["weight"]))

    print(f"  Overlay computed: {len(overlay)} intersections, "
          f"{len(weight_lookup)} healthsheds with climate data")

    # Extract monthly t2m per healthshed using area weights
    print("  Extracting area-weighted temperatures per healthshed per month...")
    t2m = ds["t2m"].values  # shape (108, 65, 33), in Kelvin
    times = pd.DatetimeIndex(ds.time.values)

    monthly_records = []
    for t_idx in range(len(times)):
        year = times[t_idx].year
        month = times[t_idx].month
        grid_vals = t2m[t_idx]  # shape (65, 33)

        for uid, weights in weight_lookup.items():
            weighted_sum = 0.0
            total_weight = 0.0
            for gj, gi, w in weights:
                v = grid_vals[gj, gi]
                if not np.isnan(v) and v > 100:  # Valid temperature in Kelvin
                    weighted_sum += v * w
                    total_weight += w

            if total_weight > 0:
                temp_c = weighted_sum / total_weight - 273.15  # K → °C
                monthly_records.append({
                    "fs_uid": uid,
                    "year": year,
                    "month": month,
                    "t2m_celsius": temp_c,
                })

    monthly_df = pd.DataFrame(monthly_records)
    print(f"  Monthly climate data: {len(monthly_df)} records, "
          f"{monthly_df['fs_uid'].nunique()} healthsheds")

    # Save monthly for future panel analysis
    monthly_df.to_csv(CLIMATE_MONTHLY, index=False)
    print(f"  Saved monthly climate to {CLIMATE_MONTHLY}")

    # ── Compute summaries (2016–2024 multi-year averages) ──
    # Annual mean temperature
    annual_mean = monthly_df.groupby("fs_uid")["t2m_celsius"].mean().reset_index()
    annual_mean.columns = ["fs_uid", "annual_mean_temp"]

    # Warm season mean (Nov-Apr)
    warm = monthly_df[monthly_df["month"].isin(WARM_MONTHS)]
    warm_mean = warm.groupby("fs_uid")["t2m_celsius"].mean().reset_index()
    warm_mean.columns = ["fs_uid", "warm_season_temp"]

    # Temperature variability: average within-year SD
    yearly_sd = (monthly_df.groupby(["fs_uid", "year"])["t2m_celsius"]
                 .std().reset_index())
    yearly_sd.columns = ["fs_uid", "year", "yearly_sd"]
    temp_var = yearly_sd.groupby("fs_uid")["yearly_sd"].mean().reset_index()
    temp_var.columns = ["fs_uid", "temp_variability"]

    summary = annual_mean.merge(warm_mean, on="fs_uid", how="outer")
    summary = summary.merge(temp_var, on="fs_uid", how="outer")

    print(f"  Climate summary: {len(summary)} healthsheds")
    print(f"    Mean temp: {summary['annual_mean_temp'].mean():.1f}°C "
          f"(range {summary['annual_mean_temp'].min():.1f}–"
          f"{summary['annual_mean_temp'].max():.1f}°C)")

    ds.close()
    return summary, monthly_df


# ═══════════════════════════════════════════════════════════════════════════════
# 6. POPULATION DATA
# ═══════════════════════════════════════════════════════════════════════════════

def load_population(hs: gpd.GeoDataFrame) -> pd.DataFrame:
    """
    Load population data, compute density and growth rate.
    """
    print("[6/7] Loading population data...")
    pop = pd.read_csv(POP_CSV)

    # Population for analysis year
    pop_year = pop[pop["year"] == ANALYSIS_YEAR][["fs_uid", POP_COL]].copy()
    pop_year.columns = ["fs_uid", "population"]

    # Population growth rate: average annual % change
    pop_wide = pop.pivot(index="fs_uid", columns="year", values=POP_COL)
    first_year = pop_wide.columns.min()
    last_year = pop_wide.columns.max()
    n_years = last_year - first_year
    pop_wide["growth_rate"] = ((pop_wide[last_year] / pop_wide[first_year]) ** (1/n_years) - 1) * 100
    growth = pop_wide[["growth_rate"]].reset_index()
    growth.columns = ["fs_uid", "pop_growth_rate"]

    # Merge with area for population density
    area = hs[["fs_uid", "area_km2"]].copy()
    result = pop_year.merge(growth, on="fs_uid", how="left")
    result = result.merge(area, on="fs_uid", how="left")
    result["population_density"] = result["population"] / result["area_km2"]

    print(f"  Population: {len(result)} healthsheds, "
          f"total pop {result['population'].sum()/1e6:.1f}M")
    return result


# ═══════════════════════════════════════════════════════════════════════════════
# 7. GEOGRAPHIC VARIABLES
# ═══════════════════════════════════════════════════════════════════════════════

def compute_distance_to_coast(hs: gpd.GeoDataFrame) -> pd.DataFrame:
    """Compute distance from each healthshed centroid to nearest coastline (km)."""
    print("[7/7] Computing distance to coast...")
    coastline = gpd.read_file(COASTLINE_SHP)

    # Project both to UTM 38S for distance in metres
    hs_proj = hs[["fs_uid", "geometry"]].to_crs(epsg=32738)
    coast_proj = coastline.to_crs(epsg=32738)
    coast_union = coast_proj.geometry.unary_union

    centroids = hs_proj.geometry.centroid
    distances_m = centroids.distance(coast_union)
    result = pd.DataFrame({
        "fs_uid": hs_proj["fs_uid"],
        "distance_to_coast": distances_m / 1000,  # km
    })
    print(f"  Distance range: {result['distance_to_coast'].min():.1f}–"
          f"{result['distance_to_coast'].max():.1f} km")
    return result


# ═══════════════════════════════════════════════════════════════════════════════
# 8. BUILD FULL DATASET
# ═══════════════════════════════════════════════════════════════════════════════

def build_full_dataset() -> pd.DataFrame:
    """
    Main pipeline: load all data sources, merge into one healthshed-level dataset,
    compute incidence rates, and save to CSV.
    """
    print("=" * 70)
    print("BUILDING HEALTHSHED-LEVEL DATASET")
    print("=" * 70)

    # Load healthsheds
    hs = load_healthsheds()

    # Build clinic mapping
    clinic_hs = build_clinic_healthshed_map(hs)

    # Load each data source
    health = load_health_data(clinic_hs)
    wealth = load_wealth_data(hs)
    climate, _ = load_climate_data(hs)
    population = load_population(hs)
    coast = compute_distance_to_coast(hs)

    # ── Merge everything ──
    print("\n" + "=" * 70)
    print("MERGING DATASETS")
    print("=" * 70)

    df = hs[["fs_uid", "area_km2"]].copy()
    df = df.merge(population, on="fs_uid", how="left", suffixes=("", "_pop"))
    df = df.merge(wealth, on="fs_uid", how="left")
    df = df.merge(health, on="fs_uid", how="left")
    df = df.merge(climate, on="fs_uid", how="left")
    df = df.merge(coast, on="fs_uid", how="left")

    # ── Compute incidence rates ──
    print("\nComputing incidence rates (per 1,000 population)...")
    case_cols = [c for c in df.columns if c.endswith("_cases")]
    for col in case_cols:
        rate_name = col.replace("_cases", "_rate")
        df[rate_name] = (df[col] / df["population"]) * 1000

    # Maternal special rates
    if "deliveries_total_cases" in df.columns and "deliveries_under18_cases" in df.columns:
        df["adolescent_delivery_prop"] = (
            df["deliveries_under18_cases"] / df["deliveries_total_cases"]
        ).replace([np.inf, -np.inf], np.nan)

    # Aggregate disease burden (H7): sum of malaria + diarrhea + ARI + malnutrition rates
    burden_cols = ["malaria_rate", "diarrhea_rate", "ari_rate", "malnutrition_rate"]
    existing_burden = [c for c in burden_cols if c in df.columns]
    if existing_burden:
        df["aggregate_burden"] = df[existing_burden].sum(axis=1)

    # ── Outlier filtering ──
    # Identify healthsheds with implausible data patterns
    print("\nOutlier detection...")
    outlier_records = []  # (fs_uid, reason)

    rate_cols = [c for c in df.columns if c.endswith("_rate")]

    # Rule 1: Any single disease rate > 10,000/1K (10× the population in a year)
    for col in rate_cols:
        extreme = df[df[col] > 10000]
        for _, row in extreme.iterrows():
            case_col = col.replace("_rate", "_cases")
            disease = col.replace("_rate", "").replace("_", " ").title()
            outlier_records.append({
                "fs_uid": row["fs_uid"],
                "reason": f"{disease} rate {row[col]:.0f}/1K",
                "category": f"{disease} > 10K/1K",
                "population": row["population"],
            })

    # Rule 2: Adolescent delivery proportion > 1.0 (logically impossible)
    if "adolescent_delivery_prop" in df.columns:
        bad_prop = df[df["adolescent_delivery_prop"] > 1.0]
        for _, row in bad_prop.iterrows():
            outlier_records.append({
                "fs_uid": row["fs_uid"],
                "reason": f"Under-18 deliveries > total deliveries (prop={row['adolescent_delivery_prop']:.2f})",
                "category": "Delivery data error",
                "population": row["population"],
            })

    # Rule 3: Healthsheds extreme across multiple indicators (>P99.5 in 3+ disease rates)
    thresholds = {col: df[col].quantile(0.995) for col in rate_cols}
    for idx, row in df.iterrows():
        n_extreme = sum(1 for col in rate_cols if row[col] > thresholds[col] * 3)
        if n_extreme >= 3:
            already = any(r["fs_uid"] == row["fs_uid"] for r in outlier_records)
            if not already:
                outlier_records.append({
                    "fs_uid": row["fs_uid"],
                    "reason": f"Extreme in {n_extreme} disease rates simultaneously",
                    "category": "Multi-disease outlier",
                    "population": row["population"],
                })

    # Deduplicate UIDs and report
    outlier_df = pd.DataFrame(outlier_records)
    if len(outlier_df) > 0:
        outlier_uids = set(outlier_df["fs_uid"].unique())
        # Consolidate reasons per UID
        for uid in sorted(outlier_uids):
            reasons = outlier_df[outlier_df["fs_uid"] == uid]
            pop = reasons["population"].iloc[0]
            reason_strs = "; ".join(reasons["reason"].unique())
            print(f"  OUTLIER: {uid} (pop={pop:.0f}) — {reason_strs}")

        # Save outlier details for the map
        outlier_summary = (outlier_df.groupby("fs_uid")
                          .agg({"reason": lambda x: "; ".join(x.unique()),
                                "category": lambda x: list(x.unique())[0],
                                "population": "first"})
                          .reset_index())
        outlier_path = OUTPUT_DATA_DIR / "excluded_healthsheds.csv"
        outlier_summary.to_csv(outlier_path, index=False)
        print(f"  Saved outlier details: {outlier_path}")

        n_before = len(df)
        df = df[~df["fs_uid"].isin(outlier_uids)].copy()
        print(f"  Removed {n_before - len(df)} healthshed(s)")

        # Recompute aggregate burden after removal
        if existing_burden:
            df["aggregate_burden"] = df[existing_burden].sum(axis=1)
    else:
        print("  No outliers detected.")

    # Drop area_km2 duplicate if present
    if "area_km2_pop" in df.columns:
        df.drop(columns=["area_km2_pop"], inplace=True)

    # ── Validation ──
    print("\n" + "=" * 70)
    print("DATASET VALIDATION")
    print("=" * 70)
    print(f"Final shape: {df.shape}")
    print(f"Healthsheds: {df['fs_uid'].nunique()}")
    print(f"\nMissing values per column:")
    for col in sorted(df.columns):
        n_miss = df[col].isna().sum()
        if n_miss > 0:
            print(f"  {col}: {n_miss}/{len(df)} ({n_miss/len(df)*100:.1f}%)")

    # Sanity checks
    rate_cols = [c for c in df.columns if c.endswith("_rate")]
    for col in rate_cols:
        neg = (df[col] < 0).sum()
        if neg > 0:
            print(f"  WARNING: {col} has {neg} negative values!")

    if "iwi" in df.columns:
        oob = ((df["iwi"] < 0) | (df["iwi"] > 100)).sum()
        if oob > 0:
            print(f"  WARNING: IWI has {oob} out-of-range values!")

    # Save
    df.to_csv(HEALTHSHED_DATASET, index=False)
    print(f"\nSaved to: {HEALTHSHED_DATASET}")
    print(f"Columns: {list(df.columns)}")

    return df
