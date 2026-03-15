"""
Shared configuration for the Madagascar Healthshed hypothesis experiments.
Paths, constants, and disease category → variable mappings.
"""
import os
from pathlib import Path

# ── Project Paths ─────────────────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent  # CSSProject
DATA_DIR = PROJECT_ROOT / "Data"
EXPERIMENTS_DIR = PROJECT_ROOT / "experiments"
OUTPUT_DATA_DIR = EXPERIMENTS_DIR / "data"
EXPORT_DIR = EXPERIMENTS_DIR / "export"
FIGURES_DIR = EXPORT_DIR / "figures" / "results"

# Raw data paths
POP_CSV = DATA_DIR / "population" / "population_madagascar.csv"
WEALTH_SHP = DATA_DIR / "wealth_index" / "data_files" / "Madagascar_estimated_wealth_index_with_explanatory_variables.shp"
HEALTHSHEDS_SHP = DATA_DIR / "shapefiles" / "healthsheds" / "healthsheds2022.shp"
COASTLINE_SHP = DATA_DIR / "shapefiles" / "coastline" / "madagascar_coastline.shp"
CLIMATE_GRIB = DATA_DIR / "climate exposure data" / "exposure_data_2024.grib"
CLINIC_META_CSV = DATA_DIR / "clinics data" / "extracted" / "Clinics Data" / "Miscellanous Files" / "clinic_spatial_metadata.csv"
DIAGNOSIS_DICT_CSV = DATA_DIR / "clinics data" / "extracted" / "Clinics Data" / "diagnosis_dictionary_translated.csv"
FEATHER_DIR = DATA_DIR / "clinics data" / "extracted" / "Clinics Data" / "Clinic Data Files"

# Output paths
HEALTHSHED_DATASET = OUTPUT_DATA_DIR / "healthshed_dataset.csv"
CLIMATE_MONTHLY = OUTPUT_DATA_DIR / "climate_monthly.csv"
CLUSTER_ASSIGNMENTS = OUTPUT_DATA_DIR / "cluster_assignments.csv"

# Ensure output dirs exist
OUTPUT_DATA_DIR.mkdir(parents=True, exist_ok=True)
FIGURES_DIR.mkdir(parents=True, exist_ok=True)

# ── Constants ─────────────────────────────────────────────────────────────────
ANALYSIS_YEAR = 2024  # Primary cross-sectional year
CLIMATE_YEARS = range(2016, 2025)  # 2016-2024
WARM_MONTHS = [11, 12, 1, 2, 3, 4]  # Nov-Apr (Madagascar hot/wet season)
COASTAL_THRESHOLD_KM = 50  # Healthsheds within 50km of coast use SST
POP_COL = "worldpop100m_biascorr_change"  # Bias-corrected population estimate

# ── IWI + Infrastructure variables from wealth shapefile ──────────────────────
WEALTH_VARS = {
    "est_iwi": "iwi",
    "dst_hosp": "dst_hosp",
    "dist_road": "dist_road",
    "lt5_mean": "nightlights",
    "bldg_ct": "building_count",
}

# ── Disease Category Mapping ──────────────────────────────────────────────────
# Maps our 10 disease categories to keyword patterns in the diagnosis dictionary.
# Matching is done on 'cCode_description_en' (primary) and 'description_en' (fallback).
# Each entry: category_key → (primary_keywords, fallback_keywords, exclude_keywords)

DISEASE_CATEGORIES = {
    "malaria": {
        "primary_kw": ["Simple malaria", "Serious malaria", "Severe malaria"],
        "fallback_kw": ["malaria", "Malaria"],
        "exclude_kw": ["test", "Test", "TDR"],  # Exclude malaria rapid test variables
        "label": "Malaria",
    },
    "diarrhea": {
        "primary_kw": ["Diarrhea", "diarrhea", "(Di) and (dy)"],
        "fallback_kw": ["diarrhea", "Diarrhea", "dysentery"],
        "exclude_kw": [],
        "label": "Diarrheal diseases",
    },
    "ari": {
        "primary_kw": ["Cough or cold", "Pneumonia", "Serious pneumonia"],
        "fallback_kw": ["cough", "Cough", "pneumonia", "Pneumonia"],
        "exclude_kw": ["tuberculosis", "Tuberculosis", "3 weeks"],
        "label": "Acute respiratory infections",
    },
    "malnutrition": {
        "primary_kw": ["Malnutrition"],
        "fallback_kw": ["malnutrition", "Malnutrition", "underweight"],
        "exclude_kw": [],
        "label": "Malnutrition",
    },
    "tuberculosis": {
        "primary_kw": ["tuberculosis", "Tuberculosis", "Toux suspect"],
        "fallback_kw": ["tuberculosis", "Tuberculosis"],
        "exclude_kw": [],
        "label": "Tuberculosis",
    },
    "hypertension": {
        "primary_kw": ["High blood pressure", "HTA"],
        "fallback_kw": ["blood pressure", "HTA", "hypertension"],
        "exclude_kw": [],
        "label": "Hypertension",
    },
    "anemia": {
        "primary_kw": ["Anemia", "anemia"],
        "fallback_kw": ["anemia", "Anemia"],
        "exclude_kw": [],
        "label": "Anemia",
    },
    "parasites": {
        "primary_kw": ["Intestinal parasites"],
        "fallback_kw": ["intestinal parasit", "Intestinal parasit"],
        "exclude_kw": [],
        "label": "Intestinal parasites",
    },
    "diabetes": {
        "primary_kw": ["diabetes", "Diabetes", "Diabète"],
        "fallback_kw": ["diabetes", "Diabetes"],
        "exclude_kw": [],
        "label": "Diabetes",
    },
}

# Maternal/neonatal has special variable mapping (not via cCode_description_en)
MATERNAL_VARS = {
    "deliveries_under18": {
        "keywords": ["Deliveries by Women Aged < 18", "Deliveries by Women Aged <18",
                      "deliveries by women aged < 18", "Accouchement.*moins de 18"],
        "label": "Deliveries <18 years",
    },
    "deliveries_total": {
        "keywords": ["Deliveries in the Center", "Total.*deliveries",
                      "deliveries in the center"],
        "label": "Total deliveries",
    },
    "stillbirths": {
        "keywords": ["Stillbirth", "stillbirth", "mort-n"],
        "label": "Stillbirths",
    },
    "neonatal_pathologies": {
        "keywords": ["neonatal patholog", "Neonatal patholog", "pathologie.*neonatal",
                      "nouveau-n.*patholog"],
        "label": "Neonatal pathologies",
    },
    "maternal_deaths": {
        "keywords": ["Maternal Death", "maternal death", "d.*c.*s maternel"],
        "label": "Maternal deaths",
    },
    "abortions": {
        "keywords": ["Abortion", "abortion", "avortement"],
        "label": "Abortions",
    },
}

# ── Clustering Features (Stage 2) ────────────────────────────────────────────
CLUSTERING_FEATURES = [
    "annual_mean_temp",
    "temp_variability",
    "distance_to_coast",
    "area_km2",
    "dst_hosp",
    "dist_road",
    "population_density",
    "pop_growth_rate",
    "nightlights",
]

# ── GRIB Parameter Codes ─────────────────────────────────────────────────────
GRIB_PARAMS = {
    167: "t2m",    # 2-metre air temperature (K)
    34: "sst",     # Sea surface temperature (K)
    228: "tp",     # Total precipitation (m)
}

# ── Matplotlib style ─────────────────────────────────────────────────────────
PLOT_STYLE = {
    "figure.figsize": (8, 6),
    "figure.dpi": 150,
    "axes.titlesize": 13,
    "axes.labelsize": 11,
    "font.size": 10,
    "legend.fontsize": 9,
    "savefig.bbox": "tight",
    "savefig.dpi": 300,
}
