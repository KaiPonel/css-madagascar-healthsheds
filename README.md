# Spatial Determinants of Health Across Madagascar's Healthsheds

**CSS (Computational Social Science) Course Project — LMU Munich**

This repository contains the analysis code for the paper *"Spatial Determinants of Health Across Madagascar's Healthsheds: The Role of Wealth, Climate, and Demographics"*, submitted as part of the CSS module at the Department of Statistics, LMU Munich.

## Overview

The analysis examines how household wealth, climate, and demographic factors relate to disease incidence across Madagascar's 2,773 health facility catchment areas (healthsheds). It proceeds in two stages:

- **Stage 1 (H1–H8):** Correlation and OLS regression analysis quantifying the relationships between the International Wealth Index (IWI), temperature variables, and health outcomes (malaria, diarrheal disease, ARI, malnutrition, maternal health indicators).
- **Stage 2 (H9–H10):** K-Means clustering on environmental and infrastructural features to identify distinct healthshed contexts, followed by cluster-stratified regressions testing whether the wealth-health gradient varies across contexts.

## Repository Structure

```
├── README.md
├── experiments/
│   ├── build_dataset.py          # Pipeline: raw data → healthshed_dataset.csv
│   ├── run_all.py                # Run all hypothesis experiments
│   ├── requirements.txt          # Python dependencies
│   │
│   ├── shared/                   # Shared utilities
│   │   ├── config.py             # Paths, constants, disease category mappings
│   │   ├── data_loader.py        # Data loading and processing pipeline
│   │   └── stats_utils.py        # Regression, correlation, LaTeX export helpers
│   │
│   ├── stage1/                   # Stage 1 hypothesis scripts
│   │   ├── h01_wealth_infectious.py       # H1: IWI vs malaria, diarrhea, ARI
│   │   ├── h02_h03_h04_wealth_health.py   # H2–H4: malnutrition, maternal, mediation
│   │   ├── h05_h06_h07_h08_climate.py     # H5–H8: temperature, variability, interaction
│   │   └── outlier_map.py                 # Outlier identification and mapping
│   │
│   ├── stage2/                   # Stage 2 hypothesis scripts
│   │   └── clustering_h09_h10.py # Clustering + H9 (context) + H10 (stratification)
│   │
│   ├── data/                     # Derived datasets (see Data section below)
│   │   ├── healthshed_dataset.csv
│   │   ├── cluster_assignments.csv
│   │   └── excluded_healthsheds.csv
│   │
│   └── export/                   # Generated outputs
│       ├── results.tex           # Auto-generated LaTeX results chapter
│       └── figures/results/      # Generated figures and tables (PDF, TEX)
```

## Data

### Derived Data (included in repository)

The `experiments/data/` directory contains pre-built derived datasets that enable running the analysis without access to the raw data:

| File | Description | Size |
|------|-------------|------|
| `healthshed_dataset.csv` | Merged healthshed-level dataset with all variables | ~1.4 MB |
| `cluster_assignments.csv` | K-Means cluster labels for each healthshed | ~55 KB |
| `excluded_healthsheds.csv` | 13 outlier healthsheds with exclusion reasons | ~1 KB |

### Raw Data (not included)

The raw data sources are not included in this repository due to size and licensing constraints. To rebuild `healthshed_dataset.csv` from scratch, place the following in a `Data/` directory at the repository root:

```
Data/
├── climate exposure data/
│   └── exposure_data_2024.grib        # ERA5 reanalysis (ECMWF), monthly t2m and sst
│
├── clinics data/
│   └── extracted/
│       └── Clinics Data/
│           ├── Clinic Data Files/     # Monthly diagnostic reports (.feather)
│           ├── clinic_spatial_metadata.csv
│           └── diagnosis_dictionary_translated.csv
│
├── population/
│   └── population_madagascar.csv      # WorldPop bias-corrected estimates (2010–2024)
│
├── shapefiles/
│   ├── healthsheds/
│   │   └── healthsheds2022.shp        # 2,773 healthshed polygons
│   └── coastline/
│       └── madagascar_coastline.shp   # Madagascar coastline for distance computation
│
└── wealth_index/
    └── data_files/
        └── Madagascar_estimated_wealth_index_with_explanatory_variables.shp
                                        # IWI point observations (73,666 records)
```

**Data sources:**
- **Population:** [WorldPop](https://www.worldpop.org/) — 100m gridded population estimates, bias-corrected to 2022 census
- **Wealth:** International Wealth Index (IWI) — asset-based index, 0–100 scale ([Smits & Steendijk, 2015](https://doi.org/10.1007/s11205-014-0683-x))
- **Health:** DHIS2 / GESIS — monthly diagnostic reports from 2,773 Centres de Santé de Base
- **Climate:** [ERA5](https://cds.climate.copernicus.eu/) — ECMWF reanalysis, 0.25° resolution, 2016–2024

Then run:
```bash
cd experiments
python build_dataset.py
```

## Usage

### Prerequisites

```bash
pip install -r experiments/requirements.txt
```

Requires Python 3.10+. Key dependencies: pandas, geopandas, scipy, statsmodels, scikit-learn, matplotlib, seaborn.

### Running the Analysis

To reproduce all results from the pre-built dataset:

```bash
cd experiments
python run_all.py
```

This runs all hypothesis experiments sequentially (Stage 1: H1–H8, Stage 2: H9–H10) and generates:
- Regression tables as `.tex` files in `export/figures/results/`
- Scatter plots and diagnostic figures as `.pdf` files in `export/figures/results/`

Individual experiment scripts can also be run standalone:

```bash
python -m stage1.h01_wealth_infectious
python -m stage1.h02_h03_h04_wealth_health
python -m stage1.h05_h06_h07_h08_climate
python -m stage2.clustering_h09_h10
```

## Key Findings

1. **Wealth is the strongest correlate of malaria burden** at the healthshed level (ρ = −0.446), with significant but weaker associations for diarrheal diseases, ARI, and malnutrition.
2. **The wealth-health gradient is not spatially uniform.** Cluster-stratified analysis identified four context types; wealth significantly predicts disease incidence in three clusters but not in the Warm Coastal cluster (42% of healthsheds).
3. **Infrastructure partially mediates** the wealth-malaria relationship (7.3% reduction in IWI coefficient), while for ARI and malnutrition, infrastructure variables reveal suppression effects.

## Author

**Kai Ponel** — M.Sc. Data Science, LMU Munich
Supervised by Prof. Dr. Christoph Kern

## License

This project is for academic purposes. Please cite the accompanying paper if you use this code or data.
