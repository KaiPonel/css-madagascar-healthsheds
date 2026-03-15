#!/usr/bin/env python3
"""
H5: Temperature and Malaria
H6: Temperature and Diarrheal Disease
H7: Temperature Variability and Aggregate Disease Burden
H8: Wealth–Climate Interaction

H5: warm_season_temp → malaria_rate (controls: IWI, pop_density)
H6: warm_season_temp → diarrhea_rate (controls: IWI, pop_density)
H7: temp_variability → aggregate_burden (controls: IWI, pop_density)
H8: IWI × annual_mean_temp interaction → disease rates, with tercile stratification
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from shared.config import HEALTHSHED_DATASET, FIGURES_DIR, PLOT_STYLE
from shared.stats_utils import (
    run_ols, ols_summary_dict, spearman_corr,
    format_regression_latex, scatter_with_regression, save_figure,
)

plt.rcParams.update(PLOT_STYLE)


def run_h5(df):
    """H5: Temperature and Malaria."""
    print("\n" + "=" * 70)
    print("H5: Temperature and Malaria")
    print("=" * 70)

    sp = spearman_corr(df, "warm_season_temp", "malaria_rate")
    print(f"  Spearman: ρ={sp['rho']:.4f}, p={sp['p']:.2e}, n={sp['n']}")

    model = run_ols(df, "malaria_rate", ["warm_season_temp", "iwi", "population_density"])
    summary = ols_summary_dict(model, "Malaria")
    print(f"  warm_season_temp coef: {model.params['warm_season_temp']:.3f} "
          f"(p={model.pvalues['warm_season_temp']:.4f})")
    print(f"  R² = {model.rsquared:.4f}")
    print(model.summary().tables[1])

    format_regression_latex(
        [summary], ["Malaria rate"],
        filename="h5_temp_malaria_table.tex",
        caption="OLS regression: Warm-season temperature and malaria incidence rate.",
        label="tab:h5_regression",
    )

    scatter_with_regression(
        df, "warm_season_temp", "malaria_rate",
        xlabel="Warm-season mean temperature (°C)",
        ylabel="Malaria rate (per 1,000)",
        title="H5: Temperature vs Malaria",
        filename="h5_temp_malaria_scatter.pdf",
    )

    print("✅ H5 complete")
    return summary


def run_h6(df):
    """H6: Temperature and Diarrheal Disease."""
    print("\n" + "=" * 70)
    print("H6: Temperature and Diarrheal Disease")
    print("=" * 70)

    sp = spearman_corr(df, "warm_season_temp", "diarrhea_rate")
    print(f"  Spearman: ρ={sp['rho']:.4f}, p={sp['p']:.2e}, n={sp['n']}")

    model = run_ols(df, "diarrhea_rate", ["warm_season_temp", "iwi", "population_density"])
    summary = ols_summary_dict(model, "Diarrhea")
    print(f"  warm_season_temp coef: {model.params['warm_season_temp']:.3f} "
          f"(p={model.pvalues['warm_season_temp']:.4f})")
    print(f"  R² = {model.rsquared:.4f}")
    print(model.summary().tables[1])

    format_regression_latex(
        [summary], ["Diarrhea rate"],
        filename="h6_temp_diarrhea_table.tex",
        caption="OLS regression: Warm-season temperature and diarrheal disease incidence.",
        label="tab:h6_regression",
    )

    scatter_with_regression(
        df, "warm_season_temp", "diarrhea_rate",
        xlabel="Warm-season mean temperature (°C)",
        ylabel="Diarrhea rate (per 1,000)",
        title="H6: Temperature vs Diarrheal Disease",
        filename="h6_temp_diarrhea_scatter.pdf",
    )

    print("✅ H6 complete")
    return summary


def run_h7(df):
    """H7: Temperature Variability and Aggregate Disease Burden."""
    print("\n" + "=" * 70)
    print("H7: Temperature Variability and Aggregate Disease Burden")
    print("=" * 70)

    sp = spearman_corr(df, "temp_variability", "aggregate_burden")
    print(f"  Spearman: ρ={sp['rho']:.4f}, p={sp['p']:.2e}, n={sp['n']}")

    model = run_ols(df, "aggregate_burden", ["temp_variability", "iwi", "population_density"])
    summary = ols_summary_dict(model, "Aggregate burden")
    print(f"  temp_variability coef: {model.params['temp_variability']:.3f} "
          f"(p={model.pvalues['temp_variability']:.4f})")
    print(f"  R² = {model.rsquared:.4f}")
    print(model.summary().tables[1])

    format_regression_latex(
        [summary], ["Aggregate burden"],
        filename="h7_temp_variability_table.tex",
        caption="OLS regression: Temperature variability and aggregate disease burden "
                "(malaria + diarrhea + ARI + malnutrition).",
        label="tab:h7_regression",
    )

    scatter_with_regression(
        df, "temp_variability", "aggregate_burden",
        xlabel="Temperature variability (mean within-year SD, °C)",
        ylabel="Aggregate burden (per 1,000)",
        title="H7: Temperature Variability vs Aggregate Disease Burden",
        filename="h7_temp_variability_scatter.pdf",
    )

    print("✅ H7 complete")
    return summary


def run_h8(df):
    """H8: Wealth–Climate Interaction."""
    print("\n" + "=" * 70)
    print("H8: Wealth × Climate Interaction")
    print("=" * 70)

    # Create interaction term
    df_clean = df[["malaria_rate", "diarrhea_rate", "ari_rate",
                   "iwi", "annual_mean_temp", "population_density"]].dropna().copy()
    df_clean["iwi_x_temp"] = df_clean["iwi"] * df_clean["annual_mean_temp"]

    diseases = {
        "malaria_rate": "Malaria",
        "diarrhea_rate": "Diarrhea",
        "ari_rate": "ARI",
    }

    # Main interaction model
    print("\n--- Interaction Models ---")
    models = []
    labels = []
    for col, label in diseases.items():
        model = run_ols(df_clean, col,
                       ["iwi", "annual_mean_temp", "iwi_x_temp", "population_density"])
        summary = ols_summary_dict(model, label)
        models.append(summary)
        labels.append(label)
        interaction_p = model.pvalues.get("iwi_x_temp", np.nan)
        print(f"\n  {label}:")
        print(f"    Interaction coef: {model.params.get('iwi_x_temp', 0):.4f} "
              f"(p={interaction_p:.4f})")
        print(f"    R² = {model.rsquared:.4f}")

    format_regression_latex(
        models, labels,
        filename="h8_interaction_table.tex",
        caption="OLS regression with IWI × Temperature interaction term.",
        label="tab:h8_regression",
    )

    # Tercile-stratified analysis
    print("\n--- Tercile-Stratified Analysis ---")
    df_clean["iwi_tercile"] = pd.qcut(df_clean["iwi"], 3, labels=["Low", "Mid", "High"])
    tercile_results = []
    for disease, label in diseases.items():
        print(f"\n  {label}:")
        for tercile in ["Low", "Mid", "High"]:
            sub = df_clean[df_clean["iwi_tercile"] == tercile]
            if len(sub) < 30:
                continue
            model = run_ols(sub, disease, ["annual_mean_temp", "population_density"])
            coef = model.params.get("annual_mean_temp", np.nan)
            se = model.bse.get("annual_mean_temp", np.nan)
            pval = model.pvalues.get("annual_mean_temp", np.nan)
            tercile_results.append({
                "disease": label, "tercile": tercile,
                "temp_coef": coef, "temp_se": se, "temp_p": pval,
                "n": int(model.nobs),
            })
            print(f"    {tercile} IWI: temp_coef={coef:.3f} (SE={se:.3f}, p={pval:.4f}), "
                  f"n={int(model.nobs)}")

    # Tercile comparison plot
    if tercile_results:
        tdf = pd.DataFrame(tercile_results)
        fig, axes = plt.subplots(1, 3, figsize=(14, 5))
        for idx, disease in enumerate(diseases.values()):
            ax = axes[idx]
            sub = tdf[tdf["disease"] == disease]
            x = np.arange(len(sub))
            ax.bar(x, sub["temp_coef"], yerr=1.96 * sub["temp_se"],
                   color=["#CC6677", "#DDCC77", "#88CCEE"], capsize=4)
            ax.set_xticks(x)
            ax.set_xticklabels(sub["tercile"])
            ax.set_xlabel("IWI Tercile")
            ax.set_ylabel("Temperature coefficient")
            ax.set_title(disease)
            ax.axhline(y=0, color="k", linewidth=0.5)

        plt.suptitle("H8: Temperature Effect on Disease by Wealth Tercile",
                     fontsize=13, y=1.02)
        plt.tight_layout()
        save_figure(fig, "h8_tercile_comparison.pdf")

    print("\n✅ H8 complete")


def main():
    df = pd.read_csv(HEALTHSHED_DATASET)
    run_h5(df)
    run_h6(df)
    run_h7(df)
    run_h8(df)

if __name__ == "__main__":
    main()
