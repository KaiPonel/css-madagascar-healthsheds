#!/usr/bin/env python3
"""
H1: Wealth and Infectious Disease Burden

Tests: Healthsheds with lower wealth (IWI) exhibit higher incidence rates
of infectious diseases (malaria, diarrheal diseases, acute respiratory infections).

Method:
    - Spearman correlations: IWI vs each disease rate
    - OLS regressions: disease_rate ~ IWI + annual_mean_temp + population_density
    - Robust standard errors (HC1)
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from shared.config import HEALTHSHED_DATASET, FIGURES_DIR, PLOT_STYLE
from shared.stats_utils import (
    run_ols, ols_summary_dict, spearman_corr,
    format_regression_latex, scatter_with_regression, save_figure,
)

plt.rcParams.update(PLOT_STYLE)

def main():
    print("=" * 70)
    print("H1: Wealth and Infectious Disease Burden")
    print("=" * 70)

    df = pd.read_csv(HEALTHSHED_DATASET)
    diseases = {
        "malaria_rate": "Malaria incidence (per 1,000)",
        "diarrhea_rate": "Diarrheal disease incidence (per 1,000)",
        "ari_rate": "ARI incidence (per 1,000)",
    }
    controls = ["annual_mean_temp", "population_density"]

    # ── Spearman correlations ──
    print("\n--- Spearman Correlations ---")
    for col, label in diseases.items():
        sp = spearman_corr(df, "iwi", col)
        print(f"  IWI vs {label}: ρ={sp['rho']:.4f}, p={sp['p']:.2e}, n={sp['n']}")

    # ── OLS Regressions ──
    print("\n--- OLS Regressions (HC1) ---")
    models = []
    labels = []
    for col, label in diseases.items():
        model = run_ols(df, col, ["iwi"] + controls)
        summary = ols_summary_dict(model, label)
        models.append(summary)
        labels.append(label.split("(")[0].strip())
        print(f"\n  {label}:")
        print(f"    IWI coef: {model.params['iwi']:.3f} (SE={model.bse['iwi']:.3f}, "
              f"p={model.pvalues['iwi']:.4f})")
        print(f"    R² = {model.rsquared:.4f}, N = {int(model.nobs)}")
        print(model.summary().tables[1])

    # ── LaTeX Table ──
    format_regression_latex(
        models, labels,
        filename="h1_wealth_infectious_table.tex",
        caption="OLS regression: Wealth (IWI) and infectious disease incidence rates. "
                "Controls: annual mean temperature, population density. "
                "Robust standard errors (HC1) in parentheses.",
        label="tab:h1_regression",
    )

    # ── Scatter Plots ──
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    for idx, (col, label) in enumerate(diseases.items()):
        ax = axes[idx]
        clean = df[["iwi", col]].dropna()
        ax.scatter(clean["iwi"], clean[col], alpha=0.2, s=8, color="#4C72B0")
        z = np.polyfit(clean["iwi"], clean[col], 1)
        p = np.poly1d(z)
        x_range = np.linspace(clean["iwi"].min(), clean["iwi"].max(), 100)
        ax.plot(x_range, p(x_range), "r-", linewidth=1.5)
        sp = spearman_corr(clean, "iwi", col)
        ax.annotate(f"ρ = {sp['rho']:.3f}\np = {sp['p']:.2e}",
                    xy=(0.95, 0.95), xycoords="axes fraction",
                    fontsize=9, ha="right", va="top",
                    bbox=dict(boxstyle="round,pad=0.3", facecolor="wheat", alpha=0.7))
        ax.set_xlabel("Mean IWI")
        ax.set_ylabel(label)
        ax.set_title(label.split("(")[0].strip())

    plt.suptitle("H1: Wealth (IWI) vs Infectious Disease Incidence", fontsize=14, y=1.02)
    plt.tight_layout()
    save_figure(fig, "h1_wealth_infectious_scatter.pdf")

    print("\n✅ H1 complete")

if __name__ == "__main__":
    main()
