#!/usr/bin/env python3
"""
H2: Wealth and Malnutrition
H3: Wealth and Maternal/Neonatal Health
H4: Infrastructure as Mediator

These three hypotheses are closely related (wealth → health pathway)
and are implemented together for efficiency.

H2: IWI vs malnutrition_rate
H3: IWI vs neonatal_pathologies_rate, stillbirths_rate, adolescent_delivery_prop
H4: Mediation analysis — does adding infrastructure (dst_hosp, dist_road)
    reduce the IWI coefficient?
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
    mediation_comparison,
)

plt.rcParams.update(PLOT_STYLE)


def run_h2(df):
    """H2: Wealth and Malnutrition."""
    print("\n" + "=" * 70)
    print("H2: Wealth and Malnutrition")
    print("=" * 70)

    controls = ["annual_mean_temp", "population_density"]
    sp = spearman_corr(df, "iwi", "malnutrition_rate")
    print(f"  Spearman IWI vs Malnutrition: ρ={sp['rho']:.4f}, p={sp['p']:.2e}, n={sp['n']}")

    model = run_ols(df, "malnutrition_rate", ["iwi"] + controls)
    summary = ols_summary_dict(model, "Malnutrition")
    print(f"  IWI coef: {model.params['iwi']:.3f} (p={model.pvalues['iwi']:.4f})")
    print(f"  R² = {model.rsquared:.4f}")
    print(model.summary().tables[1])

    # LaTeX table
    format_regression_latex(
        [summary], ["Malnutrition rate"],
        filename="h2_wealth_malnutrition_table.tex",
        caption="OLS regression: Wealth (IWI) and malnutrition incidence rate.",
        label="tab:h2_regression",
    )

    # Scatter plot
    scatter_with_regression(
        df, "iwi", "malnutrition_rate",
        xlabel="Mean IWI", ylabel="Malnutrition rate (per 1,000)",
        title="H2: Wealth vs Malnutrition",
        filename="h2_wealth_malnutrition_scatter.pdf",
    )

    print("✅ H2 complete")
    return summary


def run_h3(df):
    """H3: Wealth and Maternal/Neonatal Health."""
    print("\n" + "=" * 70)
    print("H3: Wealth and Maternal/Neonatal Health")
    print("=" * 70)

    outcomes = {
        "neonatal_pathologies_rate": "Neonatal pathology rate (per 1,000)",
        "stillbirths_rate": "Stillbirth rate (per 1,000)",
        "adolescent_delivery_prop": "Proportion of deliveries <18 years",
    }
    controls = ["annual_mean_temp", "population_density"]

    print("\n--- Spearman Correlations ---")
    for col, label in outcomes.items():
        sp = spearman_corr(df, "iwi", col)
        print(f"  IWI vs {label}: ρ={sp['rho']:.4f}, p={sp['p']:.2e}, n={sp['n']}")

    print("\n--- OLS Regressions ---")
    models = []
    labels = []
    for col, label in outcomes.items():
        model = run_ols(df, col, ["iwi"] + controls)
        summary = ols_summary_dict(model, label)
        models.append(summary)
        labels.append(label.split("(")[0].strip())
        print(f"\n  {label}:")
        print(f"    IWI coef: {model.params['iwi']:.4f} (p={model.pvalues['iwi']:.4f})")
        print(f"    R² = {model.rsquared:.4f}, N = {int(model.nobs)}")

    format_regression_latex(
        models, labels,
        filename="h3_wealth_maternal_table.tex",
        caption="OLS regression: Wealth (IWI) and maternal/neonatal outcomes.",
        label="tab:h3_regression",
    )

    # Scatter plots
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    for idx, (col, label) in enumerate(outcomes.items()):
        ax = axes[idx]
        clean = df[["iwi", col]].dropna()
        ax.scatter(clean["iwi"], clean[col], alpha=0.2, s=8, color="#CC6677")
        z = np.polyfit(clean["iwi"], clean[col], 1)
        p = np.poly1d(z)
        x_range = np.linspace(clean["iwi"].min(), clean["iwi"].max(), 100)
        ax.plot(x_range, p(x_range), "k-", linewidth=1.5)
        sp = spearman_corr(clean, "iwi", col)
        ax.annotate(f"ρ = {sp['rho']:.3f}\np = {sp['p']:.2e}",
                    xy=(0.95, 0.95), xycoords="axes fraction",
                    fontsize=9, ha="right", va="top",
                    bbox=dict(boxstyle="round,pad=0.3", facecolor="wheat", alpha=0.7))
        ax.set_xlabel("Mean IWI")
        ax.set_ylabel(label)
        ax.set_title(label.split("(")[0].strip())

    plt.suptitle("H3: Wealth vs Maternal/Neonatal Outcomes", fontsize=14, y=1.02)
    plt.tight_layout()
    save_figure(fig, "h3_wealth_maternal_scatter.pdf")

    print("✅ H3 complete")
    return models


def run_h4(df):
    """H4: Infrastructure as Mediator of Wealth–Health."""
    print("\n" + "=" * 70)
    print("H4: Infrastructure as Mediator of Wealth–Health")
    print("=" * 70)

    diseases = ["malaria_rate", "diarrhea_rate", "ari_rate", "malnutrition_rate"]
    controls = ["annual_mean_temp", "population_density"]
    mediators = ["dst_hosp", "dist_road"]

    results = []
    for disease in diseases:
        med = mediation_comparison(df, disease, "iwi", mediators, controls)
        results.append({
            "outcome": disease.replace("_rate", "").title(),
            "coef_without": med["coef_without"],
            "coef_with": med["coef_with"],
            "pct_change": med["pct_change"],
            "r2_without": med["r2_without"],
            "r2_with": med["r2_with"],
        })
        print(f"\n  {disease}:")
        print(f"    IWI coef without mediators: {med['coef_without']:.3f}")
        print(f"    IWI coef with mediators:    {med['coef_with']:.3f}")
        print(f"    Change: {med['pct_change']:.1f}%")
        print(f"    R² change: {med['r2_without']:.4f} → {med['r2_with']:.4f}")

    # LaTeX mediation table
    result_df = pd.DataFrame(results)
    tex_lines = [
        r"\begin{table}[ht]",
        r"\centering",
        r"\small",
        r"\caption{Mediation analysis: Effect of adding infrastructure variables (distance to hospital, distance to road) on the IWI coefficient.}",
        r"\label{tab:h4_mediation}",
        r"\begin{tabular}{lcccc}",
        r"\toprule",
        r"Outcome & IWI (w/o infra.) & IWI (w/ infra.) & \% Change & $\Delta R^2$ \\",
        r"\midrule",
    ]
    for _, row in result_df.iterrows():
        tex_lines.append(
            f"{row['outcome']} & {row['coef_without']:.3f} & {row['coef_with']:.3f} "
            f"& {row['pct_change']:.1f}\\% & "
            f"+{row['r2_with']-row['r2_without']:.4f} \\\\"
        )
    tex_lines.extend([
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table}",
    ])
    tex = "\n".join(tex_lines)
    outpath = FIGURES_DIR / "h4_mediation_table.tex"
    with open(outpath, "w") as f:
        f.write(tex)
    print(f"\n  Saved LaTeX table: {outpath}")

    # Bar chart
    fig, ax = plt.subplots(figsize=(8, 5))
    x = np.arange(len(results))
    width = 0.35
    ax.bar(x - width/2, [r["coef_without"] for r in results], width,
           label="Without infrastructure", color="#4C72B0", alpha=0.8)
    ax.bar(x + width/2, [r["coef_with"] for r in results], width,
           label="With infrastructure", color="#55A868", alpha=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels([r["outcome"] for r in results])
    ax.set_ylabel("IWI Coefficient")
    ax.set_title("H4: IWI Coefficient With and Without Infrastructure Controls")
    ax.legend()
    ax.axhline(y=0, color="k", linewidth=0.5)
    plt.tight_layout()
    save_figure(fig, "h4_mediation_bar.pdf")

    print("✅ H4 complete")


def main():
    df = pd.read_csv(HEALTHSHED_DATASET)
    run_h2(df)
    run_h3(df)
    run_h4(df)

if __name__ == "__main__":
    main()
