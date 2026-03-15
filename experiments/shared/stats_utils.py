"""
Shared statistical utilities for hypothesis testing.

Provides wrappers for OLS regression (with HC1 robust SE), Spearman correlation,
mediation analysis, and LaTeX table formatting.
"""

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats
from pathlib import Path

from shared.config import FIGURES_DIR, EXPORT_DIR

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns


# ═══════════════════════════════════════════════════════════════════════════════
# OLS REGRESSION
# ═══════════════════════════════════════════════════════════════════════════════

def run_ols(df: pd.DataFrame, y_col: str, x_cols: list[str],
            robust: bool = True, add_constant: bool = True) -> sm.OLS:
    """
    Run OLS regression, optionally with HC1 robust standard errors.
    Drops rows with any NaN in the used columns.

    Returns:
        statsmodels RegressionResultsWrapper
    """
    cols = [y_col] + x_cols
    clean = df[cols].dropna()
    y = clean[y_col]
    X = clean[x_cols]
    if add_constant:
        X = sm.add_constant(X)

    model = sm.OLS(y, X).fit(cov_type="HC1" if robust else "nonrobust")
    return model


def ols_summary_dict(model, label: str = "") -> dict:
    """Extract key regression metrics into a dictionary."""
    return {
        "label": label,
        "n_obs": int(model.nobs),
        "r_squared": model.rsquared,
        "adj_r_squared": model.rsquared_adj,
        "f_stat": model.fvalue if hasattr(model, 'fvalue') else None,
        "f_pvalue": model.f_pvalue if hasattr(model, 'f_pvalue') else None,
        "coefficients": {
            name: {
                "coef": model.params[name],
                "se": model.bse[name],
                "t": model.tvalues[name],
                "p": model.pvalues[name],
                "ci_low": model.conf_int().loc[name, 0],
                "ci_high": model.conf_int().loc[name, 1],
            }
            for name in model.params.index
        },
    }


# ═══════════════════════════════════════════════════════════════════════════════
# SPEARMAN CORRELATION
# ═══════════════════════════════════════════════════════════════════════════════

def spearman_corr(df: pd.DataFrame, col1: str, col2: str) -> dict:
    """Compute Spearman rank correlation between two columns (NaN-safe)."""
    clean = df[[col1, col2]].dropna()
    if len(clean) < 3:
        return {"rho": np.nan, "p": np.nan, "n": len(clean)}
    rho, p = stats.spearmanr(clean[col1], clean[col2])
    return {"rho": rho, "p": p, "n": len(clean)}


def spearman_matrix(df: pd.DataFrame, cols: list[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Compute pairwise Spearman correlation matrix.
    Returns (rho_matrix, p_matrix).
    """
    n = len(cols)
    rho_mat = np.ones((n, n))
    p_mat = np.zeros((n, n))

    for i in range(n):
        for j in range(i+1, n):
            result = spearman_corr(df, cols[i], cols[j])
            rho_mat[i, j] = rho_mat[j, i] = result["rho"]
            p_mat[i, j] = p_mat[j, i] = result["p"]

    return (
        pd.DataFrame(rho_mat, index=cols, columns=cols),
        pd.DataFrame(p_mat, index=cols, columns=cols),
    )


# ═══════════════════════════════════════════════════════════════════════════════
# MEDIATION ANALYSIS
# ═══════════════════════════════════════════════════════════════════════════════

def mediation_comparison(df: pd.DataFrame, y_col: str, treatment: str,
                          mediators: list[str], controls: list[str]) -> dict:
    """
    Compare coefficients with and without mediator variables.
    Returns dict with models and coefficient change.
    """
    model_a = run_ols(df, y_col, [treatment] + controls)
    model_b = run_ols(df, y_col, [treatment] + mediators + controls)

    coef_a = model_a.params[treatment]
    coef_b = model_b.params[treatment]
    pct_change = (coef_b - coef_a) / abs(coef_a) * 100 if coef_a != 0 else np.nan

    return {
        "model_without_mediators": model_a,
        "model_with_mediators": model_b,
        "coef_without": coef_a,
        "coef_with": coef_b,
        "pct_change": pct_change,
        "r2_without": model_a.rsquared,
        "r2_with": model_b.rsquared,
    }


# ═══════════════════════════════════════════════════════════════════════════════
# LATEX TABLE FORMATTING
# ═══════════════════════════════════════════════════════════════════════════════

def _significance_stars(p: float) -> str:
    if p < 0.001:
        return "***"
    elif p < 0.01:
        return "**"
    elif p < 0.05:
        return "*"
    return ""


def format_regression_latex(models: list[dict], dep_var_labels: list[str],
                             filename: str, caption: str = "",
                             label: str = "") -> str:
    """
    Format multiple OLS results into a LaTeX regression table.
    models: list of ols_summary_dict outputs
    """
    n_models = len(models)

    # Collect all coefficient names (excluding constant)
    all_vars = []
    for m in models:
        for v in m["coefficients"]:
            if v != "const" and v not in all_vars:
                all_vars.append(v)

    lines = []
    lines.append(r"\begin{table}[ht]")
    lines.append(r"\centering")
    lines.append(r"\small")
    if caption:
        lines.append(f"\\caption{{{caption}}}")
    if label:
        lines.append(f"\\label{{{label}}}")

    col_spec = "l" + "c" * n_models
    lines.append(f"\\begin{{tabular}}{{{col_spec}}}")
    lines.append(r"\toprule")

    # Header
    header = " & ".join([""] + [f"({i+1}) {lbl}" for i, lbl in enumerate(dep_var_labels)])
    lines.append(header + r" \\")
    lines.append(r"\midrule")

    # Coefficients
    for var in all_vars:
        coef_cells = []
        se_cells = []
        for m in models:
            if var in m["coefficients"]:
                c = m["coefficients"][var]
                stars = _significance_stars(c["p"])
                coef_cells.append(f"{c['coef']:.3f}{stars}")
                se_cells.append(f"({c['se']:.3f})")
            else:
                coef_cells.append("")
                se_cells.append("")

        var_display = var.replace("_", r"\_")
        lines.append(f"{var_display} & " + " & ".join(coef_cells) + r" \\")
        lines.append("& " + " & ".join(se_cells) + r" \\[3pt]")

    lines.append(r"\midrule")

    # Model stats
    n_cells = [str(m["n_obs"]) for m in models]
    r2_cells = [f"{m['r_squared']:.3f}" for m in models]
    lines.append("N & " + " & ".join(n_cells) + r" \\")
    lines.append("$R^2$ & " + " & ".join(r2_cells) + r" \\")
    lines.append(r"\bottomrule")
    lines.append(r"\end{tabular}")

    # Note about significance
    lines.append(r"\begin{tablenotes}")
    lines.append(r"\small")
    lines.append(r"\item Note: Robust standard errors (HC1) in parentheses. "
                 r"* $p<0.05$, ** $p<0.01$, *** $p<0.001$.")
    lines.append(r"\end{tablenotes}")
    lines.append(r"\end{table}")

    tex = "\n".join(lines)

    # Save to file
    outpath = EXPORT_DIR / "figures" / "results" / filename
    outpath.parent.mkdir(parents=True, exist_ok=True)
    with open(outpath, "w") as f:
        f.write(tex)
    print(f"  Saved LaTeX table: {outpath}")

    return tex


# ═══════════════════════════════════════════════════════════════════════════════
# PLOTTING HELPERS
# ═══════════════════════════════════════════════════════════════════════════════

def save_figure(fig, name: str):
    """Save matplotlib figure to the export directory."""
    outpath = FIGURES_DIR / name
    outpath.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(outpath, bbox_inches="tight", dpi=300)
    plt.close(fig)
    print(f"  Saved figure: {outpath}")


def scatter_with_regression(df: pd.DataFrame, x_col: str, y_col: str,
                             xlabel: str = "", ylabel: str = "",
                             title: str = "", filename: str = "",
                             hue_col: str = None):
    """Create scatter plot with regression line and Spearman annotation."""
    from shared.config import PLOT_STYLE
    plt.rcParams.update(PLOT_STYLE)

    clean = df[[x_col, y_col] + ([hue_col] if hue_col else [])].dropna()
    fig, ax = plt.subplots(figsize=(8, 6))

    if hue_col:
        for grp, sub in clean.groupby(hue_col):
            ax.scatter(sub[x_col], sub[y_col], alpha=0.4, s=15, label=grp)
        ax.legend(title=hue_col.replace("_", " ").title())
    else:
        ax.scatter(clean[x_col], clean[y_col], alpha=0.3, s=15, color="#4C72B0")

    # Regression line
    z = np.polyfit(clean[x_col], clean[y_col], 1)
    p = np.poly1d(z)
    x_range = np.linspace(clean[x_col].min(), clean[x_col].max(), 100)
    ax.plot(x_range, p(x_range), "r-", linewidth=1.5, alpha=0.8)

    # Spearman annotation
    sp = spearman_corr(clean, x_col, y_col)
    ax.annotate(f"ρ = {sp['rho']:.3f}, p = {sp['p']:.2e}, n = {sp['n']}",
                xy=(0.05, 0.95), xycoords="axes fraction",
                fontsize=9, ha="left", va="top",
                bbox=dict(boxstyle="round,pad=0.3", facecolor="wheat", alpha=0.7))

    ax.set_xlabel(xlabel or x_col.replace("_", " ").title())
    ax.set_ylabel(ylabel or y_col.replace("_", " ").title())
    ax.set_title(title)

    if filename:
        save_figure(fig, filename)
    return fig, ax
