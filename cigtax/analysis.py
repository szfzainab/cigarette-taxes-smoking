"""Run every estimate, then write results/ tables and figures/ charts.

Usage:  python -m cigtax.analysis
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from . import data
from .estimators import demean_twoway, ols, tsls

ROOT = Path(__file__).resolve().parents[1]
FIG, RES = ROOT / "figures", ROOT / "results"

TEAL, AMBER, INK, MIST = "#0F766E", "#D97706", "#1F2937", "#E7EFEE"
plt.rcParams.update({
    "font.family": "serif", "font.size": 10.5, "axes.edgecolor": INK, "axes.labelcolor": INK,
    "xtick.color": INK, "ytick.color": INK, "axes.spines.top": False, "axes.spines.right": False,
    "axes.facecolor": "white", "figure.facecolor": "white", "savefig.dpi": 200,
})


def estimates() -> pd.DataFrame:
    rows = []

    def add(label, design, fit, var, F=None):
        lo, hi = fit.ci(var)
        rows.append({"model": label, "design": design, "elasticity": fit.coef[var], "se": fit.se[var],
                     "ci_low": lo, "ci_high": hi, "first_stage_F": F, "n": fit.nobs})

    cs = data.cross_sections()
    c95 = cs[cs.year == 1995]
    add("OLS, 1995 cross-section", "OLS", ols(c95.ln_packs, c95[["ln_price", "ln_income"]]), "ln_price")
    f = tsls(c95.ln_packs, c95[["ln_price"]], c95[["ln_income"]], c95[["sales_tax"]])
    add("IV, 1995 cross-section", "IV: sales tax", f, "ln_price", f.first_stage_F)

    ld = data.long_differences()
    add("OLS, 10-year change", "OLS", ols(ld.d_ln_packs, ld[["d_ln_price", "d_ln_income"]]), "d_ln_price")
    for ins, name in ((["d_sales_tax"], "IV: sales tax"), (["d_cig_tax"], "IV: cigarette tax"),
                      (["d_sales_tax", "d_cig_tax"], "IV: both taxes")):
        f = tsls(ld.d_ln_packs, ld[["d_ln_price"]], ld[["d_ln_income"]], ld[ins])
        add(f"{name.split(': ')[0]}, 10-year change ({name.split(': ')[1]})", name, f, "d_ln_price", f.first_stage_F)

    p = data.panel()
    X = demean_twoway(p, ["ln_sales", "ln_price", "ln_income", "ln_neighbour"], "state", "year")
    f = ols(X.ln_sales, X[["ln_price", "ln_income", "ln_neighbour"]], const=False, groups=p.state)
    add("Two-way FE panel, 1963-92", "FE", f, "ln_price")
    return pd.DataFrame(rows)


def fig_trend(path: Path) -> None:
    p = data.panel()
    w = p.assign(packs=p.sales * p.pop16).groupby("year")
    nat = pd.DataFrame({"price": (w.apply(lambda g: (g.real_price * g.pop16).sum() / g.pop16.sum())),
                        "sales": w.packs.sum() / w.pop16.sum()})
    fig, ax = plt.subplots(figsize=(7.2, 3.8))
    ax.plot(nat.index, nat.price, color=AMBER, lw=2.4)
    ax.set_ylabel("Real price, cents per pack (1983 $)", color=AMBER)
    ax2 = ax.twinx()
    ax2.plot(nat.index, nat.sales, color=TEAL, lw=2.4)
    ax2.set_ylabel("Packs per person aged 16+", color=TEAL)
    ax2.spines["right"].set_visible(True)
    ax.axvspan(1983, 1992, color=MIST, zorder=0)
    ax.text(1983.4, nat.price.max() * 0.98, "Federal tax doubles (1983)\nand states raise taxes",
            fontsize=9, va="top", color=INK)
    ax.set_title("As real prices rose after 1980, smoking fell steeply", loc="left", fontsize=12, color=INK)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def fig_forest(tab: pd.DataFrame, path: Path) -> None:
    t = tab.iloc[::-1].reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(7.2, 3.9))
    for i, r in t.iterrows():
        col = TEAL if r.design.startswith("IV") else AMBER if r.design == "FE" else "#9CA3AF"
        ax.plot([r.ci_low, r.ci_high], [i, i], color=col, lw=2.2)
        ax.plot(r.elasticity, i, "o", color=col, ms=7)
    ax.axvline(0, color=INK, lw=0.8)
    ax.axvline(-1, color=INK, lw=0.8, ls=":")
    ax.text(-0.98, -0.75, "unit elastic", fontsize=8.5, color=INK)
    ax.set_ylim(-0.9, len(t) - 0.5)
    ax.set_yticks(range(len(t)), t.model)
    ax.set_xlabel("Price elasticity of cigarette demand (95% CI)")
    fig.suptitle("Every design: a 1% price rise cuts smoking by about 1%",
                 x=0.02, ha="left", fontsize=12, color=INK)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def main() -> None:
    FIG.mkdir(exist_ok=True)
    RES.mkdir(exist_ok=True)
    tab = estimates()
    tab.round(4).to_csv(RES / "elasticities.csv", index=False)
    pref = tab[tab.model.str.contains("both taxes")].iloc[0]
    headline = {
        "preferred_elasticity": round(pref.elasticity, 3), "preferred_se": round(pref.se, 3),
        "first_stage_F": round(pref.first_stage_F, 1),
        "packs_change_from_10pct_price_rise_pct": round(10 * pref.elasticity, 1),
        "range_across_designs": [round(tab.elasticity.min(), 2), round(tab.elasticity.max(), 2)],
    }
    (RES / "headline.json").write_text(json.dumps(headline, indent=2))
    fig_trend(FIG / "fig1_price_and_smoking.png")
    fig_forest(tab, FIG / "fig2_elasticities.png")
    print(tab.round(3).to_string(index=False))
    print(json.dumps(headline, indent=2))


if __name__ == "__main__":
    main()
