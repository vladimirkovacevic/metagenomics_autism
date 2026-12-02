"""Methanogen carriage as a primary stratifier of the gut microbiome.

Methanobrevibacter carriage is close to a binary human trait: a person either
hosts a methanogen population or essentially does not. It emerged here as the
feature defining the unsupervised SNF sample split, and M. smithii is one of the
few taxa recovered by every differential method — but it has never been tested
as a stratifier in its own right.

This script treats carriage as a first-class variable:
  1. is carriage itself associated with diagnosis, adjusting for age/sex/depth?
  2. what does carriage do to the community (diversity, ordination)?
  3. which taxa track carriage?
  4. does the ASD effect DIFFER between carriers and non-carriers
     (group x carriage interaction)?

Output -> results/metagenomics/methanogen/
"""
from __future__ import annotations

import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats
from scipy.spatial.distance import pdist, squareform
from skbio import DistanceMatrix
from skbio.stats.ordination import pcoa
from statsmodels.stats.multitest import multipletests

import mm_common as C

log = C.get_logger("methanogen")
OUT = os.path.join(C.RESULTS, "metagenomics", "methanogen")
C.set_style()
PALETTE = C.GROUP_COLORS
GENUS = "Methanobrevibacter"


def main():
    C.ensure_dirs(OUT)
    rel = pd.read_csv(os.path.join(C.PRE, "metagenomics_filt.tsv"), sep="\t", index_col=0)
    clr = pd.read_csv(os.path.join(C.PRE, "metagenomics_clr.tsv"), sep="\t", index_col=0)
    cov = pd.read_csv(os.path.join(C.PRE, "covariates.tsv"), sep="\t", index_col=0)
    cov = cov.loc[rel.index]

    mcols = [c for c in rel.columns if GENUS in c]
    carr = (rel[mcols].sum(axis=1) > 0)
    cov = cov.assign(carriage=carr.astype(int))
    log.info("%s species in the filtered table: %s", GENUS, mcols)
    log.info("carriage: %d of %d samples (%.0f%%)", carr.sum(), len(carr), 100 * carr.mean())

    # ---------- 1. carriage vs diagnosis, adjusted ---------- #
    d = pd.DataFrame({
        "carriage": cov["carriage"].astype(float),
        "autism": (cov["group"].astype(str) == "autism").astype(float),
        "age": pd.to_numeric(cov["age"], errors="coerce"),
        "sex01": cov["sex"].map({"M": 1.0, "F": 0.0}),
        "log_depth": pd.to_numeric(cov["log_depth"], errors="coerce"),
    }).dropna()
    X = sm.add_constant(d[["autism", "age", "sex01", "log_depth"]])
    fit = sm.Logit(d["carriage"], X).fit(disp=0)
    or_, p_adj = np.exp(fit.params["autism"]), fit.pvalues["autism"]
    ci = np.exp(fit.conf_int().loc["autism"])
    ct = pd.crosstab(cov["group"], cov["carriage"])
    p_raw = stats.fisher_exact(ct.values)[1]
    log.info("carriage vs diagnosis: unadjusted Fisher p=%.4g | adjusted logistic OR=%.2f "
             "(95%% CI %.2f-%.2f) p=%.4g", p_raw, or_, ci.iloc[0], ci.iloc[1], p_adj)

    prev = 100 * cov.groupby("group")["carriage"].mean()
    prev_ag = 100 * cov.groupby(["age_group", "group"], observed=True)["carriage"].mean()

    # ---------- 2. what carriage does to the community ---------- #
    sh = pd.Series({s: stats.entropy(rel.loc[s][rel.loc[s] > 0]) for s in rel.index})
    sh_p = stats.mannwhitneyu(sh[carr], sh[~carr])[1]
    dm = DistanceMatrix(squareform(pdist(clr.values, metric="euclidean")), ids=list(clr.index))
    ordi = pcoa(dm, number_of_dimensions=2)
    coords = ordi.samples.iloc[:, :2].values
    expl = ordi.proportion_explained.iloc[:2].values * 100
    pc1_p = stats.mannwhitneyu(coords[carr.values, 0], coords[~carr.values, 0])[1]
    log.info("carriage vs Shannon: p=%.3g (carrier median %.2f, non-carrier %.2f) | "
             "carriage vs Aitchison PC1: p=%.3g", sh_p, sh[carr].median(), sh[~carr].median(), pc1_p)

    # ---------- 3. taxa tracking carriage ---------- #
    base = pd.DataFrame({
        "carriage": cov["carriage"].astype(float),
        "autism": (cov["group"].astype(str) == "autism").astype(float),
        "age": pd.to_numeric(cov["age"], errors="coerce"),
        "sex01": cov["sex"].map({"M": 1.0, "F": 0.0}),
        "log_depth": pd.to_numeric(cov["log_depth"], errors="coerce"),
    }).dropna()
    Xc = sm.add_constant(base[["carriage", "autism", "age", "sex01", "log_depth"]])
    rows = {}
    for t in clr.columns:
        y = clr.loc[Xc.index, t]
        try:
            r = sm.OLS(y, Xc).fit()
        except Exception:
            continue
        rows[t] = {"coef_carriage": r.params["carriage"], "p": r.pvalues["carriage"]}
    ca = pd.DataFrame(rows).T
    ca["q"] = multipletests(ca["p"], method="fdr_bh")[1]
    ca = ca.sort_values("p")
    ca.to_csv(os.path.join(OUT, "taxa_vs_carriage.csv"))
    n_carr_taxa = int((ca["q"] < 0.05).sum())

    # ---------- 4. group x carriage interaction ---------- #
    Xi = base[["carriage", "autism", "age", "sex01", "log_depth"]].copy()
    Xi["autism_x_carriage"] = Xi["autism"] * Xi["carriage"]
    Xi = sm.add_constant(Xi)
    irows = {}
    for t in clr.columns:
        y = clr.loc[Xi.index, t]
        try:
            r = sm.OLS(y, Xi).fit()
        except Exception:
            continue
        irows[t] = {"coef_interaction": r.params["autism_x_carriage"],
                    "p": r.pvalues["autism_x_carriage"]}
    ia = pd.DataFrame(irows).T
    ia["q"] = multipletests(ia["p"], method="fdr_bh")[1]
    ia = ia.sort_values("p")
    ia.to_csv(os.path.join(OUT, "group_x_carriage_interaction.csv"))
    n_inter = int((ia["q"] < 0.05).sum())
    log.info("taxa tracking carriage: %d/%d at q<0.05 | group x carriage interaction: %d/%d",
             n_carr_taxa, len(ca), n_inter, len(ia))

    pd.DataFrame({"metric": ["n_carriers", "n_total", "pct_carriers", "pct_autism",
                             "pct_control", "fisher_p_unadj", "logistic_OR_autism",
                             "logistic_p_adj", "shannon_p", "pc1_p", "n_taxa_carriage_q05",
                             "n_taxa_interaction_q05"],
                  "value": [int(carr.sum()), len(carr), round(100 * carr.mean(), 1),
                            round(prev.get("autism", np.nan), 1),
                            round(prev.get("control", np.nan), 1), f"{p_raw:.3g}",
                            round(or_, 2), f"{p_adj:.3g}", f"{sh_p:.3g}", f"{pc1_p:.3g}",
                            n_carr_taxa, n_inter]}
                 ).to_csv(os.path.join(OUT, "methanogen_stats.csv"), index=False)

    # ================= figures ================= #
    # (a) prevalence by group, overall and by age band
    fig, ax = plt.subplots(figsize=(6, 4.8))
    order = ["0-7", "8-12", "13+"]
    seen = list(prev_ag.index.get_level_values(0).unique())
    ags = [a for a in order if a in seen] + [a for a in seen if a not in order]
    xs = np.arange(len(ags) + 1); w = 0.38
    for i, g in enumerate(["autism", "control"]):
        vals = [prev.get(g, np.nan)] + [prev_ag.get((a, g), np.nan) for a in ags]
        ax.bar(xs + (i - 0.5) * w, vals, w, color=PALETTE[g], label=g)
    ax.set_xticks(xs); ax.set_xticklabels(["all"] + [str(a) for a in ags])
    ax.set_ylabel(f"% carrying {GENUS}"); ax.set_xlabel("age group")
    ax.set_title(f"Methanogen carriage by diagnosis\nadjusted OR={or_:.2f} "
                 f"(95% CI {ci.iloc[0]:.2f}-{ci.iloc[1]:.2f}), p={p_adj:.3f}", fontsize=13.5)
    ax.legend(fontsize=12, loc="upper left", bbox_to_anchor=(1.0, 1.0))  # clear of the bars
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "carriage_prevalence.png"), dpi=300)
    plt.close(fig)

    # (b) ordination coloured by carriage
    fig, ax = plt.subplots(figsize=(6, 5))
    for lab, m, col in [("carrier", carr.values, "#d7191c"), ("non-carrier", ~carr.values, "#B0B0B0")]:
        ax.scatter(coords[m, 0], coords[m, 1], s=26, alpha=0.8, c=col, label=lab)
    ax.set_xlabel(f"PC1 ({expl[0]:.1f}%)"); ax.set_ylabel(f"PC2 ({expl[1]:.1f}%)")
    ax.set_title(f"Aitchison PCoA by carriage\ncarriage vs PC1 p={pc1_p:.2g}", fontsize=15)
    ax.legend(fontsize=12)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "carriage_ordination.png"), dpi=300)
    plt.close(fig)

    # (c) taxa tracking carriage
    top = ca.head(20).iloc[::-1]
    fig, ax = plt.subplots(figsize=(7, 5.2))
    ax.barh(range(len(top)), top["coef_carriage"],
            color=[C.SIG_UP if v > 0 else C.SIG_DOWN for v in top["coef_carriage"]])
    ax.set_yticks(range(len(top)))
    ax.set_yticklabels([t[:40] for t in top.index], fontsize=9)
    ax.axvline(0, lw=0.8, color="black")
    ax.set_xlabel("CLR coefficient (carrier - non-carrier, adj. group/age/sex/depth)")
    ax.set_title(f"Taxa tracking methanogen carriage\n{n_carr_taxa} of {len(ca)} at q<0.05",
                 fontsize=13.5)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "carriage_taxa.png"), dpi=300); plt.close(fig)

    # (d) group x carriage interaction
    topi = ia.head(15).iloc[::-1]
    fig, ax = plt.subplots(figsize=(7, 5.2))
    ax.barh(range(len(topi)), -np.log10(topi["p"]),
            color=[C.SIG_UP if q < 0.05 else C.CAT_PALETTE[0] for q in topi["q"]])
    ax.set_yticks(range(len(topi)))
    ax.set_yticklabels([t[:40] for t in topi.index], fontsize=9)
    ax.axvline(-np.log10(0.05), ls="--", lw=0.8, color="grey")
    ax.set_xlabel("$-\\log_{10}p$ (group x carriage interaction)")
    ax.set_title(f"Does the ASD effect differ by carriage?\n{n_inter} of {len(ia)} taxa at "
                 f"q<0.05 (red)", fontsize=13.5)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "carriage_interaction.png"), dpi=300)
    plt.close(fig)

    log.info("methanogen carriage analysis complete -> %s", os.path.relpath(OUT, C.ROOT))


if __name__ == "__main__":
    main()
