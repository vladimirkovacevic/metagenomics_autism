"""Alpha and beta diversity computed WITHIN each diagnostic group separately.

The cohort-level analysis asks "does autism differ from control". This asks a
different question: inside each group on its own, what structures the
microbiome? Age, sex, sequencing depth and methanogen carriage are all
candidates, and they may matter to different degrees in the two groups.

Running the groups separately also avoids the trap that made the pooled
PERMANOVA ambiguous: ASD samples are more dispersed than controls, so any
pooled model mixes a location effect with a spread effect.

Per group:
  * alpha diversity (Shannon, Simpson, observed richness) and its association
    with age, sex, depth and carriage (Spearman / Mann-Whitney);
  * within-group PCoA on Aitchison distance;
  * within-group adonis2-style PERMANOVA via permutation, for each covariate;
  * within-group beta dispersion across age bands.

Output -> results/metagenomics/diversity_within/
"""
from __future__ import annotations

import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from scipy.spatial.distance import pdist, squareform
from skbio import DistanceMatrix
from skbio.stats.distance import permanova
from skbio.stats.ordination import pcoa
from statsmodels.stats.multitest import multipletests

import mm_common as C

log = C.get_logger("diversity_within")
OUT = os.path.join(C.RESULTS, "metagenomics", "diversity_within")
C.set_style()
GROUPS = ["autism", "control"]
AGES = ["0-7", "8-12", "13+"]


def alpha_metrics(rel):
    out = {}
    for s in rel.index:
        v = rel.loc[s]
        v = v[v > 0]
        p = v / v.sum()
        out[s] = {"Shannon": float(-(p * np.log(p)).sum()),
                  "Simpson": float(1 - (p ** 2).sum()),
                  "Richness": int(len(v))}
    return pd.DataFrame(out).T


def main():
    C.ensure_dirs(OUT)
    rel = pd.read_csv(os.path.join(C.PRE, "metagenomics_filt.tsv"), sep="\t", index_col=0)
    clr = pd.read_csv(os.path.join(C.PRE, "metagenomics_clr.tsv"), sep="\t", index_col=0)
    cov = pd.read_csv(os.path.join(C.PRE, "covariates.tsv"), sep="\t", index_col=0).loc[rel.index]
    mcols = [c for c in rel.columns if "Methanobrevibacter" in c]
    carr = (rel[mcols].sum(axis=1) > 0).astype(int)

    alpha = alpha_metrics(rel)
    alpha.to_csv(os.path.join(OUT, "alpha_within.csv"))

    arows, brows, drows = [], [], []
    coords = {}
    for g in GROUPS:
        idx = cov.index[cov["group"] == g]
        a = alpha.loc[idx]
        age = pd.to_numeric(cov.loc[idx, "age"], errors="coerce")
        dep = pd.to_numeric(cov.loc[idx, "log_depth"], errors="coerce")
        sexM = cov.loc[idx, "sex"].eq("M")
        cr = carr.loc[idx].astype(bool)

        # ---- alpha associations inside the group ---- #
        for met in a.columns:
            y = pd.to_numeric(a[met], errors="coerce")
            for name, x in [("age", age), ("log_depth", dep)]:
                ok = y.notna() & x.notna()
                r, p = stats.spearmanr(y[ok], x[ok])
                arows.append({"group": g, "metric": met, "variable": name,
                              "stat": round(r, 3), "test": "Spearman rho", "p": p})
            for name, mask in [("sex_M_vs_F", sexM), ("carriage", cr)]:
                ok = y.notna()
                x1, x0 = y[ok & mask], y[ok & ~mask]
                if len(x1) >= 5 and len(x0) >= 5:
                    p = stats.mannwhitneyu(x1, x0)[1]
                    arows.append({"group": g, "metric": met, "variable": name,
                                  "stat": round(x1.median() - x0.median(), 3),
                                  "test": "Mann-Whitney (median diff)", "p": p})

        # ---- within-group ordination + PERMANOVA per covariate ---- #
        sub = clr.loc[idx]
        dm = DistanceMatrix(squareform(pdist(sub.values, metric="euclidean")), ids=list(idx))
        ordi = pcoa(dm, number_of_dimensions=2)
        coords[g] = (ordi.samples.iloc[:, :2].values,
                     ordi.proportion_explained.iloc[:2].values * 100, idx)
        groupings = {
            "age_group": cov.loc[idx, "age_group"].astype(str),
            "sex": cov.loc[idx, "sex"].astype(str),
            "carriage": cr.map({True: "carrier", False: "non-carrier"}),
            "depth_tertile": pd.qcut(dep, 3, labels=["low", "mid", "high"]).astype(str),
        }
        for name, gr in groupings.items():
            ok = gr.notna() & (gr != "nan")
            if gr[ok].nunique() < 2:
                continue
            sub_dm = dm.filter(list(gr.index[ok]))
            pe = permanova(sub_dm, grouping=list(gr[ok]), permutations=999)
            brows.append({"group": g, "term": name, "n": int(ok.sum()),
                          "pseudo_F": round(pe["test statistic"], 3), "p": pe["p-value"]})

        # ---- within-group dispersion across age bands ---- #
        cen = {}
        for ab in AGES:
            m = cov.loc[idx, "age_group"].astype(str) == ab
            if m.sum() >= 5:
                X = sub[m.values]
                cen[ab] = np.linalg.norm(X.values - X.values.mean(axis=0), axis=1)
        if len(cen) >= 2:
            p = stats.kruskal(*cen.values())[1]
            drows.append({"group": g, "test": "dispersion across age bands",
                          "p": p, **{f"mean_{k}": round(float(v.mean()), 2) for k, v in cen.items()}})
        log.info("[%s] n=%d | Shannon median %.2f | carriers %d",
                 g, len(idx), a["Shannon"].median(), int(cr.sum()))

    adf = pd.DataFrame(arows)
    adf["q"] = multipletests(adf["p"], method="fdr_bh")[1]
    adf = adf.sort_values("p").reset_index(drop=True)
    adf.to_csv(os.path.join(OUT, "alpha_associations.csv"), index=False)
    bdf = pd.DataFrame(brows); bdf.to_csv(os.path.join(OUT, "beta_permanova.csv"), index=False)
    ddf = pd.DataFrame(drows); ddf.to_csv(os.path.join(OUT, "dispersion_age.csv"), index=False)
    log.info("alpha associations q<0.05: %d of %d | within-group PERMANOVA p<0.05: %d of %d",
             int((adf["q"] < 0.05).sum()), len(adf), int((bdf["p"] < 0.05).sum()), len(bdf))
    for _, r in adf[adf["q"] < 0.05].iterrows():
        log.info("  alpha: %s %s vs %s -> %s=%s q=%.3g", r["group"], r["metric"],
                 r["variable"], r["test"], r["stat"], r["q"])
    for _, r in bdf[bdf["p"] < 0.05].iterrows():
        log.info("  beta: %s ~ %s F=%.2f p=%.3f", r["group"], r["term"], r["pseudo_F"], r["p"])

    # ================= figures ================= #
    # (a) alpha diversity by age band, within each group
    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    for ax, met in zip(axes, ["Shannon", "Simpson", "Richness"]):
        data, labels, colors = [], [], []
        for g in GROUPS:
            idx = cov.index[cov["group"] == g]
            for ab in AGES:
                m = cov.loc[idx, "age_group"].astype(str) == ab
                if m.sum() >= 3:
                    data.append(pd.to_numeric(alpha.loc[idx[m.values], met]).dropna())
                    labels.append(f"{g[:4]}\n{ab}")
                    colors.append(C.GROUP_COLORS[g])
        bp = ax.boxplot(data, patch_artist=True, widths=0.6)
        for patch, col in zip(bp["boxes"], colors):
            patch.set_facecolor(col); patch.set_alpha(0.75)
        ax.set_xticklabels(labels, fontsize=9)
        ax.set_ylabel(met); ax.set_title(f"{met} within group, by age band", fontsize=13.5)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "alpha_by_group_age.png"), dpi=300)
    plt.close(fig)

    # (b,c) within-group ordination, coloured by carriage
    for g in GROUPS:
        emb, vr, idx = coords[g]
        cr = carr.loc[idx].astype(bool).values
        fig, ax = plt.subplots(figsize=(5.6, 5))
        for lab, m, col in [("carrier", cr, "#d7191c"), ("non-carrier", ~cr, "#B0B0B0")]:
            ax.scatter(emb[m, 0], emb[m, 1], s=26, alpha=0.85, c=col, label=lab)
        row = bdf[(bdf["group"] == g) & (bdf["term"] == "carriage")]
        ptxt = f"carriage PERMANOVA p={row['p'].iloc[0]:.3f}" if len(row) else ""
        ax.set_xlabel(f"PC1 ({vr[0]:.1f}%)"); ax.set_ylabel(f"PC2 ({vr[1]:.1f}%)")
        ax.set_title(f"Within-{g} Aitchison PCoA (n={len(idx)})\n{ptxt}", fontsize=13.5)
        ax.legend(fontsize=10.5)
        fig.tight_layout(); fig.savefig(os.path.join(OUT, f"pcoa_within_{g}.png"), dpi=300)
        plt.close(fig)

    # (d) within-group PERMANOVA pseudo-F per covariate
    fig, ax = plt.subplots(figsize=(6.4, 4.6))
    terms = list(dict.fromkeys(bdf["term"]))
    y = np.arange(len(terms)); h = 0.38
    for i, g in enumerate(GROUPS):
        vals = [bdf[(bdf["group"] == g) & (bdf["term"] == t)]["pseudo_F"].squeeze()
                if len(bdf[(bdf["group"] == g) & (bdf["term"] == t)]) else 0 for t in terms]
        ps = [bdf[(bdf["group"] == g) & (bdf["term"] == t)]["p"].squeeze()
              if len(bdf[(bdf["group"] == g) & (bdf["term"] == t)]) else 1 for t in terms]
        bars = ax.barh(y + (i - 0.5) * h, vals, h, color=C.GROUP_COLORS[g], label=g)
        for b, p in zip(bars, ps):
            ax.text(b.get_width(), b.get_y() + b.get_height() / 2, f" p={float(p):.3f}",
                    va="center", fontsize=9)
    ax.set_yticks(y); ax.set_yticklabels(terms, fontsize=12)
    ax.set_xlabel("PERMANOVA pseudo-F (within group)")
    ax.set_title("What structures the microbiome inside each group?", fontsize=13.5)
    ax.legend(fontsize=10.5)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "permanova_within.png"), dpi=300)
    plt.close(fig)

    log.info("within-group diversity complete -> %s", os.path.relpath(OUT, C.ROOT))


if __name__ == "__main__":
    main()
