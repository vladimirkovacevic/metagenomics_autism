"""Spectral clustering of ASD samples in WGCNA module-eigentaxa space.

The ASD-only WGCNA run reduces ~250 taxa to a handful of co-abundance modules.
Each sample's module eigentaxa are its coordinates in that reduced space, so
clustering there groups samples by WHICH co-abundance programmes they run,
rather than by raw taxon abundance.

MEgrey is excluded: it is the bin of taxa that joined no module, not a module.

The cluster count is not fixed. The symmetric normalised Laplacian of the
sample affinity graph is decomposed and the TOP TWO k values by eigengap are
both taken forward, so the result is reported at two defensible resolutions
instead of one chosen by hand.

For every clustering, differentiators are tested across clusters:
module eigentaxa, individual taxa (CLR), and sample traits (age, sex,
methanogen carriage, SSDS/SDQ/GIRBI symptom scores), each BH-FDR corrected.

Output -> results/metagenomics/wgcna_clusters/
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
from sklearn.cluster import SpectralClustering
from sklearn.decomposition import PCA
from statsmodels.stats.multitest import multipletests

import mm_common as C

log = C.get_logger("wgcna_clusters")
OUT = os.path.join(C.RESULTS, "metagenomics", "wgcna_clusters")
C.set_style()
KMAX = 10
KNN = 10


def affinity(X, K=KNN, mu=0.5):
    """Scaled-exponential local affinity (Wang et al.), symmetrised."""
    D = squareform(pdist(X, metric="euclidean"))
    knn_mean = np.sort(D, axis=1)[:, 1:K + 1].mean(axis=1)
    eps = (knn_mean[:, None] + knn_mean[None, :]) / 2 + 1e-10
    W = np.exp(-(D ** 2) / (mu * eps ** 2))
    W = (W + W.T) / 2
    np.fill_diagonal(W, 0)
    return W


def eigengap(W, kmax=KMAX):
    """Eigenvalues of L_sym and the gap for each k; gaps[k-1] = lam_(k+1)-lam_k."""
    d = W.sum(axis=1); d[d == 0] = 1
    Dm = np.diag(1.0 / np.sqrt(d))
    L = np.eye(len(W)) - Dm @ W @ Dm
    ev = np.sort(np.linalg.eigvalsh((L + L.T) / 2))[:kmax + 1]
    return ev, np.diff(ev)


def kruskal_table(df, labels, kinds=None):
    """Kruskal-Wallis (numeric) / chi-square (categorical) across clusters."""
    rows = []
    for c in df.columns:
        v = df[c]; ok = v.notna()
        lab = labels[ok]
        if ok.sum() < 20 or lab.nunique() < 2:
            continue
        kind = (kinds or {}).get(c, "numeric")
        try:
            if kind == "numeric":
                groups = [pd.to_numeric(v[ok][lab == g], errors="coerce").dropna()
                          for g in sorted(lab.unique())]
                groups = [g for g in groups if len(g) >= 4]
                if len(groups) < 2 or pd.to_numeric(v[ok], errors="coerce").nunique() < 3:
                    continue
                p = stats.kruskal(*groups)[1]
            else:
                ct = pd.crosstab(v[ok], lab)
                if min(ct.shape) < 2:
                    continue
                p = stats.chi2_contingency(ct.values)[1]
            rows.append({"variable": c, "n": int(ok.sum()), "p": p})
        except Exception:
            continue
    out = pd.DataFrame(rows)
    if len(out):
        out["q"] = multipletests(out["p"], method="fdr_bh")[1]
        out = out.sort_values("p").reset_index(drop=True)
    return out


def main():
    C.ensure_dirs(OUT)
    me = pd.read_csv(os.path.join(C.RESULTS, "metagenomics", "wgcna",
                                  "asd_eigentaxa.csv"), index_col=0)
    me = me.drop(columns=[c for c in me.columns if c.lower() == "megrey"])
    clr = pd.read_csv(os.path.join(C.PRE, "metagenomics_clr.tsv"), sep="\t", index_col=0)
    rel = pd.read_csv(os.path.join(C.PRE, "metagenomics_filt.tsv"), sep="\t", index_col=0)
    cov = pd.read_csv(os.path.join(C.PRE, "covariates.tsv"), sep="\t", index_col=0)
    scores = pd.read_csv(os.path.join(C.PRE, "clinical_scores.tsv"), sep="\t", index_col=0)
    idx = me.index
    log.info("WGCNA factor space: %d ASD samples x %d modules (%s); MEgrey excluded",
             len(idx), me.shape[1], ", ".join(me.columns))

    # standardise so no single module dominates the distance
    Z = (me - me.mean()) / me.std().replace(0, 1)
    W = affinity(Z.values)
    ev, gaps = eigengap(W)

    # ---- top TWO k by eigengap ---- #
    cand = sorted(((gaps[k - 1], k) for k in range(2, KMAX + 1)), reverse=True)
    (g1, k1), (g2, k2) = cand[0], cand[1]
    pd.DataFrame({"k": np.arange(1, KMAX + 1), "eigenvalue": ev[:KMAX],
                  "eigengap": gaps[:KMAX]}).to_csv(
        os.path.join(OUT, "eigenspectrum.csv"), index=False)
    log.info("top-2 k by eigengap: k=%d (gap=%.4f) and k=%d (gap=%.4f); ratio %.2fx",
             k1, g1, k2, g2, g1 / g2 if g2 else np.inf)

    labs = {}
    for k in (k1, k2):
        labs[k] = pd.Series(
            SpectralClustering(n_clusters=k, affinity="precomputed",
                               random_state=1).fit_predict(W),
            index=idx, name=f"k{k}")
    pd.concat(labs.values(), axis=1).to_csv(os.path.join(OUT, "clusters.csv"))

    # ---- traits available for every sample ---- #
    mcols = [c for c in rel.columns if "Methanobrevibacter" in c]
    carr = (rel.loc[idx, mcols].sum(axis=1) > 0).astype(int)
    score_cols = [c for c in C.CLINICAL_SCORE_BLOCK if c in scores.columns]
    traits = pd.DataFrame({
        "age": pd.to_numeric(cov.loc[idx, "age"], errors="coerce"),
        "sex_M": cov.loc[idx, "sex"].map({"M": 1.0, "F": 0.0}),
        "methanogen_carriage": carr,
        "log_depth": pd.to_numeric(cov.loc[idx, "log_depth"], errors="coerce"),
    }).join(scores.loc[idx, score_cols].apply(pd.to_numeric, errors="coerce"))
    tkinds = {"sex_M": "cat", "methanogen_carriage": "cat"}

    summary = []
    results = {}
    for k in (k1, k2):
        lab = labs[k]
        mod_t = kruskal_table(me, lab)
        tax_t = kruskal_table(clr.loc[idx], lab)
        tra_t = kruskal_table(traits, lab, tkinds)
        for nm, tb in [("modules", mod_t), ("taxa", tax_t), ("traits", tra_t)]:
            tb.to_csv(os.path.join(OUT, f"k{k}_{nm}.csv"), index=False)
        results[k] = (mod_t, tax_t, tra_t)
        sizes = lab.value_counts().sort_index().tolist()
        summary.append({
            "k": k, "eigengap": round(gaps[k - 1], 4), "sizes": str(sizes),
            "modules_q05": int((mod_t["q"] < 0.05).sum()) if len(mod_t) else 0,
            "taxa_q05": int((tax_t["q"] < 0.05).sum()) if len(tax_t) else 0,
            "traits_tested": len(tra_t),
            "traits_q05": int((tra_t["q"] < 0.05).sum()) if len(tra_t) else 0,
            "top_trait": tra_t["variable"].iloc[0] if len(tra_t) else "",
            "top_trait_p": f"{tra_t['p'].iloc[0]:.3g}" if len(tra_t) else "",
            "top_trait_q": f"{tra_t['q'].iloc[0]:.3g}" if len(tra_t) else "",
        })
        log.info("k=%d sizes=%s | modules %d/%d q<0.05 | taxa %d/%d q<0.05 | "
                 "traits %d/%d q<0.05 (top %s p=%s)", k, sizes,
                 summary[-1]["modules_q05"], len(mod_t),
                 summary[-1]["taxa_q05"], len(tax_t),
                 summary[-1]["traits_q05"], len(tra_t),
                 summary[-1]["top_trait"], summary[-1]["top_trait_p"])
    pd.DataFrame(summary).to_csv(os.path.join(OUT, "summary.csv"), index=False)

    # =================== figures =================== #
    pcs = PCA(n_components=2).fit(Z.values)
    emb = pcs.transform(Z.values)
    vr = 100 * pcs.explained_variance_ratio_[:2]
    cmap = plt.get_cmap("tab10")

    # (a) eigen spectrum with the two chosen k
    fig, ax = plt.subplots(figsize=(6, 4.6))
    ks = np.arange(1, KMAX + 1)
    ax.plot(ks, ev[:KMAX], "o-", ms=4, lw=1.2, color=C.CAT_PALETTE[0],
            label="eigenvalue $\\lambda_k$")
    ax.bar(ks, gaps[:KMAX], width=0.45, alpha=0.65, color=C.CAT_PALETTE[3],
           label="eigengap $\\lambda_{k+1}-\\lambda_k$")
    for kk, col, lw in [(k1, C.SIG_UP, 1.4), (k2, "#7a7a7a", 1.0)]:
        ax.axvline(kk, ls="--", lw=lw, color=col)
    ax.annotate(f"best k={k1}", xy=(k1, max(gaps[:KMAX]) * 0.92), xytext=(4, 0),
                textcoords="offset points", fontsize=12, color=C.SIG_UP, fontweight="bold")
    ax.annotate(f"2nd k={k2}", xy=(k2, max(gaps[:KMAX]) * 0.72), xytext=(4, 0),
                textcoords="offset points", fontsize=12, color="#555555")
    ax.set_xlabel("k"); ax.set_ylabel("value"); ax.set_xticks(ks)
    ax.set_title("Laplacian spectrum of the WGCNA factor graph\n"
                 f"(ASD, n={len(idx)}, {me.shape[1]} modules)", fontsize=13.5)
    ax.legend(fontsize=10.5)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "eigenspectrum.png"), dpi=300)
    plt.close(fig)

    # (b,c) embedding coloured by each clustering
    for tag, k in [("k1", k1), ("k2", k2)]:
        lab = labs[k]
        fig, ax = plt.subplots(figsize=(6, 5))
        for c in range(k):
            m = (lab == c).values
            ax.scatter(emb[m, 0], emb[m, 1], s=30, alpha=0.85, color=cmap(c),
                       label=f"c{c} (n={int(m.sum())})")
        ax.set_xlabel(f"PC1 of module space ({vr[0]:.0f}%)")
        ax.set_ylabel(f"PC2 ({vr[1]:.0f}%)")
        ax.set_title(f"Spectral clusters at k={k}", fontsize=15)
        ax.legend(fontsize=10.5)
        fig.tight_layout(); fig.savefig(os.path.join(OUT, f"embedding_{tag}.png"), dpi=300)
        plt.close(fig)

    # (d) module eigentaxa profile per cluster (best k)
    lab1 = labs[k1]
    prof = pd.DataFrame({c: me[lab1 == c].mean() for c in range(k1)})
    mod_t = results[k1][0]
    star = {r["variable"]: ("*" if r["q"] < 0.05 else "") for _, r in mod_t.iterrows()}
    fig, ax = plt.subplots(figsize=(6, 4.8))
    im = ax.imshow(prof.values, cmap=C.DIVERGING, aspect="auto",
                   vmin=-np.abs(prof.values).max(), vmax=np.abs(prof.values).max())
    ax.set_xticks(range(k1))
    ax.set_xticklabels([f"c{c}\n(n={int((lab1 == c).sum())})" for c in range(k1)], fontsize=12)
    ax.set_yticks(range(len(prof.index)))
    ax.set_yticklabels([f"{m}{star.get(m, '')}" for m in prof.index], fontsize=12)
    for i in range(prof.shape[0]):
        for j in range(prof.shape[1]):
            ax.text(j, i, f"{prof.values[i, j]:+.02f}", ha="center", va="center", fontsize=9)
    ax.set_title(f"Mean module eigentaxon per cluster (k={k1})\n"
                 f"* = differs across clusters at q<0.05", fontsize=13.5)
    fig.colorbar(im, ax=ax, shrink=0.7, label="mean eigentaxon")
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "module_profile.png"), dpi=300)
    plt.close(fig)

    # (e) top differentiating taxa (best k)
    tax_t = results[k1][1]
    top = tax_t.head(18)["variable"].tolist()
    M = pd.DataFrame({c: clr.loc[idx][lab1 == c][top].mean() for c in range(k1)})
    Mz = M.sub(M.mean(axis=1), axis=0).div(M.std(axis=1).replace(0, 1), axis=0)
    fig, ax = plt.subplots(figsize=(6, 5.4))
    im = ax.imshow(Mz.values, cmap=C.DIVERGING, vmin=-2, vmax=2, aspect="auto")
    ax.set_xticks(range(k1))
    ax.set_xticklabels([f"c{c}" for c in range(k1)], fontsize=12)
    ax.set_yticks(range(len(top)))
    ax.set_yticklabels([t[:38] for t in top], fontsize=9)
    ax.set_title(f"Top taxa differentiating the k={k1} clusters\n"
                 f"(Kruskal-Wallis; per-cluster mean CLR, z-scored by row)", fontsize=13.5)
    fig.colorbar(im, ax=ax, shrink=0.6, label="z")
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "top_taxa.png"), dpi=300)
    plt.close(fig)

    # (f) trait differentiators for both k
    fig, ax = plt.subplots(figsize=(6.5, 5.0))
    tra1, tra2 = results[k1][2], results[k2][2]
    order = tra1.sort_values("p")["variable"].tolist()[:14][::-1]
    y = np.arange(len(order)); h = 0.38
    for i, (tb, k, col) in enumerate([(tra1, k1, C.CAT_PALETTE[0]),
                                      (tra2, k2, C.CAT_PALETTE[3])]):
        vals = [-np.log10(tb.set_index("variable")["p"].get(v, 1.0)) for v in order]
        ax.barh(y + (i - 0.5) * h, vals, h, color=col, label=f"k={k}")
    ax.set_yticks(y); ax.set_yticklabels([v[:30] for v in order], fontsize=9)
    ax.axvline(-np.log10(0.05), ls="--", lw=0.9, color="grey", label="nominal p=0.05")
    ax.set_xlabel("$-\\log_{10}p$ (across clusters)")
    ax.set_title("Trait differentiators at both resolutions", fontsize=13.5)
    ax.legend(fontsize=10.5)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "trait_differentiators.png"), dpi=300)
    plt.close(fig)

    log.info("WGCNA factor clustering complete -> %s", os.path.relpath(OUT, C.ROOT))


if __name__ == "__main__":
    main()
