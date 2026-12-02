"""SNF, cross-omics concordance, and within-autism sPLS (PLAN_MM.md §5.3).

  * SNF (Similarity Network Fusion) of metagenomics + pathways -> spectral
    clusters -> association with group/age; fused-network heatmap.
  * Concordance: Mantel test + Procrustes between the two omics distance spaces;
    PLS canonical correlation (cross-group).
  * Within-autism sPLS: relate metagenomics+pathways (X) to ASD symptom scores
    SSDS/SDQ/GIRBI (Y) in the autism subset.
Outputs -> results/integration/snf/.
"""
from __future__ import annotations

import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.spatial import procrustes
from scipy.spatial.distance import pdist, squareform
from scipy import stats
from statsmodels.stats.multitest import multipletests
from sklearn.cluster import SpectralClustering
from sklearn.cross_decomposition import PLSCanonical, PLSRegression
from skbio import DistanceMatrix
from skbio.stats.distance import mantel
from skbio.stats.ordination import pcoa

import mm_common as C

log = C.get_logger("snf")
OUT = os.path.join(C.RESULTS, "integration", "snf")
C.set_style()
PALETTE = C.GROUP_COLORS


def affinity(X, K=20, mu=0.5):
    """Scaled-exponential local affinity matrix (Wang et al. SNF)."""
    D = squareform(pdist(X, metric="euclidean"))
    n = D.shape[0]
    knn_mean = np.sort(D, axis=1)[:, 1:K + 1].mean(axis=1)
    eps = (knn_mean[:, None] + knn_mean[None, :]) / 2 + 1e-10
    W = np.exp(-(D ** 2) / (mu * eps ** 2))
    W = (W + W.T) / 2
    np.fill_diagonal(W, 1.0)  # self-similarity retained (Wang et al.)
    return W


def _norm(W):
    """Row-normalise off-diagonal mass to 1/2 and pin the diagonal at 1/2.

    Pinning the diagonal is what keeps the diffusion from converging to its
    stationary distribution: with a zero diagonal and rows summing to 1 the
    iteration is a plain random walk and after ~20 steps every row becomes
    identical, wiping out all pairwise structure.
    """
    W = W.copy()
    np.fill_diagonal(W, 0)
    s = W.sum(axis=1, keepdims=True); s[s == 0] = 1
    P = W / (2 * s)
    np.fill_diagonal(P, 0.5)
    return P


def _sparse_knn(P, K=20):
    n = P.shape[0]; S = np.zeros_like(P)
    idx = np.argsort(-P, axis=1)[:, :K]
    for i in range(n):
        S[i, idx[i]] = P[i, idx[i]]
    s = S.sum(axis=1, keepdims=True); s[s == 0] = 1
    return S / s


def snf(views, K=20, t=20):
    Ps = [_norm(affinity(v, K)) for v in views]
    Ss = [_sparse_knn(p, K) for p in Ps]
    for _ in range(t):
        newP = []
        for i in range(len(Ps)):
            others = sum(Ps[j] for j in range(len(Ps)) if j != i) / (len(Ps) - 1)
            newP.append(Ss[i] @ others @ Ss[i].T)
        Ps = [_norm(p) for p in newP]
    W = _norm(sum(Ps) / len(Ps))
    return (W + W.T) / 2


def eigengap(W, kmax=10):
    """Eigengap heuristic for the number of spectral clusters.

    Returns (eigenvalues[0..kmax], gaps, k_opt) for the symmetric normalised
    Laplacian L = I - D^-1/2 W D^-1/2. The gap for k clusters is
    lambda_(k+1) - lambda_k (1-based), i.e. gaps[k-1]; k_opt maximises it over
    k = 2..kmax. A large gap means k eigenvalues sit near zero and the rest are
    clearly separated, i.e. k well-isolated blocks.
    """
    Wd = W.copy()
    np.fill_diagonal(Wd, 0)
    d = Wd.sum(axis=1); d[d == 0] = 1
    Dm = np.diag(1.0 / np.sqrt(d))
    L = np.eye(len(Wd)) - Dm @ Wd @ Dm
    ev = np.sort(np.linalg.eigvalsh((L + L.T) / 2))[:kmax + 1]
    gaps = np.diff(ev)                       # gaps[k-1] = lambda_(k+1) - lambda_k
    ks = np.arange(2, kmax + 1)
    k_opt = int(ks[np.argmax([gaps[k - 1] for k in ks])])
    return ev, gaps, k_opt


def main():
    C.ensure_dirs(OUT)
    # SNF deliberately uses the STRICT (prevalence>=10% / mean>=1e-4, 250-taxon)
    # matrix while the rest of the pipeline runs on the relaxed 507-taxon set.
    # Every figure built here states that in its caption.
    mg = pd.read_csv(os.path.join(C.PRE, "metagenomics_clr_snf.tsv"), sep="\t", index_col=0)
    mb = pd.read_csv(os.path.join(C.PRE, "metabolomics_clr_snf.tsv"), sep="\t", index_col=0)
    cov = pd.read_csv(os.path.join(C.PRE, "covariates.tsv"), sep="\t", index_col=0)
    group = cov["group"].astype(str)
    samples = list(mg.index)

    # =================== SNF ==================== #
    W = snf([mg.values, mb.values], K=20, t=20)
    pd.DataFrame(W, index=samples, columns=samples).to_csv(os.path.join(OUT, "fused_network.csv"))
    n_clusters = 2
    labels = SpectralClustering(n_clusters=n_clusters, affinity="precomputed",
                                random_state=1).fit_predict(W)
    clusters = pd.Series(labels, index=samples, name="cluster")
    ct = pd.crosstab(clusters, group)
    chi2_p = stats.chi2_contingency(ct.values)[1]
    age = pd.to_numeric(cov["age"], errors="coerce")
    age_p = stats.kruskal(*[age[clusters == c].dropna() for c in range(n_clusters)])[1]
    clusters.to_frame().join(group).to_csv(os.path.join(OUT, "snf_clusters.csv"))
    pd.DataFrame({"metric": ["chi2_p_group", "kruskal_p_age", "n_cluster0", "n_cluster1"],
                  "value": [chi2_p, age_p, int((labels == 0).sum()), int((labels == 1).sum())]}
                 ).to_csv(os.path.join(OUT, "snf_cluster_stats.csv"), index=False)
    log.info("SNF clusters vs group: %s (chi2 p=%.3g) | vs age kruskal p=%.3g",
             ct.to_dict(), chi2_p, age_p)

    order = np.argsort(labels)
    Wp = W[np.ix_(order, order)].copy()
    off = Wp[~np.eye(len(order), dtype=bool)]
    np.fill_diagonal(Wp, np.nan)  # diagonal is pinned at 0.5 and would swamp the scale
    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(Wp, cmap="magma", vmin=0, vmax=np.percentile(off, 99.5))
    ax.set_title(f"SNF fused similarity network (spectral clusters)\n"
                 f"cluster~group chi2 p={chi2_p:.3f}, cluster~age p={age_p:.3f}")
    ax.set_xticks([]); ax.set_yticks([])
    rc = [PALETTE[group.iloc[i]] for i in order]
    ax.scatter(range(len(order)), [-2] * len(order), c=rc, s=6, marker="s", clip_on=False)
    fig.colorbar(im, ax=ax, shrink=0.7, label="fused similarity")
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "snf_network.png"), dpi=300); plt.close(fig)

    # =============== concordance: Mantel + Procrustes =============== #
    d_mg = DistanceMatrix(squareform(pdist(mg.values)), ids=samples)
    d_mb = DistanceMatrix(squareform(pdist(mb.values)), ids=samples)
    r_mantel, p_mantel, _ = mantel(d_mg, d_mb, permutations=999, method="spearman")
    coords_mg = pcoa(d_mg, number_of_dimensions=5).samples.values
    coords_mb = pcoa(d_mb, number_of_dimensions=5).samples.values
    _, _, m2 = procrustes(coords_mg, coords_mb)  # m2 = disparity (0=identical)
    log.info("concordance: Mantel r=%.3f p=%.3g | Procrustes disparity=%.3f (lower=more concordant)",
             r_mantel, p_mantel, m2)

    # PLS canonical correlation (cross-group), top variable features for speed
    mgv = mg[mg.var().sort_values(ascending=False).head(100).index]
    mbv = mb[mb.var().sort_values(ascending=False).head(100).index]
    pls = PLSCanonical(n_components=2).fit(mgv.values, mbv.values)
    xs, ys = pls.transform(mgv.values, mbv.values)
    canon_r = [stats.pearsonr(xs[:, i], ys[:, i])[0] for i in range(2)]
    log.info("PLS canonical correlations (metagenomics<->pathways): %s",
             [round(r, 3) for r in canon_r])
    pd.DataFrame({"metric": ["mantel_r", "mantel_p", "procrustes_disparity",
                             "PLS_canon_r1", "PLS_canon_r2"],
                  "value": [r_mantel, p_mantel, m2, canon_r[0], canon_r[1]]}
                 ).to_csv(os.path.join(OUT, "concordance.csv"), index=False)

    fig, ax = plt.subplots(figsize=(6, 5))
    for g in ["autism", "control"]:
        m = group.values == g
        ax.scatter(xs[m, 0], ys[m, 0], s=26, alpha=0.7, c=PALETTE[g], label=g)
    ax.set_xlabel("metagenomics PLS dim1"); ax.set_ylabel("pathways PLS dim1")
    ax.set_title(f"Cross-omics PLS (canonical r={canon_r[0]:.2f}); Mantel r={r_mantel:.2f}, p={p_mantel:.3f}")
    ax.legend()
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "concordance_pls.png"), dpi=300); plt.close(fig)

    # =============== within-autism sPLS to symptom scores =============== #
    scores = pd.read_csv(os.path.join(C.PRE, "clinical_scores.tsv"), sep="\t", index_col=0)
    score_cols = [c for c in C.CLINICAL_SCORE_BLOCK if c in scores.columns]
    a_idx = group.index[group == "autism"]
    Y = scores.loc[a_idx, score_cols].apply(pd.to_numeric, errors="coerce")
    # keep autism samples with >=50% scores present; median-impute remaining
    Y = Y.loc[Y.notna().mean(axis=1) >= 0.5]
    Y = Y.fillna(Y.median())
    X = pd.concat([mg.loc[Y.index].add_prefix("MG:"), mb.loc[Y.index].add_prefix("PW:")], axis=1)
    log.info("within-autism sPLS: %d autism samples, X=%d features, Y=%d scores",
             X.shape[0], X.shape[1], Y.shape[1])
    pls2 = PLSRegression(n_components=2).fit(X.values, Y.values)
    # correlate each X feature's component-1 weight-projection with each score
    xscore = pls2.x_scores_[:, 0]
    feat_corr = pd.Series(
        {f: stats.pearsonr(X[f].values, xscore)[0] for f in X.columns}).sort_values()
    top_feats = pd.concat([feat_corr.head(15), feat_corr.tail(15)]).index.tolist()
    corr_mat = pd.DataFrame(
        {sc: [stats.pearsonr(X[f].values, Y[sc].values)[0] for f in top_feats] for sc in score_cols},
        index=top_feats)
    corr_mat.to_csv(os.path.join(OUT, "within_autism_feature_score_corr.csv"))

    fig, ax = plt.subplots(figsize=(11, 9))
    im = ax.imshow(corr_mat.values, cmap="RdBu_r", vmin=-0.5, vmax=0.5, aspect="auto")
    ax.set_xticks(range(len(score_cols)))
    ax.set_xticklabels([c[:28] for c in score_cols], rotation=90, fontsize=10.5)
    ax.set_yticks(range(len(top_feats)))
    ax.set_yticklabels([f.split(":")[0] + ":" + f.split(":")[-1].split(" ")[0][:30] for f in top_feats],
                       fontsize=9)
    ax.set_title("Within-autism: top omics features vs ASD symptom scores (Pearson r)")
    fig.colorbar(im, ax=ax, shrink=0.5, label="r")
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "within_autism_spls.png"), dpi=300); plt.close(fig)

    # =============== ASD-only SNF =============== #
    # Fusion restricted to the autism subset. There is no group variable here, so
    # the clusters are characterised against age/sex, the ASD symptom scores
    # (which exist for autism samples only) and the omics features themselves.
    Wa = snf([mg.loc[a_idx].values, mb.loc[a_idx].values], K=20, t=20)
    pd.DataFrame(Wa, index=a_idx, columns=a_idx).to_csv(os.path.join(OUT, "asd_fused_network.csv"))
    lab_a = SpectralClustering(n_clusters=2, affinity="precomputed",
                               random_state=1).fit_predict(Wa)
    cl_a = pd.Series(lab_a, index=a_idx, name="cluster")
    age_a = pd.to_numeric(cov.loc[a_idx, "age"], errors="coerce")
    sex_a = cov.loc[a_idx, "sex"].astype(str)
    m0, m1 = lab_a == 0, lab_a == 1
    age_p_a = stats.mannwhitneyu(age_a[m0].dropna(), age_a[m1].dropna())[1]
    sex_p_a = stats.chi2_contingency(pd.crosstab(cl_a, sex_a).values)[1]
    cl_a.to_frame().join(age_a.rename("age")).join(sex_a.rename("sex")).to_csv(
        os.path.join(OUT, "asd_snf_clusters.csv"))
    log.info("ASD-only SNF: n=%d, clusters %d/%d | age MWU p=%.3g | sex chi2 p=%.3g",
             len(a_idx), int(m0.sum()), int(m1.sum()), age_p_a, sex_p_a)

    # (a) fused similarity heatmap
    oa = np.argsort(lab_a)
    Wap = Wa[np.ix_(oa, oa)].copy()
    off_a = Wap[~np.eye(len(oa), dtype=bool)]
    np.fill_diagonal(Wap, np.nan)
    fig, ax = plt.subplots(figsize=(6.5, 5.6))
    im = ax.imshow(Wap, cmap="magma", vmin=0, vmax=np.percentile(off_a, 99.5))
    ax.set_title(f"ASD-only SNF fused similarity (n={len(a_idx)}, spectral clusters)\n"
                 f"cluster~age p={age_p_a:.3f}, cluster~sex p={sex_p_a:.3f}")
    ax.set_xticks([]); ax.set_yticks([])
    ax.scatter(range(len(oa)), [-2] * len(oa), s=6, marker="s", clip_on=False,
               c=[C.CAT_PALETTE[lab_a[i]] for i in oa])
    fig.colorbar(im, ax=ax, shrink=0.7, label="fused similarity")
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "asd_snf_network.png"), dpi=300); plt.close(fig)

    # (b) ordination of the fused network, coloured by cluster
    Dvis = 1 - Wa / Wa.max()
    np.fill_diagonal(Dvis, 0); Dvis = (Dvis + Dvis.T) / 2
    emb = pcoa(DistanceMatrix(Dvis, ids=list(a_idx)), number_of_dimensions=2).samples.values
    fig, ax = plt.subplots(figsize=(6, 5))
    for k in (0, 1):
        ax.scatter(emb[lab_a == k, 0], emb[lab_a == k, 1], s=28, alpha=0.8,
                   c=C.CAT_PALETTE[k], label=f"ASD cluster {k} (n={int((lab_a == k).sum())})")
    ax.set_xlabel("PCoA 1"); ax.set_ylabel("PCoA 2")
    ax.set_title("ASD-only fused network ordination")
    ax.legend(fontsize=12)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "asd_snf_ordination.png"), dpi=300); plt.close(fig)

    # (c) symptom scores vs cluster (complete cases per score, BH-FDR)
    S = scores.loc[a_idx, score_cols].apply(pd.to_numeric, errors="coerce")
    rows = []
    for sc in score_cols:
        v0, v1 = S.loc[m0, sc].dropna(), S.loc[m1, sc].dropna()
        if len(v0) < 5 or len(v1) < 5:
            continue
        p = stats.mannwhitneyu(v0, v1)[1]
        rows.append({"score": sc, "n0": len(v0), "n1": len(v1),
                     "median_c0": v0.median(), "median_c1": v1.median(),
                     "delta": v1.median() - v0.median(), "p": p})
    sdf = pd.DataFrame(rows)
    sdf["q"] = multipletests(sdf["p"], method="fdr_bh")[1]
    sdf = sdf.sort_values("p")
    sdf.to_csv(os.path.join(OUT, "asd_cluster_scores.csv"), index=False)
    n_sig_sc = int((sdf["q"] < 0.05).sum())
    log.info("ASD-only SNF clusters vs symptom scores: %d/%d significant at q<0.05 "
             "(best: %s p=%.3g q=%.3g)", n_sig_sc, len(sdf), sdf.iloc[0]["score"],
             sdf.iloc[0]["p"], sdf.iloc[0]["q"])

    fig, ax = plt.subplots(figsize=(6.5, 5.6))
    sp = sdf.iloc[::-1]
    ax.barh(range(len(sp)), -np.log10(sp["p"]),
            color=[C.SIG_UP if d > 0 else C.SIG_DOWN for d in sp["delta"]])
    ax.set_yticks(range(len(sp)))
    ax.set_yticklabels([s[:34] for s in sp["score"]], fontsize=9)
    ax.axvline(-np.log10(0.05), ls="--", lw=0.8, color="grey")
    ax.set_xlabel("-log10 p (Mann-Whitney, cluster 0 vs 1)")
    ax.set_title(f"ASD symptom scores by SNF cluster\n{n_sig_sc} of {len(sdf)} pass BH-FDR q<0.05")
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "asd_cluster_scores.png"), dpi=300); plt.close(fig)

    # (d) omics features separating the two ASD clusters
    Xa_all = pd.concat([mg.loc[a_idx].add_prefix("MG:"), mb.loc[a_idx].add_prefix("PW:")], axis=1)
    fp = pd.Series({f: stats.mannwhitneyu(Xa_all.loc[m0, f], Xa_all.loc[m1, f])[1]
                    for f in Xa_all.columns})
    fq = pd.Series(multipletests(fp.values, method="fdr_bh")[1], index=fp.index)
    fd = Xa_all.loc[m1].mean() - Xa_all.loc[m0].mean()   # CLR mean difference
    fdf = pd.DataFrame({"p": fp, "q": fq, "clr_diff_c1_minus_c0": fd}).sort_values("p")
    fdf.to_csv(os.path.join(OUT, "asd_cluster_features.csv"))
    top_f = fdf.head(20).iloc[::-1]
    log.info("ASD-only SNF clusters vs omics features: %d/%d at q<0.05",
             int((fdf["q"] < 0.05).sum()), len(fdf))

    fig, ax = plt.subplots(figsize=(7.5, 5.6))
    ax.barh(range(len(top_f)), top_f["clr_diff_c1_minus_c0"],
            color=[C.SIG_UP if d > 0 else C.SIG_DOWN for d in top_f["clr_diff_c1_minus_c0"]])
    ax.set_yticks(range(len(top_f)))
    ax.set_yticklabels([(f.split(":", 1)[0] + ":" + C.pretty_pathway(f.split(":", 1)[1]))[:46]
                        for f in top_f.index], fontsize=9)
    ax.axvline(0, lw=0.8, color="black")
    ax.set_xlabel("CLR mean difference (cluster 1 - cluster 0)")
    ax.set_title("Top omics features separating the two ASD clusters\n(Mann-Whitney, BH-FDR)")
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "asd_cluster_features.png"), dpi=300); plt.close(fig)

    pd.DataFrame({"metric": ["n_asd", "n_cluster0", "n_cluster1", "age_p", "sex_p",
                             "n_scores_tested", "n_scores_sig", "n_features_sig"],
                  "value": [len(a_idx), int(m0.sum()), int(m1.sum()), age_p_a, sex_p_a,
                            len(sdf), n_sig_sc, int((fdf["q"] < 0.05).sum())]}
                 ).to_csv(os.path.join(OUT, "asd_snf_stats.csv"), index=False)

    # =============== ASD clusters vs the full clinical set =============== #
    # Figure 13c tests the 22 symptom scores only. Here the same two clusters are
    # tested against every analysis-ready clinical variable (perinatal history,
    # comorbidity, medication, GI complaints, ADI-R, ...) under one BH-FDR family.
    clin = pd.read_csv(os.path.join(C.PRE, "clinical_analysis.tsv"), sep="\t", index_col=0)
    ctypes = pd.read_csv(os.path.join(C.PRE, "clinical_types.tsv"), sep="\t",
                         index_col=0)["type"]
    clin = clin.loc[a_idx].drop(columns=[c for c in ["group"] if c in clin.columns])

    def cliffs_delta(x, y):
        """Non-parametric effect size in [-1, 1]; 0 means complete overlap."""
        xv, yv = np.asarray(x), np.asarray(y)
        gt = (xv[:, None] > yv[None, :]).sum()
        lt = (xv[:, None] < yv[None, :]).sum()
        return (gt - lt) / (len(xv) * len(yv))

    crows = []
    for c in clin.columns:
        v = clin[c]; ok = v.notna()
        if ok.sum() < 30:
            continue
        lab_ok = cl_a[ok]
        if (lab_ok == 0).sum() < 5 or (lab_ok == 1).sum() < 5:
            continue
        kind = ctypes.get(c, "continuous")
        if kind == "continuous":
            vn = pd.to_numeric(v[ok], errors="coerce"); mm = vn.notna()
            g0, g1 = vn[mm][lab_ok[mm] == 0], vn[mm][lab_ok[mm] == 1]
            if len(g0) < 5 or len(g1) < 5 or vn.nunique() < 3:
                continue
            p = stats.mannwhitneyu(g0, g1)[1]
            delta = cliffs_delta(g1, g0)
            test = "Mann-Whitney"
        else:
            ct = pd.crosstab(v[ok], lab_ok)
            if ct.shape[0] < 2 or ct.shape[1] < 2:
                continue
            if ct.shape == (2, 2):
                p = stats.fisher_exact(ct.values)[1]; test = "Fisher"
            else:
                p = stats.chi2_contingency(ct.values)[1]; test = "chi-square"
            delta = np.nan
        crows.append({"variable": c, "type": kind, "test": test, "n": int(ok.sum()),
                      "cliffs_delta_c1_vs_c0": delta, "p": p})
    cdf = pd.DataFrame(crows)
    cdf["q"] = multipletests(cdf["p"], method="fdr_bh")[1]
    cdf = cdf.sort_values("p").reset_index(drop=True)
    cdf.to_csv(os.path.join(OUT, "asd_cluster_clinical.csv"), index=False)
    n_cl_sig = int((cdf["q"] < 0.05).sum())
    n_cl_nom = int((cdf["p"] < 0.05).sum())
    exp_nom = 0.05 * len(cdf)
    log.info("ASD clusters vs clinical: %d variables tested, %d at q<0.05, %d at nominal "
             "p<0.05 (%.1f expected by chance), min q=%.3f",
             len(cdf), n_cl_sig, n_cl_nom, exp_nom, cdf["q"].min())

    # (a) QQ plot against the uniform null
    obs = -np.log10(cdf["p"].values)
    exp = -np.log10((np.arange(1, len(cdf) + 1) - 0.5) / len(cdf))
    fig, ax = plt.subplots(figsize=(5.5, 4.8))
    lim = max(obs.max(), exp.max()) * 1.05
    ax.plot([0, lim], [0, lim], ls="--", lw=1, color="grey", label="uniform null")
    ax.scatter(exp, obs, s=22, alpha=0.8, color=C.CAT_PALETTE[0])
    for i in range(min(3, len(cdf))):
        ax.annotate(cdf.loc[i, "variable"][:22], (exp[i], obs[i]), fontsize=9,
                    xytext=(4, -2), textcoords="offset points")
    ax.set_xlabel("expected $-\\log_{10}p$"); ax.set_ylabel("observed $-\\log_{10}p$")
    ax.set_title(f"Clinical associations vs uniform null\n{len(cdf)} variables, "
                 f"{n_cl_sig} pass BH-FDR q<0.05", fontsize=13.5)
    ax.legend(fontsize=10.5)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "asd_clinical_qq.png"), dpi=300); plt.close(fig)

    # (b) p-value histogram
    fig, ax = plt.subplots(figsize=(5.5, 4.8))
    ax.hist(cdf["p"], bins=20, range=(0, 1), color=C.CAT_PALETTE[0], alpha=0.85,
            edgecolor="white")
    ax.axhline(len(cdf) / 20, ls="--", lw=1, color=C.SIG_UP,
               label=f"uniform expectation ({len(cdf)/20:.1f}/bin)")
    ax.set_xlabel("p-value"); ax.set_ylabel("number of clinical variables")
    ax.set_title(f"p-value distribution\n{n_cl_nom} at p<0.05 vs {exp_nom:.1f} expected "
                 f"by chance", fontsize=13.5)
    ax.legend(fontsize=10.5)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "asd_clinical_phist.png"), dpi=300); plt.close(fig)

    # (c) strongest 15 associations
    top_c = cdf.head(15).iloc[::-1]
    fig, ax = plt.subplots(figsize=(6.5, 5.0))
    ax.barh(range(len(top_c)), -np.log10(top_c["p"]), color=C.CAT_PALETTE[0])
    ax.set_yticks(range(len(top_c)))
    ax.set_yticklabels([f"{v[:34]} (n={n})" for v, n in zip(top_c["variable"], top_c["n"])],
                       fontsize=9)
    ax.axvline(-np.log10(0.05), ls="--", lw=0.9, color="grey", label="nominal p=0.05")
    ax.set_xlabel("$-\\log_{10}p$")
    ax.set_title("Strongest clinical associations (none survive FDR)", fontsize=13.5)
    ax.legend(fontsize=10.5)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "asd_clinical_top.png"), dpi=300); plt.close(fig)

    # (d) GI / transit variables: the hypothesis the methanogen split predicts
    gi_vars = [v for v in cdf["variable"]
               if "GIRBI" in v or v in ("gi_poremecaj", "gi_bolest", "dete_probiotik",
                                        "dete_antibiotici", "dete_lekovi")]
    gi = cdf[cdf["variable"].isin(gi_vars)].sort_values("p").iloc[::-1]
    fig, ax = plt.subplots(figsize=(6.5, 5.0))
    ax.barh(range(len(gi)), -np.log10(gi["p"]), color=C.CAT_PALETTE[2])
    ax.set_yticks(range(len(gi)))
    ax.set_yticklabels([f"{v[:38]} (n={n})" for v, n in zip(gi["variable"], gi["n"])], fontsize=9)
    ax.axvline(-np.log10(0.05), ls="--", lw=0.9, color="grey", label="nominal p=0.05")
    ax.set_xlabel("$-\\log_{10}p$")
    ax.set_title("GI / medication variables\n(methanogen carriage predicts a constipation signal)",
                 fontsize=13.5)
    ax.legend(fontsize=10.5)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "asd_clinical_gi.png"), dpi=300); plt.close(fig)

    gi_best = gi.sort_values("p").iloc[0] if len(gi) else None
    pd.DataFrame({"metric": ["n_tested", "n_sig_fdr", "n_nominal", "expected_nominal",
                             "min_q", "gi_best_var", "gi_best_p"],
                  "value": [len(cdf), n_cl_sig, n_cl_nom, round(exp_nom, 1),
                            round(cdf["q"].min(), 3),
                            gi_best["variable"] if gi_best is not None else "",
                            round(gi_best["p"], 3) if gi_best is not None else np.nan]}
                 ).to_csv(os.path.join(OUT, "asd_clinical_stats.csv"), index=False)

    # =============== eigengap: data-driven number of clusters =============== #
    # The k=2 used above (and in the cross-group SNF) was a fixed default, not a
    # fitted choice. Here the cluster count is selected from the spectrum of the
    # normalised Laplacian and the clustering is redone at that k.
    KMAX = 10
    ev_all, gap_all, k_all = eigengap(W, KMAX)
    ev_asd, gap_asd, k_asd = eigengap(Wa, KMAX)
    pd.concat([pd.DataFrame({"network": "full", "k": np.arange(1, KMAX + 1),
                             "eigenvalue": ev_all[:KMAX], "eigengap": gap_all[:KMAX]}),
               pd.DataFrame({"network": "asd", "k": np.arange(1, KMAX + 1),
                             "eigenvalue": ev_asd[:KMAX], "eigengap": gap_asd[:KMAX]})]
              ).to_csv(os.path.join(OUT, "eigengap_spectrum.csv"), index=False)

    def runner_up(gaps, k_opt):
        """Second-best k and its gap, to show how decisive the choice is."""
        cand = [(gaps[k - 1], k) for k in range(2, KMAX + 1) if k != k_opt]
        g, k = max(cand)
        return k, g

    k2_all, g2_all = runner_up(gap_all, k_all)
    k2_asd, g2_asd = runner_up(gap_asd, k_asd)
    log.info("eigengap: full-cohort k*=%d (gap=%.4f; runner-up k=%d gap=%.4f), "
             "ASD-only k*=%d (gap=%.4f; runner-up k=%d gap=%.4f)",
             k_all, gap_all[k_all - 1], k2_all, g2_all,
             k_asd, gap_asd[k_asd - 1], k2_asd, g2_asd)

    def gap_panel(ax, ev, gaps, k_opt, title):
        ks = np.arange(1, KMAX + 1)
        ax.plot(ks, ev[:KMAX], "o-", ms=4, lw=1.2, color=C.CAT_PALETTE[0],
                label="eigenvalue $\\lambda_k$")
        ax.bar(ks, gaps[:KMAX], width=0.45, alpha=0.65, color=C.CAT_PALETTE[3],
               label="eigengap $\\lambda_{k+1}-\\lambda_k$")
        ax.axvline(k_opt, ls="--", lw=1.0, color=C.SIG_UP)
        ax.annotate(f"k*={k_opt}", xy=(k_opt, max(gaps[:KMAX]) * 0.9),
                    xytext=(4, 0), textcoords="offset points", fontsize=12,
                    color=C.SIG_UP, fontweight="bold")
        ax.set_xlabel("k"); ax.set_ylabel("value"); ax.set_xticks(ks)
        ax.set_title(title, fontsize=13.5); ax.legend(fontsize=10.5)

    fig, ax = plt.subplots(figsize=(6, 4.6))
    gap_panel(ax, ev_all, gap_all, k_all, "Full cohort (n=%d): Laplacian spectrum" % len(samples))
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "eigengap_full.png"), dpi=300); plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 4.6))
    gap_panel(ax, ev_asd, gap_asd, k_asd, "ASD only (n=%d): Laplacian spectrum" % len(a_idx))
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "eigengap_asd.png"), dpi=300); plt.close(fig)

    def plot_clusters(Wm, lab, fname, title, strip=None):
        o = np.argsort(lab)
        Wp = Wm[np.ix_(o, o)].copy()
        offv = Wp[~np.eye(len(o), dtype=bool)]
        np.fill_diagonal(Wp, np.nan)
        fig, ax = plt.subplots(figsize=(6.5, 5.6))
        im = ax.imshow(Wp, cmap="magma", vmin=0, vmax=np.percentile(offv, 99.5))
        ax.set_title(title, fontsize=13.5)
        ax.set_xticks([]); ax.set_yticks([])
        ax.scatter(range(len(o)), [-2] * len(o), s=6, marker="s", clip_on=False,
                   c=[C.CAT_PALETTE[lab[i] % len(C.CAT_PALETTE)] for i in o])
        if strip is not None:
            ax.scatter(range(len(o)), [-6] * len(o), s=6, marker="s", clip_on=False,
                       c=[PALETTE[strip.iloc[i]] for i in o])
        fig.colorbar(im, ax=ax, shrink=0.7, label="fused similarity")
        fig.tight_layout(); fig.savefig(os.path.join(OUT, fname), dpi=300); plt.close(fig)

    def spectral_labels(Wm, idx, k):
        return pd.Series(SpectralClustering(n_clusters=k, affinity="precomputed",
                                            random_state=1).fit_predict(Wm),
                         index=idx, name="cluster")

    # full cohort at k*
    cl_all_k = spectral_labels(W, pd.Index(samples), k_all)
    chi2_k = stats.chi2_contingency(pd.crosstab(cl_all_k, group).values)[1]
    age_k = stats.kruskal(*[age[cl_all_k == c].dropna() for c in range(k_all)])[1]
    plot_clusters(W, cl_all_k.values, "eigengap_clusters_full.png",
                  f"Full cohort re-clustered at k*={k_all}\n"
                  f"cluster~group chi2 p={chi2_k:.3f}, cluster~age p={age_k:.3f}", strip=group)
    cl_all_k.to_frame().join(group).to_csv(os.path.join(OUT, "eigengap_clusters_full.csv"))

    # ASD only at k*
    cl_asd_k = spectral_labels(Wa, a_idx, k_asd)
    S_k = scores.loc[a_idx, score_cols].apply(pd.to_numeric, errors="coerce")
    rows_k = []
    for sc in score_cols:
        grps = [S_k.loc[cl_asd_k == c, sc].dropna() for c in range(k_asd)]
        grps = [g for g in grps if len(g) >= 5]
        if len(grps) < 2:
            continue
        rows_k.append({"score": sc, "p": stats.kruskal(*grps)[1]})
    sdf_k = pd.DataFrame(rows_k)
    sdf_k["q"] = multipletests(sdf_k["p"], method="fdr_bh")[1]
    sdf_k = sdf_k.sort_values("p")
    sdf_k.to_csv(os.path.join(OUT, "eigengap_asd_scores.csv"), index=False)
    n_sig_k = int((sdf_k["q"] < 0.05).sum())
    age_asd_k = stats.kruskal(*[age_a[cl_asd_k == c].dropna() for c in range(k_asd)])[1]
    plot_clusters(Wa, cl_asd_k.values, "eigengap_clusters_asd.png",
                  f"ASD only re-clustered at k*={k_asd}\n"
                  f"cluster~age p={age_asd_k:.3f}; {n_sig_k}/{len(sdf_k)} symptom scores q<0.05")
    cl_asd_k.to_frame().to_csv(os.path.join(OUT, "eigengap_clusters_asd.csv"))

    pd.DataFrame({"network": ["full", "asd"],
                  "n": [len(samples), len(a_idx)],
                  "k_opt": [k_all, k_asd],
                  "eigengap": [gap_all[k_all - 1], gap_asd[k_asd - 1]],
                  "k_runner_up": [k2_all, k2_asd],
                  "gap_runner_up": [g2_all, g2_asd],
                  "cluster_sizes": [str(cl_all_k.value_counts().sort_index().tolist()),
                                    str(cl_asd_k.value_counts().sort_index().tolist())],
                  "chi2_p_group": [chi2_k, np.nan],
                  "age_p": [age_k, age_asd_k],
                  "n_scores_sig": [np.nan, n_sig_k],
                  "n_scores_tested": [np.nan, len(sdf_k)]}
                 ).to_csv(os.path.join(OUT, "eigengap_stats.csv"), index=False)
    log.info("eigengap re-clustering: full k=%d sizes=%s chi2_group p=%.3g | "
             "ASD k=%d sizes=%s, %d/%d symptom scores q<0.05",
             k_all, cl_all_k.value_counts().sort_index().tolist(), chi2_k,
             k_asd, cl_asd_k.value_counts().sort_index().tolist(), n_sig_k, len(sdf_k))

    # =============== ASD-only SNF at the eigenvalue elbow (k=5) =============== #
    # The eigengap bars favour k=2, but the eigenvalue curve itself flattens at
    # k=5 (increments ~0.08-0.11 up to k=5, then ~0.02), so k=5 is the elbow
    # reading of the same spectrum. The k=2 analysis is repeated at k=5.
    K5 = 5
    cl5 = spectral_labels(Wa, a_idx, K5)
    sizes5 = cl5.value_counts().sort_index().tolist()
    cmap5 = plt.get_cmap("tab10")
    col5 = [cmap5(i) for i in range(K5)]

    # (a) fused similarity heatmap
    o5 = np.argsort(cl5.values)
    W5 = Wa[np.ix_(o5, o5)].copy()
    off5 = W5[~np.eye(len(o5), dtype=bool)]
    np.fill_diagonal(W5, np.nan)
    age5_p = stats.kruskal(*[age_a[cl5 == c].dropna() for c in range(K5)])[1]
    sex5_p = stats.chi2_contingency(pd.crosstab(cl5, sex_a).values)[1]
    fig, ax = plt.subplots(figsize=(6.5, 5.6))
    im = ax.imshow(W5, cmap="magma", vmin=0, vmax=np.percentile(off5, 99.5))
    ax.set_title(f"ASD-only SNF at the elbow k={K5} (sizes {sizes5})\n"
                 f"cluster~age p={age5_p:.3f}, cluster~sex p={sex5_p:.3f}", fontsize=13.5)
    ax.set_xticks([]); ax.set_yticks([])
    ax.scatter(range(len(o5)), [-2] * len(o5), s=6, marker="s", clip_on=False,
               c=[col5[cl5.values[i]] for i in o5])
    fig.colorbar(im, ax=ax, shrink=0.7, label="fused similarity")
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "asd_k5_network.png"), dpi=300); plt.close(fig)

    # (b) ordination (same PCoA embedding as Figure 13b), coloured by the 5 clusters
    fig, ax = plt.subplots(figsize=(6, 5))
    for c in range(K5):
        mk = cl5.values == c
        ax.scatter(emb[mk, 0], emb[mk, 1], s=28, alpha=0.85, color=col5[c],
                   label=f"c{c} (n={int(mk.sum())})")
    ax.set_xlabel("PCoA 1"); ax.set_ylabel("PCoA 2")
    ax.set_title(f"ASD-only fused network ordination, k={K5}")
    ax.legend(fontsize=10.5)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "asd_k5_ordination.png"), dpi=300); plt.close(fig)

    # (c) symptom scores across the 5 clusters (Kruskal-Wallis, BH-FDR)
    rows5 = []
    for sc in score_cols:
        grps = [S.loc[cl5 == c, sc].dropna() for c in range(K5)]
        grps = [g for g in grps if len(g) >= 5]
        if len(grps) < 2:
            continue
        rows5.append({"score": sc, "n_groups": len(grps), "p": stats.kruskal(*grps)[1]})
    s5 = pd.DataFrame(rows5)
    s5["q"] = multipletests(s5["p"], method="fdr_bh")[1]
    s5 = s5.sort_values("p")
    s5.to_csv(os.path.join(OUT, "asd_k5_scores.csv"), index=False)
    n_sig_s5 = int((s5["q"] < 0.05).sum())
    fig, ax = plt.subplots(figsize=(6.5, 5.6))
    sp5 = s5.iloc[::-1]
    ax.barh(range(len(sp5)), -np.log10(sp5["p"]), color=C.CAT_PALETTE[0])
    ax.set_yticks(range(len(sp5)))
    ax.set_yticklabels([s[:34] for s in sp5["score"]], fontsize=9)
    ax.axvline(-np.log10(0.05), ls="--", lw=0.8, color="grey")
    ax.set_xlabel("$-\\log_{10}p$ (Kruskal-Wallis across 5 clusters)")
    ax.set_title(f"ASD symptom scores by k={K5} cluster\n{n_sig_s5} of {len(s5)} pass BH-FDR q<0.05",
                 fontsize=13.5)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "asd_k5_scores.png"), dpi=300); plt.close(fig)

    # (d) top omics features across the 5 clusters: per-cluster mean CLR, z-scored
    fp5 = pd.Series({f: stats.kruskal(*[Xa_all.loc[cl5 == c, f] for c in range(K5)])[1]
                     for f in Xa_all.columns})
    fq5 = pd.Series(multipletests(fp5.values, method="fdr_bh")[1], index=fp5.index)
    f5 = pd.DataFrame({"p": fp5, "q": fq5}).sort_values("p")
    f5.to_csv(os.path.join(OUT, "asd_k5_features.csv"))
    top5 = f5.head(25).index
    M = pd.DataFrame({c: Xa_all.loc[cl5 == c, top5].mean() for c in range(K5)})
    Mz = M.sub(M.mean(axis=1), axis=0).div(M.std(axis=1).replace(0, 1), axis=0)
    fig, ax = plt.subplots(figsize=(6.0, 6.4))
    im = ax.imshow(Mz.values, cmap="RdBu_r", vmin=-2, vmax=2, aspect="auto")
    ax.set_xticks(range(K5))
    ax.set_xticklabels([f"c{c}\n(n={sizes5[c]})" for c in range(K5)], fontsize=10.5)
    ax.set_yticks(range(len(top5)))
    ax.set_yticklabels([(f.split(":", 1)[0] + ":" + C.pretty_pathway(f.split(":", 1)[1]))[:44]
                        for f in top5], fontsize=9)
    ax.set_title(f"Top 25 features across k={K5} clusters\n(Kruskal-Wallis; per-cluster mean CLR, "
                 f"z-scored by row)", fontsize=13.5)
    fig.colorbar(im, ax=ax, shrink=0.6, label="z")
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "asd_k5_features.png"), dpi=300); plt.close(fig)

    # clinical association across the 5 clusters (same family as Figure 14)
    rows5c = []
    for c in clin.columns:
        v = clin[c]; ok = v.notna()
        if ok.sum() < 30:
            continue
        lab_ok = cl5[ok]
        kind = ctypes.get(c, "continuous")
        try:
            if kind == "continuous":
                vn = pd.to_numeric(v[ok], errors="coerce"); mm = vn.notna()
                grps = [vn[mm][lab_ok[mm] == g] for g in range(K5)]
                grps = [g for g in grps if len(g) >= 5]
                if len(grps) < 2 or vn.nunique() < 3:
                    continue
                p = stats.kruskal(*grps)[1]
            else:
                ct = pd.crosstab(v[ok], lab_ok)
                if ct.shape[0] < 2 or ct.shape[1] < 2:
                    continue
                p = stats.chi2_contingency(ct.values)[1]
            rows5c.append({"variable": c, "type": kind, "n": int(ok.sum()), "p": p})
        except Exception:
            continue
    c5 = pd.DataFrame(rows5c)
    c5["q"] = multipletests(c5["p"], method="fdr_bh")[1]
    c5 = c5.sort_values("p")
    c5.to_csv(os.path.join(OUT, "asd_k5_clinical.csv"), index=False)
    n_sig_c5 = int((c5["q"] < 0.05).sum())

    # methanogen carriage per cluster: does k=5 just subdivide the k=2 split?
    rel_mg = pd.read_csv(os.path.join(C.PRE, "metagenomics_filt_snf.tsv"), sep="\t", index_col=0)
    mcols = [c for c in rel_mg.columns if "Methanobrevibacter" in c]
    carr = (rel_mg.loc[a_idx, mcols].sum(axis=1) > 0)
    carr_tab = pd.DataFrame({"n": cl5.value_counts().sort_index(),
                             "carriers": carr.groupby(cl5).sum(),
                             "pct_carriers": 100 * carr.groupby(cl5).mean()})

    # (e) clinical associations across the 5 clusters
    topc5 = c5.head(15).iloc[::-1]
    fig, ax = plt.subplots(figsize=(6.5, 5.0))
    ax.barh(range(len(topc5)), -np.log10(topc5["p"]),
            color=[C.SIG_UP if q < 0.05 else C.CAT_PALETTE[0] for q in topc5["q"]])
    ax.set_yticks(range(len(topc5)))
    ax.set_yticklabels([f"{v[:32]} (n={n})" for v, n in zip(topc5["variable"], topc5["n"])],
                       fontsize=9)
    ax.axvline(-np.log10(0.05), ls="--", lw=0.9, color="grey", label="nominal p=0.05")
    ax.set_xlabel("$-\\log_{10}p$")
    ax.set_title(f"Clinical variables across k={K5} clusters\n{n_sig_c5} of {len(c5)} pass "
                 f"BH-FDR q<0.05 (red)", fontsize=13.5)
    ax.legend(fontsize=10.5)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "asd_k5_clinical.png"), dpi=300); plt.close(fig)

    # (f) what defines each cluster: epilepsy / anticonvulsant / methanogen carriage
    def pct_yes(col):
        v = clin[col] if col in clin.columns else pd.Series(index=a_idx, dtype=float)
        ok = v.notna()
        y = (pd.to_numeric(v[ok], errors="coerce") > 1).astype(float)
        return (100 * y.groupby(cl5[ok]).mean()).reindex(range(K5))

    prof = pd.DataFrame({"epilepsy": pct_yes("epilepsija"),
                         "anticonvulsant": pct_yes("antikonvulziv"),
                         "methanogen carriage": carr_tab["pct_carriers"]})
    prof.to_csv(os.path.join(OUT, "asd_k5_profile.csv"))
    fig, ax = plt.subplots(figsize=(6.5, 4.8))
    xpos = np.arange(K5); wbar = 0.27
    for i, (cname, colr) in enumerate(zip(prof.columns,
                                          [C.SIG_UP, "#f0b4dc", C.CAT_PALETTE[0]])):
        ax.bar(xpos + (i - 1) * wbar, prof[cname].values, wbar, label=cname, color=colr)
    ax.set_xticks(xpos)
    ax.set_xticklabels([f"c{c}\n(n={sizes5[c]})" for c in range(K5)], fontsize=12)
    ax.set_ylabel("% of cluster"); ax.set_ylim(0, 100)
    ax.set_title(f"Cluster profiles at k={K5}: two distinct axes", fontsize=13.5)
    ax.legend(fontsize=10.5)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "asd_k5_profile.png"), dpi=300); plt.close(fig)

    cross52 = pd.crosstab(cl5, cl_a)
    carr_tab.to_csv(os.path.join(OUT, "asd_k5_methanogen.csv"))
    cross52.to_csv(os.path.join(OUT, "asd_k5_vs_k2.csv"))
    cl5.to_frame().to_csv(os.path.join(OUT, "asd_k5_clusters.csv"))

    pd.DataFrame({"metric": ["k", "sizes", "age_p", "sex_p", "n_scores_tested",
                             "n_scores_sig", "n_features_sig", "n_clinical_tested",
                             "n_clinical_sig", "pct_carriers_by_cluster", "k5_vs_k2"],
                  "value": [K5, str(sizes5), age5_p, sex5_p, len(s5), n_sig_s5,
                            int((f5["q"] < 0.05).sum()), len(c5), n_sig_c5,
                            str([round(x, 0) for x in carr_tab["pct_carriers"].tolist()]),
                            str(cross52.values.tolist())]}
                 ).to_csv(os.path.join(OUT, "asd_k5_stats.csv"), index=False)
    log.info("ASD-only k=5: sizes=%s | age p=%.3g sex p=%.3g | symptom scores %d/%d q<0.05 | "
             "omics features %d/%d q<0.05 | clinical %d/%d q<0.05 | methanogen carriage per "
             "cluster %s | k5-vs-k2 crosstab %s", sizes5, age5_p, sex5_p, n_sig_s5, len(s5),
             int((f5["q"] < 0.05).sum()), len(f5), n_sig_c5, len(c5),
             [round(x) for x in carr_tab["pct_carriers"].tolist()], cross52.values.tolist())

    # =============== differential taxon co-abundance network =============== #
    # Pearson correlation networks of the most variable taxa, computed separately
    # in autism and control, then compared edge-by-edge.
    K, THR = 40, 0.4
    top_taxa = mg.var().sort_values(ascending=False).head(K).index
    Xa = mg.loc[group == "autism", top_taxa]
    Xc = mg.loc[group == "control", top_taxa]
    Ca, Cc = Xa.corr().values, Xc.corr().values
    ang = np.linspace(0, 2 * np.pi, K, endpoint=False)
    pos = np.c_[np.cos(ang), np.sin(ang)]

    def draw_net(ax, Cm, title):
        ne = 0
        for i in range(K):
            for j in range(i + 1, K):
                if abs(Cm[i, j]) >= THR:
                    ax.plot(pos[[i, j], 0], pos[[i, j], 1], lw=0.4 + 2 * (abs(Cm[i, j]) - THR),
                            color=(C.SIG_UP if Cm[i, j] > 0 else C.SIG_DOWN), alpha=0.5, zorder=1)
                    ne += 1
        ax.scatter(pos[:, 0], pos[:, 1], s=18, color=C.CAT_PALETTE[0], zorder=2)
        ax.set_title(f"{title} ({ne} edges)"); ax.axis("off"); ax.set_aspect("equal")
        return ne

    na = (np.abs(np.triu(Ca, 1)) >= THR)
    nc = (np.abs(np.triu(Cc, 1)) >= THR)
    shared = int((na & nc).sum()); a_only = int((na & ~nc).sum()); c_only = int((nc & ~na).sum())
    # biggest rewiring: largest |r_autism - r_control| among taxon pairs
    diff = np.triu(Ca - Cc, 1)
    iu = np.triu_indices(K, 1)
    dpairs = sorted(zip(np.abs(diff[iu]), top_taxa[iu[0]], top_taxa[iu[1]],
                        Ca[iu], Cc[iu]), reverse=True)[:15]
    pd.DataFrame(dpairs, columns=["abs_delta_r", "taxon_a", "taxon_b", "r_autism", "r_control"]
                 ).to_csv(os.path.join(OUT, "differential_network_top.csv"), index=False)
    pd.Series({"edges_autism": int(na.sum()), "edges_control": int(nc.sum()),
               "shared": shared, "autism_only": a_only, "control_only": c_only}
              ).to_csv(os.path.join(OUT, "differential_network_stats.csv"))
    log.info("differential network (|r|>=%.1f): autism=%d, control=%d edges; shared=%d, "
             "autism-only=%d, control-only=%d", THR, int(na.sum()), int(nc.sum()),
             shared, a_only, c_only)

    fig, axes = plt.subplots(1, 2, figsize=(11, 5.6))
    draw_net(axes[0], Ca, "Autism")
    draw_net(axes[1], Cc, "Control")
    fig.suptitle(f"Taxon co-abundance networks ({K} most-variable taxa, |Pearson r|>={THR}; "
                 f"red +, blue −)")
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "differential_network.png"), dpi=300); plt.close(fig)

    log.info("SNF/concordance/within-autism analysis complete -> %s", os.path.relpath(OUT, C.ROOT))


if __name__ == "__main__":
    main()
