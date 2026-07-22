"""Three-block MOFA2 on ASD-only samples (metagenomics + pathways + clinical).

Adds a MOFA2 model trained on the autism subset across ALL THREE modalities:
metagenomics (CLR), functional pathways (CLR), and the clinical symptom-score
block (SSDS/SDQ/GIRBI). mofapy2 natively handles the missing values in the
clinical block. Produces:
  * mofa_asd3_variance.png       — variance explained (factor importance) per
                                   factor per view + per-view totals
  * mofa_asd3_association.png    — factor associations with age, sex and each
                                   symptom score (which factor tracks what)
  * mofa_asd3_weights_F{k}.png   — for EVERY factor, top feature importances
                                   (weights) in each of the three views
Outputs -> results/integration/mofa/.
"""
from __future__ import annotations

import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

import mm_common as C

C.set_style()
log = C.get_logger("mofa_asd3")
OUT = os.path.join(C.RESULTS, "integration", "mofa")
N_FACTORS = 10
TOP_VAR = 500      # cap metagenomics/pathways features for stability
TOP_W = 10         # top +/- features shown per factor per omics view


def most_variable(df, n):
    return df[df.var().sort_values(ascending=False).head(min(n, df.shape[1])).index]


def main():
    C.ensure_dirs(OUT)
    mg = pd.read_csv(os.path.join(C.PRE, "metagenomics_clr.tsv"), sep="\t", index_col=0)
    mb = pd.read_csv(os.path.join(C.PRE, "metabolomics_clr.tsv"), sep="\t", index_col=0)
    cov = pd.read_csv(os.path.join(C.PRE, "covariates.tsv"), sep="\t", index_col=0)
    scores = pd.read_csv(os.path.join(C.PRE, "clinical_scores.tsv"), sep="\t", index_col=0)

    aut = [s for s in mg.index if str(cov.loc[s, "group"]) == "autism"]
    score_cols = [c for c in C.CLINICAL_SCORE_BLOCK if c in scores.columns]  # 22 SSDS/SDQ/GIRBI
    mgv = most_variable(mg.loc[aut], TOP_VAR)
    mbv = most_variable(mb.loc[aut], TOP_VAR)
    clin = scores.loc[aut, score_cols].apply(pd.to_numeric, errors="coerce")
    log.info("ASD 3-block MOFA: %d samples | metagenomics %d, pathways %d, clinical %d (scores)",
             len(aut), mgv.shape[1], mbv.shape[1], clin.shape[1])
    log.info("clinical-block missingness: %.0f%% of entries NaN", 100 * clin.isna().mean().mean())

    from mofapy2.run.entry_point import entry_point
    ent = entry_point()
    ent.set_data_options(scale_views=True)
    ent.set_data_matrix([[mgv.values], [mbv.values], [clin.values]],
                        views_names=["metagenomics", "pathways", "clinical"],
                        samples_names=[aut],
                        features_names=[list(mgv.columns), list(mbv.columns), list(clin.columns)])
    ent.set_model_options(factors=N_FACTORS, spikeslab_weights=True, ard_weights=True)
    ent.set_train_options(iter=1000, convergence_mode="fast", seed=1, verbose=False)
    ent.build(); ent.run()
    model_path = os.path.join(OUT, "mofa_asd3_model.hdf5")
    ent.save(model_path, save_data=False)

    import h5py
    with h5py.File(model_path, "r") as f:
        views = [v.decode() if isinstance(v, bytes) else v for v in f["views"]["views"][()]]
        Z = f["expectations"]["Z"]["group0"][()].T                     # samples x factors
        W = {v: f["expectations"]["W"][v][()] for v in views}          # factors x features
        r2 = np.atleast_2d(f["variance_explained"]["r2_per_factor"]["group0"][()])
    if r2.shape[0] != len(views):
        r2 = r2.T
    nfac = Z.shape[1]
    facnames = [f"Factor{i+1}" for i in range(nfac)]
    factors = pd.DataFrame(Z, index=aut, columns=facnames)
    factors.to_csv(os.path.join(OUT, "mofa_asd3_factors.csv"))
    feats = {"metagenomics": list(mgv.columns), "pathways": list(mbv.columns), "clinical": list(clin.columns)}
    r2df = pd.DataFrame(r2, index=views, columns=facnames)
    r2df.to_csv(os.path.join(OUT, "mofa_asd3_variance.csv"))
    log.info("variance explained per view (total %%): %s", r2df.sum(axis=1).round(1).to_dict())

    # -------- Figure: variance explained (factor importance) --------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.4), gridspec_kw={"width_ratios": [3, 1]})
    im = ax1.imshow(r2df.values, aspect="auto", cmap="viridis")
    ax1.set_yticks(range(len(views))); ax1.set_yticklabels(views)
    ax1.set_xticks(range(nfac)); ax1.set_xticklabels(facnames, rotation=45, ha="right", fontsize=7)
    for (i, j), v in np.ndenumerate(r2df.values):
        ax1.text(j, i, f"{v:.1f}", ha="center", va="center", fontsize=6,
                 color="w" if v < r2df.values.max() * 0.6 else "k")
    ax1.set_title("Variance explained (%) per factor per view — factor importance")
    fig.colorbar(im, ax=ax1, shrink=0.7, label="% variance")
    tot = r2df.sum(axis=1)
    ax2.barh(range(len(views)), tot.values, color=[C.CAT_PALETTE[0], C.CAT_PALETTE[2], C.CAT_PALETTE[1]])
    ax2.set_yticks(range(len(views))); ax2.set_yticklabels(views)
    ax2.set_xlabel("total % variance"); ax2.set_title("Total per view")
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "mofa_asd3_variance.png"), dpi=150); plt.close(fig)

    # -------- Figure: factor associations with covariates + symptom scores --------
    age = pd.to_numeric(cov.loc[aut, "age"], errors="coerce")
    sex01 = cov.loc[aut, "sex"].map({"M": 1.0, "F": 0.0})
    assoc_vars = pd.DataFrame({"age": age.values, "sex": sex01.values}, index=aut)
    for c in score_cols:
        assoc_vars[c] = clin[c].values
    amat = pd.DataFrame(index=facnames, columns=assoc_vars.columns, dtype=float)
    for fac in facnames:
        for v in assoc_vars.columns:
            d = pd.concat([factors[fac], assoc_vars[v]], axis=1).dropna()
            amat.loc[fac, v] = stats.spearmanr(d.iloc[:, 0], d.iloc[:, 1])[0] if len(d) > 5 else np.nan
    amat.astype(float).to_csv(os.path.join(OUT, "mofa_asd3_association.csv"))
    fig, ax = plt.subplots(figsize=(12, 4.6))
    im = ax.imshow(amat.astype(float).values, cmap="RdBu_r", vmin=-0.6, vmax=0.6, aspect="auto")
    ax.set_yticks(range(nfac)); ax.set_yticklabels(facnames, fontsize=8)
    ax.set_xticks(range(amat.shape[1])); ax.set_xticklabels([c[:22] for c in amat.columns],
                                                            rotation=90, fontsize=6)
    ax.set_title("ASD 3-block MOFA: factor – covariate/symptom-score correlation (Spearman)")
    fig.colorbar(im, ax=ax, shrink=0.7, label="rho")
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "mofa_asd3_association.png"), dpi=150); plt.close(fig)

    # -------- Per-factor feature importances (weights), one figure per factor --------
    for k, fac in enumerate(facnames):
        fig, axes = plt.subplots(1, 3, figsize=(14, 5))
        for ax, v in zip(axes, views):
            w = pd.Series(W[v][k], index=feats[v])
            if v == "clinical":
                sel = w.reindex(w.abs().sort_values(ascending=False).index)  # all scores
            else:
                sel = pd.concat([w.sort_values().head(TOP_W), w.sort_values().tail(TOP_W)])
            sel = sel.sort_values()
            ax.barh(range(len(sel)), sel.values,
                    color=np.where(sel.values > 0, C.SIG_UP, C.SIG_DOWN))
            ax.axvline(0, c="k", lw=0.6)
            ax.set_yticks(range(len(sel)))
            ax.set_yticklabels([s.split(":")[0][:34] for s in sel.index], fontsize=6)
            ax.set_title(f"{v}  ({r2df.loc[v, fac]:.1f}% var)", fontsize=9)
        fig.suptitle(f"ASD 3-block MOFA — {fac}: feature importances (weights) per view", fontweight="bold")
        fig.tight_layout(); fig.savefig(os.path.join(OUT, f"mofa_asd3_weights_{fac}.png"), dpi=140); plt.close(fig)
    log.info("ASD 3-block MOFA complete: %d factors, per-factor weight figures written -> %s",
             nfac, os.path.relpath(OUT, C.ROOT))


if __name__ == "__main__":
    main()
