"""Autism-only MOFA2 integration (PLAN_MM.md §5.1, autism-subset rerun).

Repeats the unsupervised MOFA2 factor model on the AUTISM samples only, on the
two CLR omics blocks. Within autism the ASD symptom scores (SSDS/SDQ/GIRBI) are
available, so the informative output here is the factor--clinical correlation
(which latent axes track symptom dimensions). Group-prediction outputs (XGBoost
on group) are omitted because the subset is single-class. Outputs ->
results/integration/mofa/ (mofa_autism*.{png,csv}).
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
log = C.get_logger("mofa_autism")
OUT = os.path.join(C.RESULTS, "integration", "mofa")
N_FACTORS = 8
TOP_VAR = 500


def most_variable(df, n):
    return df[df.var().sort_values(ascending=False).head(min(n, df.shape[1])).index]


def main():
    C.ensure_dirs(OUT)
    mg = pd.read_csv(os.path.join(C.PRE, "metagenomics_clr.tsv"), sep="\t", index_col=0)
    mb = pd.read_csv(os.path.join(C.PRE, "metabolomics_clr.tsv"), sep="\t", index_col=0)
    cov = pd.read_csv(os.path.join(C.PRE, "covariates.tsv"), sep="\t", index_col=0)
    scores = pd.read_csv(os.path.join(C.PRE, "clinical_scores.tsv"), sep="\t", index_col=0)

    aut = [s for s in mg.index if str(cov.loc[s, "group"]) == "autism"]
    log.info("autism-only MOFA on %d samples", len(aut))
    mgv = most_variable(mg.loc[aut], TOP_VAR)
    mbv = most_variable(mb.loc[aut], TOP_VAR)

    from mofapy2.run.entry_point import entry_point
    ent = entry_point()
    ent.set_data_options(scale_views=True)
    ent.set_data_matrix([[mgv.values], [mbv.values]],
                        views_names=["metagenomics", "pathways"],
                        samples_names=[aut],
                        features_names=[list(mgv.columns), list(mbv.columns)])
    ent.set_model_options(factors=N_FACTORS, spikeslab_weights=True, ard_weights=True)
    ent.set_train_options(iter=1000, convergence_mode="fast", seed=1, verbose=False)
    ent.build(); ent.run()
    model_path = os.path.join(OUT, "mofa_autism_model.hdf5")
    ent.save(model_path, save_data=False)

    import h5py
    with h5py.File(model_path, "r") as f:
        views = [v.decode() if isinstance(v, bytes) else v for v in f["views"]["views"][()]]
        Z = f["expectations"]["Z"]["group0"][()].T
        r2 = np.atleast_2d(f["variance_explained"]["r2_per_factor"]["group0"][()])
    if r2.shape[0] != len(views):
        r2 = r2.T
    factors = pd.DataFrame(Z, index=aut, columns=[f"Factor{i+1}" for i in range(Z.shape[1])])
    r2df = pd.DataFrame(r2, index=views, columns=factors.columns)
    factors.to_csv(os.path.join(OUT, "mofa_autism_factors.csv"))
    log.info("autism MOFA variance explained per view: %s", r2df.sum(axis=1).round(1).to_dict())

    # factor vs clinical (symptom) scores + age/sex — the meaningful within-autism output
    age = pd.to_numeric(cov.loc[aut, "age"], errors="coerce")
    sex01 = cov.loc[aut, "sex"].map({"M": 1.0, "F": 0.0})
    clin = pd.DataFrame(index=aut)
    clin["age"] = age.values; clin["sex"] = sex01.values
    for c in C.CLINICAL_SCORE_BLOCK:
        if c in scores.columns:
            clin[c] = pd.to_numeric(scores.loc[aut, c], errors="coerce").values
    cmat = pd.DataFrame(index=factors.columns, columns=clin.columns, dtype=float)
    for fac in factors.columns:
        for v in clin.columns:
            d = pd.concat([factors[fac], clin[v]], axis=1).dropna()
            cmat.loc[fac, v] = stats.spearmanr(d.iloc[:, 0], d.iloc[:, 1])[0] if len(d) > 5 else np.nan
    cmat.astype(float).to_csv(os.path.join(OUT, "mofa_autism_factor_clinical.csv"))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.6),
                                   gridspec_kw={"width_ratios": [1, 2]})
    im1 = ax1.imshow(r2df.values, aspect="auto", cmap="viridis")
    ax1.set_yticks(range(len(views))); ax1.set_yticklabels(views)
    ax1.set_xticks(range(r2df.shape[1])); ax1.set_xticklabels(r2df.columns, rotation=45, ha="right", fontsize=10.5)
    for (i, j), v in np.ndenumerate(r2df.values):
        ax1.text(j, i, f"{v:.1f}", ha="center", va="center", fontsize=9,
                 color="w" if v < r2df.values.max() * 0.6 else "k")
    ax1.set_title("Autism MOFA: variance explained (%)", fontsize=13.5)
    fig.colorbar(im1, ax=ax1, shrink=0.6)
    im2 = ax2.imshow(cmat.astype(float).values, cmap="RdBu_r", vmin=-0.6, vmax=0.6, aspect="auto")
    ax2.set_yticks(range(len(cmat))); ax2.set_yticklabels(cmat.index, fontsize=12)
    ax2.set_xticks(range(cmat.shape[1])); ax2.set_xticklabels([c[:22] for c in cmat.columns],
                                                              rotation=90, fontsize=9)
    ax2.set_title("Autism MOFA: factor – clinical/symptom-score correlation (Spearman)", fontsize=13.5)
    fig.colorbar(im2, ax=ax2, shrink=0.6, label="rho")
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "mofa_autism.png"), dpi=300); plt.close(fig)
    # report strongest factor-symptom association
    best = cmat.astype(float).abs().drop(columns=["age", "sex"], errors="ignore").max().max()
    log.info("autism MOFA: strongest |factor-symptom rho| = %.2f", best if pd.notna(best) else float("nan"))
    log.info("autism-only MOFA complete -> %s", os.path.relpath(OUT, C.ROOT))


if __name__ == "__main__":
    main()
