"""Species-stratified functional contributions (PLAN_MM.md; Chen et al. parity).

Uses HUMAnN's per-species stratification (`PWY...|g__Genus.s__Species` rows in
the pathabundance files) to show WHICH taxa contribute the top differential
pathways, and whether that contribution differs autism vs control — a
host-microbe functional-attribution analysis. Output -> results/metabolomics/.
"""
from __future__ import annotations

import os
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import mm_common as C

C.set_style()
log = C.get_logger("pathway_contrib")
MB_DIR = os.path.join(C.DATA, "metabolomics_raw_data")
OUT = os.path.join(C.RESULTS, "metabolomics")
N_PATHWAYS = 6     # top differential pathways to dissect
N_SPECIES = 6      # top contributing species shown per pathway


def species_of(feat):
    m = re.search(r"s__([^.|]+)", feat)
    if m:
        return m.group(1).replace("_", " ")
    return "unclassified" if "unclassified" in feat.lower() else "other"


def main():
    # The per-sample HUMAnN tables live inside data/metabolomics_raw_data/archive.zip
    # and must be extracted before this step can run. Without them the matrix is
    # empty and downstream transforms fail with an opaque numpy error, so skip
    # loudly instead.
    if not (os.path.isdir(MB_DIR) and
            any(f.endswith("_pathabundance.tsv") for f in os.listdir(MB_DIR))):
        log.warning("NO INPUT FILES in %s -- extract archive.zip (198 per-sample "
                    "HUMAnN tables) to run this step; skipping", MB_DIR)
        return
    cov = pd.read_csv(os.path.join(C.PRE, "covariates.tsv"), sep="\t", index_col=0)
    group = cov["group"].astype(str)
    # top differential pathways by |effect| from the existing pathway analysis
    dp = pd.read_csv(os.path.join(OUT, "differential_pathways.csv"), index_col=0)
    # differential index is now the physiological pathway NAME (id dropped upstream)
    top_pw = dp.reindex(dp["coef_group"].abs().sort_values(ascending=False).index).head(N_PATHWAYS).index.tolist()
    top_names = set(top_pw)
    log.info("dissecting species contributions for %d pathways: %s", len(top_pw), [p[:34] for p in top_pw])

    files = sorted(f for f in os.listdir(MB_DIR) if f.endswith("_pathabundance.tsv"))
    # per pathway (name) -> per sample -> per species contribution; raw rows are
    # "PWY-xxxx: name|g__...", matched to top pathways by physiological name.
    contrib = {p: {} for p in top_pw}
    for fn in files:
        s = fn.split("_kneaddata")[0]
        if s not in cov.index:
            continue
        with open(os.path.join(MB_DIR, fn)) as fh:
            next(fh, None)
            for line in fh:
                i = line.find("\t")
                feat = line[:i]
                if "|" not in feat:
                    continue
                name = C.pretty_pathway(feat.split("|")[0])
                if name in top_names:
                    val = float(line[i + 1:])
                    contrib[name].setdefault(s, {}).setdefault(species_of(feat), 0.0)
                    contrib[name][s][species_of(feat)] += val

    # figure: per pathway, mean stratified abundance of top species, autism vs control
    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    rows_csv = []
    for ax, p in zip(axes.ravel(), top_pw):
        df = pd.DataFrame(contrib[p]).T.fillna(0.0)          # samples x species
        if df.empty:
            ax.axis("off"); continue
        df = df.reindex(cov.index).fillna(0.0)
        top_sp = df.mean().sort_values(ascending=False).head(N_SPECIES).index.tolist()
        means = {}
        for grp in ["autism", "control"]:
            m = group.reindex(df.index) == grp
            means[grp] = df.loc[m, top_sp].mean()
        y = np.arange(len(top_sp)); h = 0.4
        ax.barh(y + h/2, means["autism"].values, height=h, color=C.GROUP_COLORS["autism"], label="autism")
        ax.barh(y - h/2, means["control"].values, height=h, color=C.GROUP_COLORS["control"], label="control")
        ax.set_yticks(y); ax.set_yticklabels([sp[:26] for sp in top_sp], fontsize=9)
        ax.set_title(p[:40], fontsize=12)
        ax.set_xlabel("mean stratified abundance", fontsize=10.5)
        for sp in top_sp:
            rows_csv.append({"pathway": p, "species": sp,
                             "autism_mean": means["autism"][sp], "control_mean": means["control"][sp]})
    axes.ravel()[0].legend(fontsize=10.5)
    fig.suptitle("Species contributions to top differential pathways (HUMAnN stratification)",
                 fontweight="bold")
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "pathway_species_contrib.png"), dpi=300); plt.close(fig)
    pd.DataFrame(rows_csv).to_csv(os.path.join(OUT, "pathway_species_contrib.csv"), index=False)
    log.info("pathway contribution analysis complete -> %s", os.path.relpath(OUT, C.ROOT))


if __name__ == "__main__":
    main()
