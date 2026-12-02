"""Gene-family (UniRef90) differential abundance (PLAN_MM.md; Chen et al. parity).

Adds the gene/enzyme functional layer that Chen et al. analysed. HUMAnN
`*_genefamilies.tsv` (UniRef90) files are parsed directly (the UniRef90->EC
utility mapping was unreachable offline, so features remain UniRef90 gene
families = the "genes" level; enzyme/EC names are unavailable here). Only
community-total (unstratified) rows are used. Prevalent genes are TSS-normalised,
CLR-transformed and tested for differential abundance (~group+age+sex, BH-FDR).
Outputs -> results/genefamilies/.
"""
from __future__ import annotations

import os
from collections import Counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import mm_common as C

C.set_style()
log = C.get_logger("genefamilies")
GF_DIR = os.path.join(C.DATA, "metabolomics_raw_data")
OUT = os.path.join(C.RESULTS, "genefamilies")
PREVALENCE = 0.25          # keep genes present in >=25% of samples
MAX_FEATURES = 8000        # cap for tractability (most prevalent kept)


def sample_files():
    fs = sorted(f for f in os.listdir(GF_DIR) if f.endswith("_genefamilies.tsv"))
    return [(f.split("_kneaddata")[0], os.path.join(GF_DIR, f)) for f in fs]


def main():
    # The per-sample HUMAnN tables live inside data/metabolomics_raw_data/archive.zip
    # and must be extracted before this step can run. Without them the matrix is
    # empty and downstream transforms fail with an opaque numpy error, so skip
    # loudly instead.
    if not sample_files():
        log.warning("NO INPUT FILES in %s -- extract archive.zip (198 per-sample "
                    "HUMAnN tables) to run this step; skipping", GF_DIR)
        return
    C.ensure_dirs(OUT)
    files = sample_files()
    cov = pd.read_csv(os.path.join(C.PRE, "covariates.tsv"), sep="\t", index_col=0)
    samples = [s for s, _ in files if s in cov.index]
    log.info("gene-family analysis over %d samples", len(samples))

    # ---- pass 1: prevalence of each unstratified UniRef90 (HUMAnN omits zeros) ----
    prev = Counter()
    for s, path in files:
        if s not in cov.index:
            continue
        with open(path) as fh:
            next(fh, None)
            for line in fh:
                i = line.find("\t")
                feat = line[:i]
                if "|" in feat or feat in ("UNMAPPED", "UNGROUPED") or feat.startswith("#"):
                    continue
                prev[feat] += 1
    thr = max(2, int(PREVALENCE * len(samples)))
    kept = [f for f, c in prev.items() if c >= thr]
    kept = sorted(kept, key=lambda f: -prev[f])[:MAX_FEATURES]
    keptset = set(kept)
    log.info("gene families: %d unstratified UniRef90 total -> %d kept (prevalence>=%.0f%%, cap %d)",
             len(prev), len(kept), PREVALENCE * 100, MAX_FEATURES)

    # ---- pass 2: build samples x genes matrix (RPK) ----
    rows = {}
    for s, path in files:
        if s not in cov.index:
            continue
        d = {}
        with open(path) as fh:
            next(fh, None)
            for line in fh:
                i = line.find("\t")
                feat = line[:i]
                if feat in keptset:
                    d[feat] = float(line[i + 1:])
        rows[s] = d
    mat = pd.DataFrame(rows).T.reindex(index=samples, columns=kept).fillna(0.0)
    mat = mat.div(mat.sum(axis=1), axis=0)            # total-sum scaling
    clr = C.clr_transform(mat)
    clr.to_csv(os.path.join(OUT, "genefamilies_clr.tsv"), sep="\t")

    # ---- differential abundance (CLR-LM, age/sex-adjusted, BH-FDR) ----
    da = C.differential_lm(clr, cov)
    da.to_csv(os.path.join(OUT, "genefamilies_differential.csv"))
    nsig = int((da["qval"] < 0.05).sum())
    log.info("gene families: %d significant at q<0.05 (of %d tested)", nsig, len(da))

    # ---- figures: volcano + top genes ----
    fig, ax = plt.subplots(figsize=(7, 5))
    nlq = -np.log10(da["qval"].clip(lower=1e-300))
    colors = [C.sig_color(c, q) for c, q in zip(da["coef_group"], da["qval"])]
    ax.scatter(da["coef_group"], nlq, s=12, c=colors, alpha=0.7, edgecolors="none")
    ax.axhline(-np.log10(0.05), ls="--", c="k", lw=0.8)
    ax.set_xlabel("CLR coefficient (autism − control, age/sex-adj)")
    ax.set_ylabel("-log10(q)")
    ax.set_title(f"Gene-family (UniRef90) differential abundance\n({nsig} sig at q<0.05 of {len(da)})")
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "genefamilies_volcano.png"), dpi=300); plt.close(fig)

    top = da[da["qval"] < 0.05].reindex(
        da["coef_group"].abs().sort_values(ascending=False).index).dropna().head(25)[::-1]
    if len(top):
        fig, ax = plt.subplots(figsize=(8, max(4, 0.32 * len(top))))
        ax.barh(range(len(top)), top["coef_group"],
                color=np.where(top["coef_group"] > 0, C.SIG_UP, C.SIG_DOWN))
        ax.set_yticks(range(len(top))); ax.set_yticklabels([t[:34] for t in top.index], fontsize=9)
        ax.axvline(0, c="k", lw=0.6)
        ax.set_xlabel("CLR coefficient (autism − control)")
        ax.set_title("Top differential gene families (UniRef90; red ↑autism, blue ↑control)")
        fig.tight_layout(); fig.savefig(os.path.join(OUT, "genefamilies_top.png"), dpi=300); plt.close(fig)
    log.info("gene-family analysis complete -> %s", os.path.relpath(OUT, C.ROOT))


if __name__ == "__main__":
    main()
