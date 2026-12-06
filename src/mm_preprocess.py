"""Preprocessing for multi-omics analysis (PLAN_MM.md §3).

Reads the three harmonized matrices and writes analysis-ready, transformed
matrices to results/preprocessed/:

  covariates.tsv              age (2024-birthyear), sex, group  [+ K19/K23 flag]
  metagenomics_filt.tsv       prevalence/abundance-filtered relative abundance
  metagenomics_clr.tsv        CLR of the filtered metagenomics
  metabolomics_filt.tsv       TSS relative abundance, UNMAPPED/UNINTEGRATED dropped, filtered
  metabolomics_clr.tsv        CLR of the filtered metabolomics
  clinical_analysis.tsv       broad clinical set for univariate tests (continuous+categorical, raw)
  clinical_scores.tsv         clean continuous summary scores (SSDS/SDQ/GIRBI) for integration
  clinical_types.tsv          variable -> continuous/categorical
"""
from __future__ import annotations

import os

import numpy as np
import pandas as pd

import mm_common as C

log = C.get_logger("preprocess")

# ---- taxon filter (metagenomics) ------------------------------------------ #
# A taxon is kept if it reaches MIN_READS reads in at least MIN_READ_PREV of the
# samples. This replaced the old "prevalence >=2.5% AND mean relative abundance
# >=1e-5" pair in 2026-12, after a sensitivity analysis over the (prevalence x
# abundance) grid showed that pair was mis-specified:
#
#   * The two floors were not independent. Of the 2693 taxa it removed, 1050
#     went on the abundance floor alone and only 4 on the prevalence floor
#     alone -- PREVALENCE was inert and MIN_MEAN_ABUND was the whole filter.
#   * MIN_MEAN_ABUND took the mean over ALL samples, so a rare taxon's mean was
#     diluted by its zeros. Clearing 1e-5 required ~4e-4 abundance (~8000 reads)
#     in a taxon present in 5 of 198 samples, versus 1e-5 (~200 reads) in a
#     universal one. It was therefore a prevalence x abundance constraint, i.e.
#     a second rarity ban, not an abundance floor. M. sp. YE315 (17.2%
#     prevalence) and M. millerae (15.7%) were excluded by it.
#   * What it discarded was not noise. Against 50 label permutations the taxa
#     it dropped were enriched for p<0.05 by 2.5-5.1x, versus 4.3x for the taxa
#     it kept; the band just below the cut (mean 1e-6..1e-5) was the MOST
#     enriched of all. Holding the per-taxon test fixed and varying only the
#     FDR family, widening the set raised the discovery count on the retained
#     taxa as well (21 -> 30-35 of the same 488), which under BH can only occur
#     if the added taxa are enriched for true effects.
#
# A per-sample read floor fixes the dilution problem: it asks whether the taxon
# was actually measured in each sample, independently of how rare it is overall.
# This is the standard edgeR/filterByExpr form. Depth varies 2.7-fold here, so
# the floor is on reads rather than relative abundance deliberately -- at median
# depth 10 reads is ~5e-7.
MIN_READS = 10           # >=10 Bracken reads ...
MIN_READ_PREV = 0.05     # ... in >=5% of samples (>=10 of 198)

PREVALENCE = 0.025       # PATHWAYS ONLY: keep pathways present in >=2.5% of samples
SNF_PREVALENCE = 0.10    # SNF only: the original strict floors (see mm_preprocess docstring)
SNF_MIN_MEAN_ABUND = 1e-4
AGE_FLAG_SAMPLES = ["K19", "K23"]  # birth-year vs Uzrast inconsistency (PLAN_MM.md §0)


def filter_compositional(df: pd.DataFrame, prevalence: float, min_mean: float | None):
    present = (df > 0).mean(axis=0)
    keep = present >= prevalence
    if min_mean is not None:
        keep &= df.mean(axis=0) >= min_mean
    return df.loc[:, keep]


def filter_by_reads(counts: pd.DataFrame, min_reads: int, min_prev: float):
    """Taxa reaching `min_reads` reads in at least `min_prev` of samples.

    `counts` is taxa x samples (integer Bracken reads). Returns the taxon index.
    Unlike a mean-abundance floor this is evaluated per sample, so a taxon that
    is genuinely abundant where it occurs is not penalised for being rare.
    """
    return counts.index[(counts >= min_reads).mean(axis=1) >= min_prev]


def main():
    C.ensure_dirs(C.PRE)
    mg, mb, cl = C.load_harmonized()
    log.info("loaded harmonized: metagenomics %s, metabolomics %s, clinical %s",
             mg.shape, mb.shape, cl.shape)

    # ----- covariates ----------------------------------------------------- #
    age = C.derive_age(cl)
    sex = C.get_sex(cl)
    group = C.get_group(cl)
    cov = pd.concat([group, age, sex], axis=1)
    cov["age_group"] = C.age_group(age).astype(object)   # 0-7 / 8-12 / 13+
    cov["age_flag"] = [s in AGE_FLAG_SAMPLES for s in cov.index]
    log.info("covariates: %d samples | age missing=%d | sex missing=%d | flagged=%s",
             len(cov), int(age.isna().sum()), int(sex.isna().sum()), AGE_FLAG_SAMPLES)
    log.info("group counts: %s", group.value_counts().to_dict())
    log.info("age_group x group:\n%s",
             pd.crosstab(cov["age_group"], cov["group"]).to_string())

    # ----- metagenomics counts (for DESeq2; integer reads from bracken_num) - #
    raw = pd.read_csv(os.path.join(C.DATA, "merged_bracken.tsv"), sep="\t", low_memory=False)
    num_cols = {c[:-len(".bracken_num")]: c for c in raw.columns if c.endswith(".bracken_num")}
    counts = raw.set_index("name")[[num_cols[s] for s in mg.index]].copy()
    counts.columns = list(mg.index)               # samples in harmonized order
    counts = counts.round().astype(int)
    counts.index.name = "taxon"
    counts, dropped_nm = C.drop_non_microbial(counts, axis="index")
    if dropped_nm:
        log.info("metagenomics counts: dropped %d non-microbial taxa: %s",
                 len(dropped_nm), dropped_nm)
    # Drop reagent/environmental contaminant genera BEFORE anything downstream, so
    # they are absent from the saved count table, the depth covariate, the tested
    # set, the CLR denominator, ANCOM-BC2's sampling-fraction estimate and every
    # FDR family (mm_common.REAGENT_GENERA, from Salter et al. 2014 BMC Biol 12:87
    # Table 1 minus genera that are genuine gut/oral/skin residents). They stay in
    # data/metagenomics.tsv so Figure S1 can still quantify them.
    contam = [t for t in counts.index if C.taxon_genus(t) in C.REAGENT_GENERA]
    counts = counts.drop(index=contam)
    mg = mg.drop(columns=[t for t in contam if t in mg.columns])
    log.info("removed %d taxa in %d reagent/environmental genera before analysis",
             len(contam), len({C.taxon_genus(t) for t in contam}))

    counts.to_csv(os.path.join(C.PRE, "metagenomics_counts.tsv"), sep="\t")
    log.info("metagenomics counts (for DESeq2): %d taxa x %d samples", *counts.shape)

    # ----- sequencing depth covariate -------------------------------------- #
    # Total classified Bracken reads per sample, as log10. Carried into
    # covariates.tsv so every model can adjust for it: CLR removes the
    # compositional constraint but NOT the fact that deeper samples detect more
    # taxa, which is the artifact that dominated the HUMAnN block.
    depth = counts.sum(axis=0).reindex(cov.index)
    cov["depth"] = depth
    cov["log_depth"] = np.log10(depth.replace(0, np.nan))
    cov.to_csv(os.path.join(C.PRE, "covariates.tsv"), sep="\t")
    log.info("sequencing depth: median %.3g reads (min %.3g, max %.3g); log10 range %.2f-%.2f",
             depth.median(), depth.min(), depth.max(),
             cov["log_depth"].min(), cov["log_depth"].max())
    rich = (mg > 0).sum(axis=1).reindex(cov.index)
    log.info("depth vs taxon richness: Pearson r=%.3f (how much detection tracks depth)",
             cov["log_depth"].corr(rich))

    # ----- metagenomics (relative abundance / CLR) ------------------------ #
    keep_taxa = set(filter_by_reads(counts, MIN_READS, MIN_READ_PREV))
    missing = keep_taxa - set(mg.columns)
    if missing:
        log.warning("%d taxa pass the read filter but are absent from the relative-abundance "
                    "matrix and are dropped: %s", len(missing), sorted(missing)[:5])
    mg_filt = mg[[t for t in mg.columns if t in keep_taxa]]   # keep mg column order
    mg_filt = mg_filt.div(mg_filt.sum(axis=1), axis=0)  # re-close
    log.info("metagenomics: %d -> %d taxa after >=%d reads in >=%.0f%% of samples",
             mg.shape[1], mg_filt.shape[1], MIN_READS, MIN_READ_PREV * 100)
    mg_clr = C.clr_transform(mg_filt)
    mg_filt.to_csv(os.path.join(C.PRE, "metagenomics_filt.tsv"), sep="\t")
    mg_clr.to_csv(os.path.join(C.PRE, "metagenomics_clr.tsv"), sep="\t")

    # ----- SNF-only matrices at the ORIGINAL strict filter ----------------- #
    # Similarity Network Fusion is kept on prevalence>=10% / mean>=1e-4 while
    # every other analysis uses the relaxed floors above. SNF builds a
    # sample-by-sample affinity graph, so each extra near-empty taxon adds a
    # mostly-zero dimension to the distance that defines that graph; the strict
    # set keeps the fused network comparable with the SNF results reported
    # earlier. Figures built on these matrices say so in their captions.
    mg_snf = filter_compositional(mg, SNF_PREVALENCE, SNF_MIN_MEAN_ABUND)
    mg_snf = mg_snf.div(mg_snf.sum(axis=1), axis=0)
    C.clr_transform(mg_snf).to_csv(os.path.join(C.PRE, "metagenomics_clr_snf.tsv"), sep="\t")
    mg_snf.to_csv(os.path.join(C.PRE, "metagenomics_filt_snf.tsv"), sep="\t")
    log.info("SNF-only matrix: %d taxa at prevalence>=%.1f%% & mean>=%.0e (vs %d for "
             "everything else)", mg_snf.shape[1], SNF_PREVALENCE * 100,
             SNF_MIN_MEAN_ABUND, mg_filt.shape[1])

    # ----- metabolomics (functional pathways) ----------------------------- #
    drop = [c for c in mb.columns if c in ("UNMAPPED", "UNINTEGRATED")]
    mb2 = mb.drop(columns=drop)
    log.info("metabolomics: dropped %s; %d pathways remain", drop, mb2.shape[1])
    mb_tss = mb2.div(mb2.sum(axis=1), axis=0)            # total-sum scaling
    mb_filt = filter_compositional(mb_tss, PREVALENCE, None)
    mb_filt = mb_filt.div(mb_filt.sum(axis=1), axis=0)
    log.info("metabolomics: %d -> %d pathways after prevalence>=%.0f%%",
             mb2.shape[1], mb_filt.shape[1], PREVALENCE * 100)
    # relabel pathways with physiological (MetaCyc) names, dropping the PWY id prefix
    pretty = {c: C.pretty_pathway(c) for c in mb_filt.columns}
    if len(set(pretty.values())) == len(pretty):        # rename only if still unique
        mb_filt = mb_filt.rename(columns=pretty)
        log.info("metabolomics: relabelled %d pathways to physiological names", len(pretty))
    mb_clr = C.clr_transform(mb_filt)
    mb_filt.to_csv(os.path.join(C.PRE, "metabolomics_filt.tsv"), sep="\t")
    mb_clr.to_csv(os.path.join(C.PRE, "metabolomics_clr.tsv"), sep="\t")

    # SNF-only pathway block, at the same strict prevalence as its taxon block
    # (see the metagenomics section above): SNF fuses the two, so both sides
    # must come from the same filtering regime.
    mb_snf = filter_compositional(mb_tss, SNF_PREVALENCE, None)
    mb_snf = mb_snf.div(mb_snf.sum(axis=1), axis=0)
    pretty_snf = {c: C.pretty_pathway(c) for c in mb_snf.columns}
    if len(set(pretty_snf.values())) == len(pretty_snf):
        mb_snf = mb_snf.rename(columns=pretty_snf)
    C.clr_transform(mb_snf).to_csv(os.path.join(C.PRE, "metabolomics_clr_snf.tsv"), sep="\t")
    log.info("SNF-only pathway matrix: %d pathways at prevalence>=%.0f%% (vs %d elsewhere)",
             mb_snf.shape[1], SNF_PREVALENCE * 100, mb_filt.shape[1])

    # ----- clinical ------------------------------------------------------- #
    continuous, categorical, dropped = C.classify_clinical_columns(cl)
    log.info("clinical: %d continuous, %d categorical, %d dropped",
             len(continuous), len(categorical), len(dropped))
    for c, reason in list(dropped.items())[:5]:
        log.info("clinical drop e.g. %s -> %s", c, reason)

    # broad analysis set (raw values; univariate tests handle missingness/types)
    analysis = cl[continuous + categorical].copy()
    analysis.insert(0, "group", group)
    analysis.insert(1, "age", age)
    analysis.insert(2, "sex", sex.map({"M": 1, "F": 0}))
    analysis.to_csv(os.path.join(C.PRE, "clinical_analysis.tsv"), sep="\t")

    types = pd.Series(
        {**{c: "continuous" for c in continuous}, **{c: "categorical" for c in categorical}},
        name="type")
    types.to_csv(os.path.join(C.PRE, "clinical_types.tsv"), sep="\t")

    # clean continuous summary scores for integration (SSDS/SDQ/GIRBI + age)
    score_cols = [c for c in C.CLINICAL_SCORE_BLOCK if c in cl.columns]
    scores = cl[score_cols].apply(pd.to_numeric, errors="coerce")
    scores.insert(0, "age", age)
    log.info("clinical score block for integration: %d scores (+age), %d samples",
             len(score_cols), len(scores))
    scores.to_csv(os.path.join(C.PRE, "clinical_scores.tsv"), sep="\t")

    log.info("preprocessing complete -> %s", os.path.relpath(C.PRE, C.ROOT))


if __name__ == "__main__":
    main()
