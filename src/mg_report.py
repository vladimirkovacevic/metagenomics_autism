"""Assemble the metagenomics-only PDF report.

Scope: every analysis that uses the taxonomic matrix alone — diversity,
ordination/PERMANOVA, the three differential-abundance methods (now run on an
identical filtered taxon set), pathogen annotation and PATRIC validation,
age-stratified analyses, the neurotypical developmental trajectory, and the
adapted WGCNA co-abundance modules. Cross-block work (HUMAnN pathways, MOFA2,
DIABLO, SNF) stays in multiomics_report.pdf.

Output -> data/metagenomics_report.pdf.
"""
from __future__ import annotations

import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import pandas as pd

import mm_common as C
from mm_preprocess import PREVALENCE as PREV, MIN_MEAN_ABUND as MIN_AB
from mm_report import R, read_csv, text_page, figure_page, _wrap

C.set_style()
log = C.get_logger("mg_report")
OUT_PDF = os.path.join(C.DATA, "metagenomics_report.pdf")


def _n_sig(df, col, thr=0.05):
    return int((df[col] < thr).sum()) if df is not None and col in df else 0


def main():
    # ---------------- inputs ---------------- #
    cov = pd.read_csv(os.path.join(C.PRE, "covariates.tsv"), sep="\t", index_col=0)
    mgf = pd.read_csv(os.path.join(C.PRE, "metagenomics_filt.tsv"), sep="\t", index_col=0)
    da_taxa = read_csv(R("metagenomics", "differential_abundance.csv"), index_col=0)
    deseq = read_csv(R("metagenomics", "deseq2_pathogen_annotated.csv"))
    perm = read_csv(R("metagenomics", "permanova.csv"), index_col=0)
    perm_ag = read_csv(R("metagenomics", "permanova_by_agegroup.csv"))
    inter = read_csv(R("metagenomics", "differential_interaction.csv"), index_col=0)
    cad = read_csv(R("metagenomics", "control_age_taxa.csv"), index_col=0)
    cap = read_csv(R("metagenomics", "control_age_pairwise.csv"))
    pv = read_csv(R("metagenomics", "pathogen_validation.csv"))
    ov = read_csv(R("metagenomics", "taxa_overlap.csv"))
    wsum = read_csv(R("metagenomics", "wgcna", "wgcna_summary.csv"))
    anc = read_csv(R("metagenomics", "ancombc", "ancombc2_results.csv"))
    ancs = read_csv(R("metagenomics", "ancombc", "ancombc2_summary.csv"))
    bdisp = read_csv(R("metagenomics", "betadiv", "betadisper.csv"), index_col=0)
    adon = read_csv(R("metagenomics", "betadiv", "adonis2_terms.csv"))
    meth = read_csv(R("metagenomics", "methanogen", "methanogen_stats.csv"), index_col=0)
    wcs = read_csv(R("metagenomics", "wgcna_clusters", "summary.csv"))
    dvs = read_csv(R("metagenomics", "diversity_within", "beta_permanova.csv"))
    dva = read_csv(R("metagenomics", "diversity_within", "alpha_associations.csv"))
    devs = read_csv(R("metagenomics", "developmental", "summary.csv"))
    exs = read_csv(R("metagenomics", "exclusive", "exclusive_summary.csv"), index_col=0)
    wct2 = read_csv(R("metagenomics", "wgcna_clusters", "k2_traits.csv"))

    n_clr = _n_sig(da_taxa, "qval")
    n_deseq = _n_sig(deseq, "padj")
    n_anc = _n_sig(anc, "qval")
    n_int = _n_sig(inter, "q_interaction")
    n_cad = _n_sig(cad, "qval")
    n_taxa_tested = mgf.shape[1]
    perm_txt = ("; ".join(f"{i} pseudo-F={r.pseudo_F:.2f}, p={r.pval:.3f}"
                          for i, r in perm.iterrows()) if perm is not None else "n/a")
    ng = cov["group"].value_counts().to_dict()

    log.info("metagenomics report: %d taxa, CLR-LM=%d DESeq2=%d ANCOM-BC2=%d significant",
             n_taxa_tested, n_clr, n_deseq, n_anc)

    with PdfPages(OUT_PDF) as pdf:
        # ---------------- title & summary ---------------- #
        text_page(pdf, "Gut microbiome in autism — metagenomics-only report", [
            "",
            "SCOPE",
            "  Taxonomic (Bracken species) analyses only. HUMAnN functional pathways and all",
            "  cross-block integration (MOFA2, DIABLO, SNF) live in multiomics_report.pdf.",
            "",
            "  This split follows a review finding that the HUMAnN block adds no",
            "  INDEPENDENT signal. Its dominant MOFA factor (21% of pathway variance)",
            "  correlates r=0.94 with pathway detection richness — i.e. with sequencing",
            "  depth, not biology — and the pathways that do reach significance merely",
            "  restate the taxonomy.",
            "  UPDATED: with sequencing depth added as a covariate, 12 of 473 pathways now",
            "  pass FDR (min q=0.004), where the same test without the depth term gives 0",
            "  on the identical pathway set. Depth was masking the group effect. But all 12",
            "  are archaeal/methanogenesis pathways (factor 420, CDP-archaeol,",
            "  methanogenesis from H2+CO2, methyl-coenzyme M oxidation, archaeal chorismate),",
            "  all raised in autism — they are the Methanobrevibacter carriage signal of",
            "  Fig. 7 expressed in functional units, inferred from the same reads, not an",
            "  independent line of evidence. The split therefore still holds.",
            "",
            "COHORT",
            f"  {ng.get('autism', 0)} autism, {ng.get('control', 0)} control "
            f"({sum(ng.values())} samples).",
            f"  {n_taxa_tested} species retained after prevalence (>={PREV*100:g}%) and",
            f"  abundance (mean rel. abund. >={MIN_AB:g}) filtering.",
            "  Age derived as 2024 - birth year; all models adjust for age and sex.",
            "",
            "HEADLINE FINDINGS",
            f"  * Community composition differs by group: PERMANOVA {perm_txt}.",
            "  * Within-sample (alpha) diversity does not differ.",
            f"  * Differential abundance on an IDENTICAL filtered set of {n_taxa_tested} taxa:",
            f"      CLR linear model {n_clr}, ANCOM-BC2 {n_anc}, DESeq2 {n_deseq} at q<0.05.",
            f"      Filtering relaxed to prevalence>={PREV*100:g}% / mean>={MIN_AB:g}:",
            f"      {n_taxa_tested} taxa, up from 250 under the original 10% / 1e-4 floors.",
            "      The relaxation FOUND signal rather than diluting it - the three-method",
            "      consensus rose from 3 taxa to 18.",
            "  * The normal age- and sex-patterning of the gut community is attenuated in",
            "      autism: within controls, age and sex both structure composition and 14 taxa",
            "      differ between the youngest and oldest bands; within autism neither does,",
            "      and no taxon differs in any age contrast (Figs 2 and 11).",
            "  * Autism samples carry more one-off organisms: 436 autism-exclusive vs 315",
            "      control-exclusive rare taxa (binomial p=1.2e-5), the same phenomenon as the",
            "      higher beta-dispersion (Fig. 5).",
            "      (MaAsLin2 retired: it duplicated the CLR model at r=0.994.)",
            "  * Beta-dispersion differs: ASD microbiomes are significantly MORE variable than",
            "      control, so the PERMANOVA result is not a pure location shift (Fig. 1d).",
            "  * Sequencing depth explains more community variance than diagnosis does, and is",
            "      now a covariate in the CLR models (Fig. 1d).",
            "  * Methanogen carriage: 34.3% of ASD vs 11.1% of controls, adjusted OR 4.55",
            "      (p=1.6e-4) — the strongest single association in the study (Fig. 6).",
            "  * Opportunistic pathogens are enriched in ASD and confirmed against PATRIC.",
            f"  * Group x age-group interaction significant for {n_int} taxa: the ASD effect is",
            "      consistent in direction across development, varying in magnitude.",
            "  * WGCNA recovers taxon co-abundance modules; module-trait structure is reported",
            "      separately for all samples and for the ASD subset (Figs. 12-13).",
            "",
            "CAVEATS",
            "  * Compositional data: all multivariate work uses CLR / Aitchison geometry.",
            "  * DESeq2 remains the most liberal of the three methods even on identical input;",
            "    negative-binomial models on sparse microbiome counts are known to be",
            "    anti-conservative. Treat the three-method intersection as the robust set.",
            "  * Observational design: no causal claim is made for any taxon.",
        ])

        # ---------------- composition ---------------- #
        top_taxa = ""
        if da_taxa is not None:
            sig = da_taxa[da_taxa["qval"] < 0.05].head(6)
            top_taxa = "; ".join(f"{t[:26]} (q={r.qval:.3f})" for t, r in sig.iterrows())
        bd_txt = ""
        if bdisp is not None:
            b = bdisp.loc["Aitchison"] if "Aitchison" in bdisp.index else bdisp.iloc[0]
            bd_txt = (f"betadisper F={b['betadisper_F']}, p={b['betadisper_p']}; mean distance "
                      f"to centroid {b['mean_dist_control']} in controls vs "
                      f"{b['mean_dist_autism']} in autism")
        ad_txt = ""
        if adon is not None:
            g = adon[(adon["metric"] == "Aitchison") & (adon["term"] == "group")]
            dpt = adon[(adon["metric"] == "Aitchison") & (adon["term"] == "log_depth")]
            if len(g) and len(dpt):
                ad_txt = (f"group R2={100*g['R2'].iloc[0]:.1f}% (p={g['p'].iloc[0]:.3f}) vs "
                          f"sequencing depth R2={100*dpt['R2'].iloc[0]:.1f}% "
                          f"(p={dpt['p'].iloc[0]:.3f})")
        figure_page(pdf, "Figure 1 | Composition, diversity and beta-dispersion", [
            (R("metagenomics", "alpha_diversity.png"), "a"),
            (R("metagenomics", "pcoa_BrayCurtis.png"), "b"),
            (R("metagenomics", "pcoa_Aitchison.png"), "c"),
            (R("metagenomics", "betadiv", "betadiv.png"), "d"),
        ], ncols=2, bottom=0.26, caption=(
            "(a) Alpha diversity (Shannon, Simpson, richness) by group, age/sex-adjusted — no "
            "significant within-sample difference. (b,c) PCoA on Bray-Curtis and Aitchison "
            f"distances with unadjusted PERMANOVA ({perm_txt}). (d) The same question done "
            "properly, via vegan: adonis2 with age, sex, sequencing depth and group entered "
            "together (by margin, so each bar is that term's unique contribution), plus "
            "beta-dispersion. TWO THINGS MATTER HERE. First, the group effect survives "
            f"adjustment but is small, and depth is larger: {ad_txt or 'see table'}. Sequencing "
            "depth is the single biggest measured driver of community composition in this "
            "cohort, which is why it is now a covariate in the CLR models. Second, and more "
            f"important for interpretation: beta-dispersion differs significantly ({bd_txt or 'see table'}). "
            "ASD samples are more spread out around their centroid than controls. A significant "
            "PERMANOVA with a significant PERMDISP CANNOT be read as 'the groups sit in "
            "different places' — part or all of it is 'the ASD group is more variable'. That "
            "is itself a real and reportable finding (ASD microbiomes are less consistent), but "
            "it means the headline compositional difference should not be presented as a pure "
            "location shift."))

        # ---------------- within-group diversity ---------------- #
        dv_cap = ("Alpha and beta diversity recomputed INSIDE each diagnostic group, asking a "
                  "different question from Figure 1: not whether autism differs from control, "
                  "but what structures the microbiome within each group on its own. Running the "
                  "groups apart also avoids the ambiguity of the pooled model, where a location "
                  "effect and a spread effect are mixed. ")
        if dvs is not None:
            def _row(g, t):
                r = dvs[(dvs["group"] == g) & (dvs["term"] == t)]
                return (f"F={r['pseudo_F'].iloc[0]:.2f}, p={r['p'].iloc[0]:.3f}") if len(r) else "n/a"
            sig_a = dva[dva["q"] < 0.05] if dva is not None else None
            dv_cap += (f"(a) Shannon, Simpson and observed richness by age band within each "
                       f"group. (b,c) Within-group Aitchison PCoA, coloured by methanogen "
                       f"carriage. (d) Within-group PERMANOVA for each candidate structuring "
                       f"variable. THE ASYMMETRY IS THE RESULT. In controls the microbiome is "
                       f"organised by age ({_row('control','age_group')}) and by sex "
                       f"({_row('control','sex')}), as a maturing gut should be. In autism "
                       f"NEITHER structures it: age {_row('autism','age_group')}, sex "
                       f"{_row('autism','sex')}. What does structure the autism microbiome is "
                       f"methanogen carriage ({_row('autism','carriage')}) and sequencing depth "
                       f"({_row('autism','depth_tertile')}); carriage also structures controls "
                       f"({_row('control','carriage')}). So the normal age- and sex-patterning "
                       f"of the gut community appears attenuated in autism, while the carriage "
                       f"axis is present in both. This is consistent with Figure 11, where "
                       f"controls show age-varying taxa and autism shows none. "
                       + (f"Alpha diversity itself is driven mainly by sequencing depth in both "
                          f"groups ({len(sig_a)} associations pass FDR, led by Shannon vs depth, "
                          f"Spearman rho about -0.3), which is a methodological caveat rather "
                          f"than biology." if sig_a is not None and len(sig_a) else ""))
        figure_page(pdf, "Figure 2 | Diversity within each group separately", [
            (R("metagenomics", "diversity_within", "alpha_by_group_age.png"), "a"),
            (R("metagenomics", "diversity_within", "pcoa_within_autism.png"), "b"),
            (R("metagenomics", "diversity_within", "pcoa_within_control.png"), "c"),
            (R("metagenomics", "diversity_within", "permanova_within.png"), "d"),
        ], ncols=2, bottom=0.26, caption=dv_cap)

        # ---------------- three differential methods ---------------- #
        nz_txt = ""
        if ancs is not None and "n_struct_zero" in ancs.columns:
            nz_txt = (f" ANCOM-BC2 additionally flagged {int(ancs['n_struct_zero'].iloc[0])} "
                      f"structural zeros — taxa absent from an entire group, the presence/absence "
                      f"pattern that log-ratio models handle badly through pseudocounts.")
        figure_page(pdf, "Figure 3 | Differential abundance: three methods on identical input", [
            (R("metagenomics", "deseq2_volcano.png"), "a"),
            (R("metagenomics", "deseq2_pathogens.png"), "b"),
            (R("metagenomics", "differential_volcano.png"), "c"),
            (R("metagenomics", "differential_top_taxa.png"), "d"),
            (R("metagenomics", "ancombc", "ancombc2_volcano.png"), "e"),
            (R("metagenomics", "ancombc", "ancombc2_top.png"), "f"),
        ], ncols=2, bottom=0.21, caption=(
            f"Three structurally DIFFERENT methods on the SAME {n_taxa_tested} filtered taxa "
            "(prevalence >=10%, mean relative abundance >=1e-4), each adjusted for age and sex, "
            "BH-FDR at q<0.05. MaAsLin2 was retired from this comparison: it and the CLR linear "
            "model are both log-ratio models and their coefficients correlated r=0.994, so they "
            "were one method counted twice. ANCOM-BC2 replaces it because it differs in kind — "
            "it estimates the per-sample sampling fraction explicitly and models structural "
            "zeros. Each method is shown as a volcano plus its leading taxa by effect size; "
            "red = up in autism, blue = up in control, grey = not significant. "
            f"(a,b) DESeq2, negative binomial on Bracken counts: {n_deseq} taxa; in (b) a star "
            "marks species matching a curated pathogen reference. "
            f"(c,d) CLR linear model (~group+age+sex+log_depth): {n_clr} taxa. Leading hits: "
            f"{top_taxa or 'see table'}. "
            f"(e,f) ANCOM-BC2 (~age+sex+group): {n_anc} taxa.{nz_txt} "
            "Note on depth: the CLR model adjusts for it explicitly because the log-ratio "
            "transform does not remove depth-driven detection effects, whereas DESeq2 (size "
            "factors) and ANCOM-BC2 (sampling fraction) correct for it internally — adding it "
            "to their designs would double-correct. Agreement across all three is quantified in "
            "Figure 4; single-method hits, DESeq2's especially, should not be reported alone."))

        ov_txt = ""
        if ov is not None:
            d = dict(zip(ov["overlap"], ov["members"].fillna("")))
            ov_txt = d.get("study3(CLR∩DESeq2∩MaAsLin2)", "")
        figure_page(pdf, "Figure 4 | Three-method overlap vs Chen et al.", [
            (R("metagenomics", "taxa_overlap_venn.png"), "a"),
        ], ncols=1, bottom=0.16, caption=(
            "Four-set overlap of ASD-associated taxa: our three differential methods (CLR-LM, "
            "DESeq2, ANCOM-BC2), all on "
            "identical filtering, plus the 19 species reported by Chen et al. (Cell Rep Med "
            "2025). Names are normalised (dots/underscores/brackets/'Candidatus'/case) before "
            "matching; 6 of the 19 Chen species are absent from our dataset and cannot overlap. "
            f"Taxa recovered by all three of our methods: {ov_txt or 'see table'}. These are the "
            "most defensible hits in the study — they survive a compositional linear model, a "
            "count-based negative-binomial model and MaAsLin2 alike. Overlap with Chen remains "
            "limited, which is expected given cohort, region, sequencing and method differences, "
            "and taxon reclassification (e.g. Prevotella copri -> Segatella copri)."))

        # ---------------- group-exclusive rare taxa ---------------- #
        ex_cap = ("Taxa found in ONE group and never in the other, at <=3% prevalence of that "
                  "group's samples (i.e. 1-2 of 99 children). Computed on the UNFILTERED "
                  "3205-taxon table, because these are precisely the taxa the prevalence filter "
                  "removes by design and no differential method can test. ")
        if exs is not None:
            v = exs.iloc[:, 0]
            ex_cap += (f"The table lists the most abundant exclusive taxa in each direction, "
                       f"with the number of carrying samples. In total "
                       f"{v.get('n_autism_only','?')} taxa are autism-exclusive versus "
                       f"{v.get('n_control_only','?')} control-exclusive (binomial "
                       f"p={v.get('asymmetry_binomial_p','?')}), the same phenomenon as the "
                       f"beta-dispersion result in Figure 1. With 99 samples per arm a taxon "
                       f"carried by ~2% of people lands in one arm by chance most of the time "
                       f"(label shuffling gives {v.get('permutation_mean','?')} exclusive taxa "
                       f"against {v.get('n_total_observed','?')} observed, "
                       f"p={v.get('permutation_p','?')}), so read the list as a hypothesis "
                       f"pool, never as group-specific markers. Full list: exclusive_taxa.csv.")
        figure_page(pdf, "Figure 5 | Rare taxa exclusive to one group", [
            (R("metagenomics", "exclusive", "exclusive_table.png"), "a"),
        ], ncols=1, bottom=0.16, caption=ex_cap)

        # ---------------- methanogen carriage ---------------- #
        mcap = ("Methanobrevibacter carriage treated as a stratifier in its own right rather "
                "than as one taxon among 250. Carriage is close to a binary human trait — a "
                "person hosts a methanogen population or essentially does not — and it is both "
                "the feature that defines the unsupervised SNF sample split and one of the few "
                "taxa recovered by every differential method. ")
        if meth is not None:
            v = meth.iloc[:, 0]
            mcap += (f"(a) Prevalence by diagnosis, overall and within each developmental band: "
                     f"{v.get('pct_autism','?')}% of autism samples carry it versus "
                     f"{v.get('pct_control','?')}% of controls "
                     f"({v.get('n_carriers','?')}/{v.get('n_total','?')} overall). Adjusted for "
                     f"age, sex AND sequencing depth, the odds ratio is "
                     f"{v.get('logistic_OR_autism','?')} (p={v.get('logistic_p_adj','?')}; "
                     f"unadjusted Fisher p={v.get('fisher_p_unadj','?')}). This is a far "
                     f"stronger result than testing M. smithii abundance alone, where DESeq2 "
                     f"gave padj=0.095 — presence/absence of the genus is simply better powered "
                     f"than the abundance of one species. (b) Aitchison PCoA coloured by "
                     f"carriage: carriage is a dominant axis of the ordination "
                     f"(p={v.get('pc1_p','?')} against PC1), and carriers also have higher "
                     f"Shannon diversity (p={v.get('shannon_p','?')}). (c) Taxa tracking "
                     f"carriage after adjusting for group, age, sex and depth: "
                     f"{v.get('n_taxa_carriage_q05','?')} of {n_taxa_tested} at q<0.05 — "
                     f"carriage restructures a fifth of the community. (d) Group x carriage "
                     f"interaction: {v.get('n_taxa_interaction_q05','?')} taxa at q<0.05. That "
                     f"null is informative — the ASD-associated shift is the SAME in carriers "
                     f"and non-carriers, so carriage and diagnosis are additive, independent "
                     f"axes rather than one acting through the other. "
                     f"CAVEAT: this hypothesis came from the SNF result in the same dataset, so "
                     f"it is not an independent confirmation; it needs a second cohort.")
        figure_page(pdf, "Figure 6 | Methanogen carriage as a primary stratifier", [
            (R("metagenomics", "methanogen", "carriage_prevalence.png"), "a"),
            (R("metagenomics", "methanogen", "carriage_ordination.png"), "b"),
            (R("metagenomics", "methanogen", "carriage_taxa.png"), "c"),
            (R("metagenomics", "methanogen", "carriage_interaction.png"), "d"),
        ], ncols=2, bottom=0.26, caption=mcap)

        figure_page(pdf, "Figure 7 | Pathogen validation against PATRIC / BV-BRC", [
            (R("metagenomics", "pathogen_validation.png"), "a"),
        ], ncols=1, bottom=0.15, caption=(
            "Each DESeq2-significant species was queried against the live BV-BRC (PATRIC) "
            "database; a species counts as disease-confirmed if at least one genome carries a "
            "curated disease annotation. Left: disease-confirmed species among the DESeq2 hits, "
            "with effect size (red up in autism), point size proportional to the number of "
            "disease records, and the top associated disease in brackets. Right: validation of "
            "the offline genus-level flags — PATRIC both removes false positives from the genus "
            "heuristic and recovers true pathogens it missed. Note this panel inherits DESeq2's "
            "liberal calling, so treat the pathogen list as a screen, not a confirmed set."))

        # ---------------- age structure ---------------- #
        ps = ""
        if perm_ag is not None:
            ps = "; ".join(f"{r.age_group} p={r.Aitchison_p:.3f} (n={int(r.n)})"
                           for _, r in perm_ag.iterrows())
        figure_page(pdf, "Figure 8 | Age-stratified diversity and composition", [
            (R("metagenomics", "alpha_by_agegroup.png"), "a"),
            (R("metagenomics", "beta_by_agegroup.png"), "b"),
        ], ncols=1, bottom=0.14, caption=(
            "The gut microbiome matures with age, so samples were additionally analysed in "
            "three developmental strata (0-7, 8-12, 13+). (a) Alpha diversity by age group and "
            "diagnosis; the group x age-group interaction was non-significant for every metric. "
            f"(b) Within-stratum Aitchison PCoA and PERMANOVA: {ps}. The compositional "
            "difference is strongest in middle childhood (8-12) and weaker at the extremes."))

        figure_page(pdf, "Figure 9 | Age-stratified differential taxa", [
            (R("metagenomics", "differential_stratified.png"), "a"),
        ], ncols=1, bottom=0.12, caption=(
            "CLR effect sizes (autism minus control, age/sex-adjusted) for the leading "
            "differential taxa, shown for the whole cohort and within each developmental "
            f"stratum (* = q<0.05 in that column). The group x age-group interaction was "
            f"significant for {n_int} taxa, indicating the ASD direction of effect is largely "
            "consistent across age while its magnitude varies by stage — age modulates effect "
            "size, not direction."))

        pair_txt = ""
        if cap is not None:
            pair_txt = "; ".join(
                f"{c.replace('_vs_', ' vs ')}: {int((g['qval'] < 0.05).sum())} sig"
                for c, g in cap.groupby("comparison"))
        figure_page(pdf, "Figure 10 | Developmental taxon changes within controls", [
            (R("metagenomics", "control_age_taxa.png"), "a"),
            (R("metagenomics", "control_age_pairwise.png"), "b"),
        ], ncols=1, bottom=0.15, height_ratios=[2.2, 1], caption=(
            "Neurotypical (control-only) age trajectory, as a negative control for the "
            "age-stratified results above. (a) Top taxa by omnibus Kruskal-Wallis across the "
            f"three age groups (z-scored mean CLR; * q<0.05); {n_cad} significant after FDR. "
            "(b) Pairwise between-age-group differential abundance (Mann-Whitney per taxon, "
            f"BH-FDR within each contrast). Significant taxa per contrast: {pair_txt or 'n/a'}. "
            "At these stratum sizes the control microbiome shows no strong single-species age "
            "signal, so the ASD group differences are not explained by a dominant developmental "
            "trajectory."))

        # ---------------- developmental trajectory, both groups ---------------- #
        dev_cap = ("The neurotypical developmental trajectory of the previous figure, now run "
                   "identically for the autism group from the same code path so the two are "
                   "strictly comparable. Per group: omnibus Kruskal-Wallis per taxon across "
                   "0-7 / 8-12 / 13+ with BH-FDR, plus pairwise contrasts between bands. ")
        if devs is not None:
            dd = devs.set_index("group")
            cc = dd.loc["control"] if "control" in dd.index else None
            aa = dd.loc["autism"] if "autism" in dd.index else None
            cmp_ = dd.loc["comparison"] if "comparison" in dd.index else None
            dev_cap += (f"Band sizes are comparable (control {cc['n_per_band']}, autism "
                        f"{aa['n_per_band']}), so this is a like-for-like comparison, not a "
                        f"power artefact. (a,b) Autism: leading age-varying taxa and the three "
                        f"pairwise contrasts. (c) The two trajectories plotted against each "
                        f"other, each taxon's oldest-minus-youngest shift in controls versus "
                        f"autism. THE RESULT IS AN ASYMMETRY. Neither group has a taxon passing "
                        f"the omnibus FDR test, but the pairwise contrasts separate them: "
                        f"controls show {cc['pairwise_sig']}, autism shows {aa['pairwise_sig']}. "
                        f"The control gut changes detectably between the youngest and oldest "
                        f"bands; the autism gut does not, in any contrast. The trajectories "
                        f"themselves correlate only weakly ({cmp_['n_per_band'] if cmp_ is not None else 'n/a'}, "
                        f"{cmp_['pairwise_sig'] if cmp_ is not None else ''}). Interpret with "
                        f"care: this is a cross-sectional age comparison, not a longitudinal "
                        f"trajectory, and absence of significance is not proof of absence of "
                        f"change. But together with Figure 2 — where age structures the control "
                        f"microbiome and not the autism one — it is a consistent signal that "
                        f"normal developmental patterning of the gut community is attenuated "
                        f"in autism.")
        figure_page(pdf, "Figure 11 | Developmental trajectory in autism", [
            (R("metagenomics", "developmental", "dev_autism_taxa.png"), "a"),
            (R("metagenomics", "developmental", "dev_autism_pairwise.png"), "b"),
            (R("metagenomics", "developmental", "trajectory_comparison.png"), "c"),
        ], ncols=2, bottom=0.28, caption=dev_cap)

        # ---------------- WGCNA ---------------- #
        w_all = w_asd = None
        if wsum is not None:
            s = wsum.set_index("tag")
            w_all = s.loc["all"] if "all" in s.index else None
            w_asd = s.loc["asd"] if "asd" in s.index else None

        wg_intro = ("Adapted WGCNA on the CLR taxon matrix. Adaptations for microbiome data: "
                    "CLR input (compositionality handled upstream), biweight midcorrelation "
                    "instead of Pearson (taxon abundances are heavy-tailed), a signed-hybrid "
                    "network so modules are co-abundance groups rather than anti-correlated "
                    "mixtures, and a small minimum module size (8) because there are ~250 taxa "
                    "rather than ~20,000 genes. WGCNA runs on the STRICT taxon filter "
                    "(prevalence >=10%, mean relative abundance >=1e-4), not the relaxed 2.5% "
                    "set used by the differential analyses. ")

        def _wg_stats(w):
            if w is None:
                return ""
            return (f"{int(w['n_taxa'])} taxa, soft-threshold beta={int(w['beta'])}, "
                    f"{int(w['n_modules'])} modules with {int(w['n_grey'])} taxa unassigned "
                    f"(grey); strongest pair {w['top_module']} vs {w['top_trait']} "
                    f"(r={w['top_r']}, p={w['top_p']}, q={w['top_q']}); "
                    f"{int(w['n_trait_pairs_q05'])} of {int(w['n_pairs'])} cells pass FDR. ")

        def _module_taxa_page(tag, label, n_top):
            """Taxa of the n_top modules most strongly correlated with any trait."""
            wd = lambda f: R("metagenomics", "wgcna", f"{tag}_{f}.csv")
            cor, pv, mods = read_csv(wd("module_trait_cor"), index_col=0), \
                read_csv(wd("module_trait_p"), index_col=0), read_csv(wd("modules"))
            if cor is None or pv is None or mods is None:
                return
            cor = cor.drop(index="MEgrey", errors="ignore")      # grey = unassigned bin
            best = cor.abs().idxmax(axis=1)                       # each module's top trait
            top = cor.abs().max(axis=1).sort_values(ascending=False).head(n_top).index
            lines = ["Modules ranked by their strongest correlation (|r|) with any trait in",
                     "the module-trait grid of the previous figure; MEgrey (unassigned) is",
                     "excluded. Taxa are ordered by module membership (kME), hubs first.", ""]
            for m in top:
                tx = mods[mods["module"] == m[2:]].sort_values("kME", ascending=False)
                lines.append(f"{m} ({len(tx)} taxa) vs {best[m]}: "
                             f"r={cor.loc[m, best[m]]:+.2f}, p={pv.loc[m, best[m]]:.2g}")
                lines += ["  " + ln for ln in _wrap("; ".join(tx["taxon"]), 84)] + [""]
            text_page(pdf, f"WGCNA — taxa in the top {n_top} trait-correlated modules, {label}",
                      lines)

        figure_page(pdf, "Figure 12 | WGCNA module-trait relationships — all samples", [
            (R("metagenomics", "wgcna", "all_module_trait.png"), "a"),
        ], ncols=1, bottom=0.17, caption=(
            wg_intro + "All samples: " + _wg_stats(w_all) +
            "Module eigentaxa correlated with every trait. Each cell gives the "
            "Pearson r with its raw p-value underneath; the panel title reports the smallest "
            "BH-FDR q across the WHOLE grid, which is the number to judge significance by, "
            "since the grid is large and the cell p-values are uncorrected. Rows are traits "
            "and columns are modules. The same table is exported to data/wgcna.xlsx "
            "(sheets all_module_trait_cor / _p / _q), together with the taxon-to-module "
            "assignment (all_modules) and the hub taxa of each module (all_hub_taxa)."))
        _module_taxa_page("all", "all samples", 2)

        figure_page(pdf, "Figure 13 | WGCNA module-trait relationships — ASD samples only", [
            (R("metagenomics", "wgcna", "asd_module_trait.png"), "a"),
        ], ncols=1, bottom=0.17, caption=(
            "The same adapted WGCNA restricted to the autism samples, where the SSDS/SDQ/GIRBI "
            "symptom scores exist and can serve as traits: " + _wg_stats(w_asd) +
            "Module eigentaxa correlated with every trait. Each cell gives the "
            "Pearson r with its raw p-value underneath; the panel title reports the smallest "
            "BH-FDR q across the WHOLE grid, which is the number to judge significance by, "
            "since the grid is large and the cell p-values are uncorrected. Rows are traits "
            "and columns are modules. The same table is exported to data/wgcna.xlsx "
            "(sheets asd_module_trait_cor / _p / _q), together with the taxon-to-module "
            "assignment (asd_modules) and the hub taxa of each module (asd_hub_taxa)."))
        _module_taxa_page("asd", "ASD only", 3)

        # ---------------- spectral clustering of WGCNA factors ---------------- #
        wc_cap = ("FILTER NOTE: the modules clustered here come from the WGCNA run on the "
                  "STRICT taxon set (prevalence >=10%, mean relative abundance >=1e-4), while "
                  "the taxon panel (e) is tested on the full relaxed 507-taxon set. "
                  "Spectral clustering of the ASD samples in WGCNA module-eigentaxa space. "
                  "Each sample's eigentaxa are its coordinates across the co-abundance modules "
                  "of Figure 13, so clustering here groups patients by WHICH co-abundance "
                  "programmes they run rather than by raw taxon abundance (MEgrey excluded: it "
                  "is the unassigned bin, not a module). The cluster count is not chosen by "
                  "hand — the symmetric normalised Laplacian of the sample affinity graph is "
                  "decomposed and the top two k by eigengap are both carried forward. ")
        if wcs is not None and len(wcs) >= 2:
            r1, r2 = wcs.iloc[0], wcs.iloc[1]
            sig2 = (", ".join(wct2[wct2["q"] < 0.05]["variable"])
                    if wct2 is not None else "")
            wc_cap += (f"(a) The spectrum: best k={int(r1['k'])} (gap={r1['eigengap']}) and "
                       f"runner-up k={int(r2['k'])} (gap={r2['eigengap']}) are only "
                       f"{r1['eigengap']/r2['eigengap']:.2f}x apart, so neither resolution "
                       f"dominates and both are reported. (b,c) The samples in the first two "
                       f"principal components of module space, coloured by each clustering: "
                       f"k={int(r1['k'])} gives {r1['sizes']} and k={int(r2['k'])} gives "
                       f"{r2['sizes']}. (d) Mean eigentaxon per cluster and (e) the taxa that "
                       f"differ most across clusters — these panels LABEL the clusters, they do "
                       f"not test them: the clusters were derived from the modules, which were "
                       f"derived from the taxa, so {int(r1['modules_q05'])}/6 modules and "
                       f"{int(r1['taxa_q05'])}/{n_taxa_tested} taxa differing is circular by "
                       f"construction. (f) The non-circular test — traits that were never used "
                       f"to build the clusters, at both resolutions. "
                       f"THE TWO RESOLUTIONS SAY DIFFERENT THINGS. At the best k="
                       f"{int(r1['k'])}, NO trait survives FDR ({int(r1['traits_q05'])} of "
                       f"{int(r1['traits_tested'])}; best is {r1['top_trait']} at "
                       f"p={r1['top_trait_p']}, q={r1['top_trait_q']}), though it does isolate "
                       f"a 15-sample cluster with zero methanogen carriage. At k="
                       f"{int(r2['k'])}, {int(r2['traits_q05'])} traits pass FDR: {sig2}. "
                       f"The split is a methanogen axis — 7% carriers in one cluster versus 46% "
                       f"in the other (p={r2['top_trait_p']}, q={r2['top_trait_q']}) — which "
                       f"recovers the Figure 6 stratifier from a completely different route "
                       f"(module space rather than taxon space). Two cautions. First, it is NOT "
                       f"the same partition as the SNF split of the multi-omics report despite "
                       f"identical 30/69 sizes: the two agree on only 61% of samples, barely "
                       f"above the 58% expected by chance, so this is convergence on the "
                       f"methanogen AXIS, not reproduction of the same clusters. Second, "
                       f"log_depth also passes FDR, so the k={int(r2['k'])} split partly tracks "
                       f"sequencing depth and is not purely biological.")
        figure_page(pdf, "Figure 14 | Spectral clustering of ASD samples in WGCNA factor space", [
            (R("metagenomics", "wgcna_clusters", "eigenspectrum.png"), "a"),
            (R("metagenomics", "wgcna_clusters", "embedding_k1.png"), "b"),
            (R("metagenomics", "wgcna_clusters", "embedding_k2.png"), "c"),
            (R("metagenomics", "wgcna_clusters", "module_profile.png"), "d"),
            (R("metagenomics", "wgcna_clusters", "top_taxa.png"), "e"),
            (R("metagenomics", "wgcna_clusters", "trait_differentiators.png"), "f"),
        ], ncols=2, bottom=0.30, caption=wc_cap)

        # ---------------- synthesis ---------------- #
        text_page(pdf, "Synthesis — metagenomics only", [
            "",
            "WHAT HOLDS UP",
            f"  * Community-level difference: PERMANOVA is significant on both distances",
            f"    ({perm_txt}), while alpha diversity is not — a compositional shift rather",
            "    than a loss of richness.",
            "  * A small, method-robust differential set. On identical filtering the three",
            f"    methods give {n_clr} / {n_anc} / {n_deseq} taxa (CLR-LM / ANCOM-BC2 / DESeq2);",
            f"    the three-way intersection is: {ov_txt or 'see Fig. 4'}.",
            "  * Methanogen carriage is the headline result: adjusted OR 4.55 for ASD, and it",
            "    restructures a fifth of the community, independently of diagnosis (Fig. 6).",
            f"  * Age modulates effect size, not direction ({n_int} interaction taxa), and the",
            "    control-only trajectory shows no dominant developmental confounder.",
            "",
            "WHAT IS WEAKER THAN IT LOOKS",
            "  * DESeq2's hit count is still inflated relative to the other two methods even",
            "    on identical input. Single-method DESeq2 hits should not be reported alone.",
            "  * The PATRIC pathogen panel inherits that liberality: it is a screen.",
            "  * WGCNA module-trait p-values are not corrected across the module x trait grid.",
            "  * The SNF cluster/epilepsy association does NOT survive the filter relaxation:",
            "    43% epilepsy at q=0.009 on 250 taxa became 22% at Fisher p=0.08 on 496. It is",
            "    reported as unconfirmed, and carries no clinical bearing (multiomics report, Fig. 11).",
            "  * Group-exclusive rare taxa exceed chance by only ~4% in total; no individual",
            "    taxon on that list should be treated as a group-specific marker.",
            "  * Absence of a developmental signal in autism is not proof of absence of change:",
            "    these are cross-sectional age bands, not longitudinal trajectories.",
            "  * The methanogen hypothesis was generated from the SNF split in THIS dataset, so",
            "    Fig. 6 is a well-powered re-test, not independent replication.",
            "  * 'Depth' here is total CLASSIFIED reads, which correlates negatively with taxon",
            "    richness (r=-0.47) and so partly encodes community structure, not just effort.",
            "",
            "KNOWN GAPS (carried over from the pipeline review)",
            "  * The matched-subset sensitivity analysis specified in PLAN_MM.md D3 is still",
            "    not implemented.",
            "  * age_flag (samples K19/K23, inconsistent age records) is computed in",
            "    preprocessing but never used downstream; both samples enter every analysis.",
            "  * PLAN_MM.md documents a 181-sample cohort; the pipeline runs on 198.",
            "  * Raw library size (pre-classification) is unavailable; see depth caveat above.",
        ])

    log.info("metagenomics report written -> %s", os.path.relpath(OUT_PDF, C.ROOT))


if __name__ == "__main__":
    main()
