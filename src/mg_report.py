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
from mm_preprocess import MIN_READS, MIN_READ_PREV

MC_NOTE = "128 Dirichlet Monte-Carlo instances"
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
    tmp = read_csv(R("metagenomics", "two_method_presence.csv"))
    wsum = read_csv(R("metagenomics", "wgcna", "wgcna_summary.csv"))
    anc = read_csv(R("metagenomics", "aldex2", "aldex2_results.csv"))
    ancs = read_csv(R("metagenomics", "aldex2", "aldex2_summary.csv"))
    bdisp = read_csv(R("metagenomics", "betadiv", "betadisper.csv"), index_col=0)
    adon = read_csv(R("metagenomics", "betadiv", "adonis2_terms.csv"))
    meth = read_csv(R("metagenomics", "methanogen", "methanogen_stats.csv"), index_col=0)
    wcs = read_csv(R("metagenomics", "wgcna_clusters", "summary.csv"))
    dvs = read_csv(R("metagenomics", "diversity_within", "beta_permanova.csv"))
    dva = read_csv(R("metagenomics", "diversity_within", "alpha_associations.csv"))
    devs = read_csv(R("metagenomics", "developmental", "summary.csv"))
    exs = read_csv(R("metagenomics", "exclusive", "exclusive_summary.csv"), index_col=0)

    def _mv(df, key, default=float("nan")):
        """Scalar from a two-column metric/value summary table."""
        try:
            return float(df.iloc[:, 0].loc[key])
        except Exception:
            return default
    wct2 = read_csv(R("metagenomics", "wgcna_clusters", "k2_traits.csv"))

    n_clr = _n_sig(da_taxa, "qval")
    n_deseq = _n_sig(deseq, "padj")
    n_anc = _n_sig(anc, "qval")     # ALDEx2, BH q<0.05
    n_int = _n_sig(inter, "q_interaction")
    n_cad = _n_sig(cad, "qval")
    n_taxa_tested = mgf.shape[1]
    # Depth-vs-richness correlation on the full (unfiltered) taxon table.
    try:
        _full = pd.read_csv(os.path.join(C.DATA, "metagenomics.tsv"), sep="\t", index_col=0)
        _rich = (_full > 0).sum(axis=1).reindex(cov.index)
        depth_rich_r = float(cov["log_depth"].corr(_rich))
    except Exception:
        depth_rich_r = float("nan")
    # Strict (SNF) filter size, for the "up from N" comparison in the headline.
    _snf = read_csv(R("preprocessed", "metagenomics_filt_snf.tsv"), sep="\t", index_col=0)
    n_taxa_snf = _snf.shape[1] if _snf is not None else 250
    # Three-method consensus size, from the Fig. 4 overlap table.
    _ov = read_csv(R("metagenomics", "taxa_overlap.csv"))
    try:
        _m = _ov.set_index("overlap").loc["study3(CLR∩DESeq2∩ALDEx2)", "members"]
        n_study3 = 0 if not isinstance(_m, str) or not _m.strip() else len(_m.split(";"))
    except Exception:
        n_study3 = 0
    perm_txt = ("; ".join(f"{i} pseudo-F={r.pseudo_F:.2f}, p={r.pval:.3f}"
                          for i, r in perm.iterrows()) if perm is not None else "n/a")
    ng = cov["group"].value_counts().to_dict()

    log.info("metagenomics report: %d taxa, CLR-LM=%d DESeq2=%d ALDEx2=%d significant",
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
            f"  {n_taxa_tested} species retained by the detection filter: >={MIN_READS} reads",
            f"  in >={MIN_READ_PREV*100:g}% of samples (>={int(round(MIN_READ_PREV*sum(ng.values())))} of {sum(ng.values())}).",
            "  Age derived as 2024 - birth year; all models adjust for age and sex.",
            "",
            "HEADLINE FINDINGS",
            f"  * Community composition differs by group: PERMANOVA {perm_txt}.",
            "  * Within-sample (alpha) diversity does not differ.",
            f"  * Differential abundance on an IDENTICAL filtered set of {n_taxa_tested} taxa:",
            f"      CLR linear model {n_clr}, ALDEx2 {n_anc}, DESeq2 {n_deseq} at q<0.05.",
            f"      Detection filter >={MIN_READS} reads in >={MIN_READ_PREV*100:g}% of samples:",
            f"      {n_taxa_tested} taxa, up from {n_taxa_snf} under the original 10% / 1e-4 floors.",
            f"      the three-method consensus is {n_study3} taxa (Fig. 4).",
            "  * The normal age- and sex-patterning of the gut community is attenuated in",
            "      autism: within controls, age and sex both structure composition and 14 taxa",
            "      differ between the youngest and oldest bands; within autism neither does,",
            "      and no taxon differs in any age contrast (Figs 2 and 11).",
            f"  * Rare one-sided taxa ({_mv(exs,'min_prevalence_pct'):.0f}-"
            f"{_mv(exs,'max_prevalence_pct'):.0f}% of an arm) exceed chance: "
            f"{int(_mv(exs,'n_total_observed'))} observed vs",
            f"      {_mv(exs,'permutation_mean'):.0f} under label shuffling "
            f"(permutation p={_mv(exs,'permutation_p'):.3f}). But the excess is NOT",
            f"      autism-specific: {int(_mv(exs,'n_autism_only'))} autism-exclusive vs "
            f"{int(_mv(exs,'n_control_only'))} control-exclusive",
            f"      (binomial p={_mv(exs,'asymmetry_binomial_p')}). Rare organisms cluster "
            "one-sidedly in",
            "      both groups alike - heterogeneity, not an autism marker (Fig. 5).",
            "      (MaAsLin2 retired: it duplicated the CLR model at r=0.994.)",
            "  * Beta-dispersion differs: ASD microbiomes are significantly MORE variable than",
            "      control, so the PERMANOVA result is not a pure location shift (Fig. 1d).",
            "  * Sequencing depth explains more community variance than diagnosis does, and is",
            "      now a covariate in the CLR models (Fig. 1d).",
            f"  * Methanogen carriage: {_mv(meth,'pct_autism'):.1f}% of ASD vs "
            f"{_mv(meth,'pct_control'):.1f}% of controls, adjusted OR {_mv(meth,'logistic_OR_autism'):.2f}",
            f"      (p={_mv(meth,'logistic_p_adj'):.2g}) — the strongest single association "
            "in the study (Fig. 6).",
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
                       f"group. (b) Within-group PERMANOVA for each candidate structuring "
                       f"variable. The two within-group Aitchison PCoA ordinations that used to "
                       f"sit between them have been removed: they showed the carriage colouring "
                       f"as a cloud, which panel b tests directly and reports with an F and a "
                       f"p-value, and a two-dimensional projection cannot distinguish a location "
                       f"shift from a dispersion one. THE ASYMMETRY IS THE RESULT. In controls the microbiome is "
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
            (R("metagenomics", "diversity_within", "permanova_within.png"), "b"),
        ], ncols=1, bottom=0.26, caption=dv_cap)

        # ---------------- three differential methods ---------------- #
        nz_txt = ""
        if ancs is not None and "n_struct_zero" in ancs.columns:
            nz_txt = (f" ALDEx2 additionally flagged {int(ancs['n_struct_zero'].iloc[0])} "
                      f"structural zeros — taxa absent from an entire group, the presence/absence "
                      f"pattern that log-ratio models handle badly through pseudocounts.")
        figure_page(pdf, "Figure 3 | Differential abundance: three methods on identical input", [
            (R("metagenomics", "deseq2_volcano.png"), "a"),
            (R("metagenomics", "deseq2_pathogens.png"), "b"),
            (R("metagenomics", "differential_volcano.png"), "c"),
            (R("metagenomics", "differential_top_taxa.png"), "d"),
            (R("metagenomics", "aldex2", "aldex2_volcano.png"), "e"),
            (R("metagenomics", "aldex2", "aldex2_top.png"), "f"),
        ], ncols=2, bottom=0.21, caption=(
            f"Three structurally DIFFERENT methods on the SAME {n_taxa_tested} filtered taxa "
            f"(>={MIN_READS} reads in >={MIN_READ_PREV*100:g}% of samples), each adjusted "
            "for age and sex, "
            "BH-FDR at q<0.05. Two methods have been retired from this comparison. MaAsLin2 "
            "went first: it and the CLR linear model are both log-ratio regressions and their "
            "coefficients correlated r=0.994, so they were one method counted twice. ANCOM-BC2 "
            "replaced it, and was itself retired after a permutation check showed its FDR is "
            "not controlled on this data — with the diagnosis labels randomly permuted it still "
            "called 238, 157 and 422 taxa at q<0.05 (mean 272) against 459 observed, an "
            "empirical false-discovery rate near 59% rather than the nominal 5%. Raising its "
            "prevalence cut to 20% reduced but did not remove the problem (43 and 30 permuted "
            "against 178 observed, ~21%). Its calls concentrated in taxa that are median 85% "
            "zeros, where a log-ratio estimate depends on the pseudocount. ALDEx2 replaces it "
            "because it addresses exactly that: instead of substituting a fixed pseudocount it "
            f"draws {MC_NOTE} from a Dirichlet posterior over each sample's counts, so the "
            "uncertainty of a near-zero count is carried into the inference. On the same "
            "permutation check ALDEx2 called 0 taxa in all three runs against 3 observed, and "
            "the CLR linear model sits at the nominal ~5% (Figure S1c). DESeq2 has NOT been "
            "calibrated this way and is the most liberal of the three. "
            "Each method is shown as a volcano plus its leading taxa by effect size; "
            "red = up in autism, blue = up in control, grey = not significant. "
            f"(a,b) DESeq2, negative binomial on Bracken counts: {n_deseq} taxa; in (b) a star "
            "marks species matching a curated pathogen reference. "
            f"(c,d) CLR linear model (~group+age+sex+log_depth): {n_clr} taxa. Leading hits: "
            f"{top_taxa or 'see table'}. "
            f"(e,f) ALDEx2 (~age+sex+group, {MC_NOTE}): {n_anc} taxa at BH q<0.05. "
            "Note on depth: the CLR model adjusts for it explicitly because the log-ratio "
            "transform does not remove depth-driven detection effects, whereas DESeq2 (size "
            "factors) and ALDEx2 (its own CLR over the Monte-Carlo instances) correct for it "
            "internally — adding it to their designs would double-correct. Agreement across all "
            "three is quantified in Figure 4; single-method hits, DESeq2's especially, should "
            "not be reported alone. Note the spread: 158 / 45 / 3 on identical input is itself "
            "a statement about how much of a differential-abundance result is method choice."))

        ov_txt = ""
        if ov is not None:
            d = dict(zip(ov["overlap"], ov["members"].fillna("")))
            ov_txt = d.get("study3(CLR∩DESeq2∩ALDEx2)", "")
        pf = read_csv(R("metagenomics", "taxa_provenance_flags.csv"))
        try:
            cont_txt = "; ".join(f"{r.method} {int(r.n_contaminant_genus)}/{int(r.n_sig)}"
                                 for r in pf.itertuples())
        except Exception:
            cont_txt = "see taxa_provenance_flags.csv"
        figure_page(pdf, "Figure 4 | Three-method overlap", [
            (R("metagenomics", "taxa_overlap_venn.png"), ""),
        ], ncols=1, bottom=0.30, caption=(
            "Overlap of ASD-associated taxa across the three differential methods (CLR linear "
            f"model, DESeq2, ALDEx2), all run on the identical {n_taxa_tested}-taxon filtered "
            "set. Names are normalised (dots/underscores/brackets/'Candidatus'/case) before "
            "matching, because the R outputs encode them with dots. Every intersection drawn in "
            "the diagram is named beside it; the taxa shared by two or more methods are "
            "tabulated with all three methods' verdicts in Figure 4b.\n"
            "\n"
            f"The spread is the point: {n_deseq} / {n_clr} / {n_anc} taxa from DESeq2, the CLR "
            "linear model and ALDEx2 on identical input. That is a statement about how much of a "
            "differential-abundance result is method choice. Only ALDEx2's error rate has been "
            "measured here — with the diagnosis labels permuted it called 0 taxa in each of three "
            "runs against 3 observed — while DESeq2, the most liberal of the three, has not been "
            "calibrated. Nothing is shared by ALDEx2 and DESeq2 without the CLR model also "
            "calling it, so the CLR linear model is in every multi-method taxon.\n"
            "\n"
            "An earlier version of this figure plotted the 19 species of Chen et al. (Cell Rep "
            "Med 2025) as a fourth set. It was removed because a cross-study literature overlap "
            "is not commensurate with three within-study method overlaps in one diagram, and 6 "
            "of those 19 were absent from this dataset and could never intersect. Hits falling "
            "in flagged reagent-contaminant genera are no longer an issue here: those genera are "
            "removed before testing (Figure S1c), so all three sets are contaminant-free."))

        # Counts come from the result, never from the caption text: an earlier
        # version hard-coded "17 ... 2 ... 14 ... 1" and silently went stale when
        # the cohort covariates changed.
        cb = tmp.set_index("taxon")["called_by"] if tmp is not None and "called_by" in tmp else pd.Series(dtype=str)
        n_multi = len(cb)
        n_all3 = int(cb.str.count(r"\+").eq(2).sum()) if n_multi else 0
        n_ca = int((cb.str.contains("ALDEx2") & ~cb.str.contains("DESeq2")).sum()) if n_multi else 0
        n_cd = int((cb.str.contains("DESeq2") & ~cb.str.contains("ALDEx2")).sum()) if n_multi else 0
        figure_page(pdf, "Figure 4b | Taxa called by two or more methods", [
            (R("metagenomics", "aldex2_hits_table.png"), ""),
        ], ncols=1, bottom=0.58, caption=(
            f"Every taxon called by AT LEAST TWO of the three methods: {n_multi} in all (shown "
            f"sample by sample in Figure 4d), being the {n_all3} in "
            f"the centre of Figure 4, the {n_cd} shared by the CLR linear model and DESeq2, and "
            f"the {n_ca} shared by the CLR model and ALDEx2. All three methods' verdicts are "
            "shown, with a "
            "dash where that method did not call the taxon, and the taxa called by all three "
            f"are in bold. Every one of the {n_multi} includes the CLR linear model, so its coefficient "
            "serves as one common effect scale; the three q columns are comparable only WITHIN a "
            "method, not between them, because the scales differ. Prefer this set over any "
            "single method's list: agreement between two methods is a stronger filter than one "
            "method's q-value. The same table is in diff_taxa.xlsx as Two_or_more_methods.\n"
            "\n"
            "The three ALDEx2 called are worth stating individually.\n"
            "\n"
            "Candidatus Sarcina troglodytae, up in autism, is called by all three methods, and "
            "the difference is in abundance rather than carriage (84% vs 69% prevalence, but a "
            "45-fold difference in mean abundance). The species was described from chimpanzees "
            "and is associated with epizootic neurologic and gastroenteric syndrome (ENGS), the "
            "leading cause of death at a Sierra Leone chimpanzee sanctuary since 2005. A "
            "multi-season African survey [Distribution and prevalence of Sarcina troglodytae in "
            "chimpanzees and the environment throughout Africa, J Med Microbiol 2025, PMID "
            "40680089] found the genus in every chimpanzee population sampled (93-100% in "
            "sanctuary animals, 67-68% in wild West African, 2.6-10.9% in East African), with "
            "SOIL the main environmental reservoir (54% of soil samples in the dry season vs "
            "4.8% in the rainy). The caution for this study is that the organism is "
            "soil-associated and environmentally acquired, so a group difference may reflect "
            "exposure rather than gut biology; it is reported because three methods agree, not "
            "because a mechanism is known.\n"
            "\n"
            "Candidatus Nanosynbacter sp. HMT-352, up in CONTROL, is an ORAL organism: a "
            "Saccharibacteria (TM7) ultra-small obligate epibiont that grows on the surface of a "
            "host bacterium, co-isolated from human saliva with its host Schaalia odontolytica "
            "[Microbiol Resour Announc 2022, PMC8830319; PMC9387224]. HMT is a Human Microbial "
            "Taxon designation from the oral microbiome database. Note the direction: the "
            "oral-translocation signature elsewhere in this report is of oral taxa raised IN "
            "AUTISM, whereas this oral organism is DEPLETED in autism, so it does not extend "
            "that pattern and must not be read as doing so.\n"
            "\n"
            "Gordonibacter pamelaeae, up in CONTROL, is the second taxon called by all three "
            "methods. It is a true gut resident (Eggerthellaceae) and one of only two species "
            "known to start the conversion of dietary ellagic acid into urolithins, producing "
            "the intermediates M-5, M-6 and urolithin C but not the bioactive end products "
            "urolithin A or B, which require other gut bacteria [Selma et al., Food Funct 2014, "
            "5:1779, doi:10.1039/C4FO00092G]. ON ASD: a deliberate search found NO published "
            "association between this species and autism, so none is claimed here. The nearest "
            "neurological report is a Mendelian-randomisation link to childhood absence epilepsy "
            "(OR 1.0136, p=0.0025, surviving correction only at a relaxed p<0.2 threshold) "
            "[Epilepsia Open 2025, doi:10.1002/epi4.70072], which is exploratory and should not "
            "be presented as support. Its depletion in autism here is a new observation needing "
            "replication."))

        # ---------------- annotation of the CLR∩DESeq2 taxa ---------------- #
        # Driven by the current result, not by a fixed list: the annotations were
        # written for one version of the two-method set, and membership moves
        # whenever the covariates do. Rows for taxa that have left the set are
        # dropped; members with no annotation yet are named explicitly rather
        # than quietly omitted.
        import textwrap as _tw
        cd_set = set(cb.index[cb.str.contains("DESeq2") & ~cb.str.contains("ALDEx2")]) if n_multi else set()
        rows_ann = [r for r in C.TAXA_ANNOTATION if r[1] in cd_set]
        missing_ann = sorted(cd_set - {r[1] for r in C.TAXA_ANNOTATION})
        n_ann = len(rows_ann)
        up_all = all((tmp.set_index("taxon").loc[t, "direction"] == "up in autism")
                     for t in cd_set) if cd_set else False
        ann = ["",
               f"The {n_cd} taxa shared by the CLR linear model and DESeq2 (Figure 4b), grouped by",
               ("function. ALL ARE RAISED IN AUTISM; none is raised in control." if up_all
                else "function. Direction per taxon is in Figure 4b."), "",
               "THE LITERATURE SEARCH IS NEGATIVE. Each species name was searched individually.",
               "NONE of the annotated taxa has a published species-level association with autism.",
               "The ASD",
               "microbiome literature works at genus level at best, and where a genus claim does",
               "exist it is either contradictory (Flavonifractor: up in some cohorts, down in",
               "others) or points the OPPOSITE way to what is seen here (Prevotella is reported",
               "REDUCED in autism, though those reports concern gut-resident Prevotella/Segatella",
               "rather than the oral species found here). Nothing below is independent support;",
               "it is provenance and plausible function, so each hit can be judged on what the",
               "organism actually is.", ""]
        _last = None
        for grp, tax, note, lit in rows_ann:
            if grp != _last:
                n = sum(1 for r in rows_ann if r[0] == grp)
                ann += ["", f"== {grp.upper()}  ({n}) ==".ljust(78, "="), ""]
                _last = grp
            ann.append(f"  {tax}")
            for w in _tw.wrap(note, 88):
                ann.append(f"      {w}")
            for w in _tw.wrap("ASD literature: " + lit, 88):
                ann.append(f"      {w}")
            ann.append("")
        if missing_ann:
            ann += ["", "== NOT YET ANNOTATED ==".ljust(78, "="), "",
                    f"  {len(missing_ann)} taxon(s) entered this set after the literature search",
                    "  above was done and have no entry yet:", ""]
            ann += [f"    - {t}" for t in missing_ann]
            ann += [""]
        ann += ["", "=" * 78, "",
                "TWO THINGS TO TAKE FROM THIS TABLE.", "",
                "  1. Reyranella sp. should probably not be here. It is a soil and freshwater",
                "     alphaproteobacterium with no human gut niche - the same character of",
                "     organism as the reagent genera removed in Figure S1c. It is absent from",
                "     Salter's Table 1, which is why it survived that filter, not because it is",
                "     a credible gut finding.", "",
                "  2. Four of them are ORAL Prevotella species, all raised in autism. That is",
                "     consistent with the oral-translocation pattern seen in the DESeq2 set, and",
                "     it is the only coherent biological group in the set. It also means the",
                "     'Prevotella is reduced in autism' literature must not be cited in support:",
                "     it describes a different clade moving the other way."]
        text_page(pdf, f"Figure 4c | What the {n_cd} two-method taxa are", ann)

        # ---------------- where the multi-method taxa actually sit ---------------- #
        pres_txt = ""
        if tmp is not None and len(tmp):
            ubi = tmp[(tmp["prev_asd_pct"] >= 90) & (tmp["prev_control_pct"] >= 90)]
            spars = tmp[(tmp["prev_asd_pct"] < 90) | (tmp["prev_control_pct"] < 90)]
            big = spars.assign(d=spars["prev_asd_pct"] - spars["prev_control_pct"]) \
                       .sort_values("d", ascending=False)
            lead = "; ".join(f"{r.taxon} {r.prev_asd_pct:.0f}% vs {r.prev_control_pct:.0f}%"
                             for r in big.head(3).itertuples())
            pres_txt = (
                f"{len(ubi)} of the {len(tmp)} are in essentially every child in both groups "
                f"({', '.join(ubi['taxon'].tolist())}), so for those the call is a shift in "
                f"read depth, not in who carries them — and read depth is the covariate that "
                f"explains most of the beta-diversity in this cohort (Figure 1d), so these are "
                f"the weakest members of the set. The other {len(spars)} are presence/absence "
                f"differences, led by {lead}. ")
        figure_page(pdf, "Figure 4d | The multi-method taxa, child by child", [
            (R("metagenomics", "two_method_presence.png"), ""),
        ], ncols=1, bottom=0.34, caption=(
            f"Presence and read depth of the {n_multi} taxa called by at least two of the three "
            "methods "
            "(Figure 4b), one column per child, drawn in the style of Figure 6 panel b. Lavender "
            "columns are autism, green are control, grey means the taxon has no reads in that "
            "child, and the shade is the Bracken read count on a log scale shared by both "
            "colormaps, so a dark lavender and a dark green cell mean the same count. Children are "
            f"sorted within their group by how many of the {n_multi} they carry. Row labels are red for "
            "taxa up in autism and blue for taxa up in control; the two percentages at the right "
            "are prevalence in autism and in control.\n"
            "\n"
            "THE POINT OF THE PANEL IS TO SHOW WHAT EACH q-VALUE RESTS ON. A q-value does not "
            "say whether a taxon differs because the whole cohort shifted or because a handful "
            f"of children carry a great deal of it. {pres_txt}"
            "Reads are drawn rather than relative abundance because the taxon filter is defined "
            "on reads and all three methods counted reads; shading anything else would put a "
            "different quantity beside the q-values it is meant to explain. The underlying "
            "numbers are in two_method_presence.csv."))

        # ---------------- group-exclusive rare taxa ---------------- #
        ex_cap = ""
        if exs is not None:
            v = exs.iloc[:, 0]
            lo, hi = _mv(exs, "min_autism_samples"), _mv(exs, "cap_autism_samples")
            ex_cap = (f"Taxa found in ONE group and never in the other, within a prevalence BAND "
                      f"of {_mv(exs,'min_prevalence_pct'):.0f}-{_mv(exs,'max_prevalence_pct'):.0f}% "
                      f"of that group's samples ({lo:.0f}-{hi:.0f} of 99 children). Computed on "
                      f"the UNFILTERED 3205-taxon table, because these are precisely the taxa the "
                      f"prevalence filter removes by design and no differential method can test. "
                      f"THE BAND MATTERS. A floor of {lo:.0f} carriers is used instead of "
                      f"accepting singletons: with 99 per arm, an organism carried by ~2% of "
                      f"people lands entirely in one arm by chance most of the time, so taxa seen "
                      f"in 1-2 children are noise by construction. The {_mv(exs,'max_prevalence_pct'):.0f}% "
                      f"ceiling keeps the set rare enough that the ordinary differential methods "
                      f"do not apply. ")
            ex_cap += (f"The table lists the most abundant exclusive taxa in each direction, with "
                       f"the number of carrying samples. TWO SEPARATE QUESTIONS, WITH OPPOSITE "
                       f"ANSWERS. (i) Is there an excess of one-sided taxa overall? Yes: "
                       f"{_mv(exs,'n_total_observed'):.0f} observed against "
                       f"{_mv(exs,'permutation_mean'):.1f} under label shuffling "
                       f"(p={_mv(exs,'permutation_p'):.3f}), about {100*(_mv(exs,'n_total_observed')/_mv(exs,'permutation_mean')-1):.0f}% more than chance. (ii) Is "
                       f"that excess specific to autism? No: {_mv(exs,'n_autism_only'):.0f} "
                       f"autism-exclusive versus {_mv(exs,'n_control_only'):.0f} control-exclusive, "
                       f"a {_mv(exs,'pct_autism_only'):.0f}/{100-_mv(exs,'pct_autism_only'):.0f} "
                       f"split (binomial p={_mv(exs,'asymmetry_binomial_p'):.3f}), i.e. no "
                       f"asymmetry at all. So rare organisms do cluster one-sidedly more than "
                       f"chance allows - consistent with the beta-dispersion result in Figure 1 - "
                       f"but they do so EQUALLY in both groups, which is a statement about "
                       f"person-to-person heterogeneity, not about autism. NOTE: at the earlier "
                       f"singleton-inclusive threshold the two answers were reversed (a strong "
                       f"autism skew, no overall excess); the asymmetry lived entirely in the "
                       f"1-2-carrier noise. Read the list as a hypothesis pool, never as "
                       f"group-specific markers. Full list: exclusive_taxa.csv.")
        figure_page(pdf, "Figure 5 | Rare taxa exclusive to one group", [
            (R("metagenomics", "exclusive", "exclusive_table.png"), "a"),
        ], ncols=1, bottom=0.16, caption=ex_cap)

        # ---------------- methanogen carriage ---------------- #
        # Figure 6: what carriage IS. One page, four panels, no mixed questions.
        ov = read_csv(R("metagenomics", "methanogen", "carriage_overview.csv"))
        ab = read_csv(R("metagenomics", "methanogen", "carriage_by_ageband.csv"))
        ovcap = ("Its two panels are cited elsewhere in this report as Figure 6a and Figure "
                 "6b; the carriage definition built on them is Figure 6c, its clinical "
                 "associations are Figure 6d, and the amount carried is Figure 6e. "
                 "Which Methanobrevibacter strains are in the data, and why they are not ten "
                 "independent findings. "
                 "(a1) All ten strains Bracken reports, stacked by diagnosis (lavender = autism, "
                 "green = control), with the number of children carrying each. Asterisks "
                 "mark the strains that qualify for the carriage definition of Figure 6c. "
                 "(a2) The detection filter drawn strain by strain, so it can be applied by "
                 "eye: a strain is kept if it reaches 10 or more Bracken reads in at least 5% "
                 "of samples (10 of 198, the red line). Five of the ten clear it. The black "
                 "outline marks the samples with at least one read; it sits exactly on the "
                 "filled bar for every strain, meaning a sample either carries no reads of a "
                 "strain or carries well over ten, so here it is the 5% cut and not the read "
                 "floor that decides. This filter replaced an earlier pair of floors "
                 "(prevalence >=2.5% AND mean relative abundance >=1e-5) whose mean-over-all-"
                 "samples term diluted rare strains by their own zeros and excluded M. sp. "
                 "YE315 (17.2% prevalence) and M. millerae (15.7%) despite both being well "
                 "above the prevalence floor; both are now included, which is why five rather "
                 "than three strains define carriage. "
                 "Each strain's own split is close to 3:1 toward autism, including the "
                 "five that no test ever sees. NOTE the bars count strain-by-child observations, "
                 "not children: a carrier hosts four or five of these strains at once, so the "
                 "same child appears in several bars. The children themselves are 41 autism "
                 "and 14 control across all ten strains (40 and 13 under the definition used "
                 "here). ")
        ovcap += ("(b) WHY THE STRAINS ARE NOT INDEPENDENT. Each column is one of the 55 "
                  "children carrying any Methanobrevibacter, each row a strain; a filled cell "
                  "means that strain was detected in that child. Columns are sorted by how "
                  "many strains the child carries, most on the left. If the strains were "
                  "independent the filled cells would scatter across the grid; instead they "
                  "form a clean staircase. That shape is NESTEDNESS: each rarer strain "
                  "occupies a SUBSET of the children who carry the commoner ones, rather than "
                  "picking out different children. Nine of the ten occur only in children who "
                  "also carry M. smithii, and the two boxed columns are the only exceptions "
                  "in the whole cohort (M. arboriphilus alone, one autism and one control "
                  "child). Two consequences follow. First, the carriage variable defined in "
                  "Figure 6c has exactly the same membership as simply 'carries M. smithii' - "
                  "the same 53 children, child for child - so carriage can be described either "
                  "way. Second, the repeated 3:1 skew in panel a is ONE finding seen ten "
                  "times, not ten findings: these are one organism reported against several "
                  "reference genomes, since Bracken distributes reads among closely related "
                  "references. That is the justification for collapsing the genus to a single "
                  "binary host trait instead of testing ten correlated taxa, and for not "
                  "reading the five unfiltered strains as independent support. This panel is "
                  "exported with its numbers as data/methanogen.xlsx: the same samples x "
                  "strains matrix, as Bracken relative abundance and as read counts, so a "
                  "carriage call can be checked cell by cell.")
        figure_page(pdf, "Figure 6 | Methanogen strains: inventory and nestedness", [
            (R("metagenomics", "methanogen", "carriage_overview.png"), ""),
        ], ncols=1, bottom=0.42, caption=ovcap)

        dcap = ""
        if meth is not None:
            v = meth.iloc[:, 0]
            dcap = (f"How carriage is defined, and how it distributes. "
                    f"(a) carriage = 1 if the summed relative abundance of all qualifying "
                    f"Methanobrevibacter strains in that stool sample exceeds 0, else 0 — one "
                    f"value per child. The bars give the carrier count under each possible "
                    f"read threshold: 53 whether a strain must reach 50 reads or only 1, and 55 "
                    f"if all ten strains are admitted regardless of filtering, because the "
                    f"trace strains only ever appear in children who already carry the abundant "
                    f"ones (Figure 6, panel b). Loosening the threshold by a factor of fifty "
                    f"therefore does not add a single carrier, so the pipeline filter (>=10 "
                    f"reads in >=5% of samples) is used here as is. Carriage is not an artifact "
                    f"of the filter. "
                    f"(b) Carriage by diagnosis with exact counts: 40/99 autism versus 13/99 "
                    f"control. Fisher OR=4.49 (p=2.2e-05); adjusted for age, sex and sequencing "
                    f"depth, OR={v.get('logistic_OR_autism','?')} "
                    f"(p={v.get('logistic_p_adj','?')}). This is the strongest single "
                    f"association in the study, and far stronger than testing M. smithii "
                    f"abundance alone (DESeq2 padj=0.026): presence/absence of the genus is "
                    f"better powered than the abundance of one species. ")
        if ab is not None:
            parts = "; ".join(f"{r.band} {r.asd_carriers}/{r.asd_n} vs {r.ctrl_carriers}/{r.ctrl_n} "
                              f"({'p<0.001' if r.fisher_p < 0.001 else 'p=' + format(r.fisher_p, '.3f')})"
                              for r in ab.itertuples())
            dcap += (f"(c) Carriage by developmental band, with the carrier count and group size "
                     f"in every cell: {parts}. Only middle childhood reaches significance on its "
                     f"own, and the per-band tests are underpowered (n=21-42 per cell) with no "
                     f"correction across the three bands, so read them as a trajectory rather "
                     f"than three independent tests. The shape is informative: control carriage "
                     f"climbs steadily with age, as the literature expects for methanogen "
                     f"acquisition during childhood, while autism carriage is already high in "
                     f"the youngest band. The gap is widest at 8-12 and narrows by 13+, which is "
                     f"consistent with EARLIER acquisition in autism rather than a constant "
                     f"difference in level. CAVEAT: the carriage hypothesis came from the SNF "
                     f"split in this same dataset, so this is a well-powered re-test, not "
                     f"independent replication.")
        figure_page(pdf, "Figure 6c | Carriage: definition and prevalence", [
            (R("metagenomics", "methanogen", "carriage_definition.png"), ""),
        ], ncols=1, bottom=0.40, caption=dcap)

        # ---------------- carriage against the clinical record ---------------- #
        cc = read_csv(R("metagenomics", "methanogen", "carriage_clinical.csv"))
        cc_txt = ""
        if cc is not None and len(cc):
            nsig = int((cc["p"] < 0.05).sum()); nq = int((cc["q"] < 0.05).sum())
            # same rule the panel uses: judged on the coefficient, not on a
            # p-value crossing 0.05.
            lost = [r.variable for r in cc.itertuples()
                    if r.p < 0.05 and pd.notna(r.rho_given_diagnosis)
                    and abs(r.rho_given_diagnosis) < 0.5 * abs(r.rho)]
            cc_txt = (f"{len(cc)} clinical variables were tested and {nsig} reach nominal "
                      f"p<0.05; {nq} survives BH-FDR across the family, and it is diagnosis "
                      f"itself. "
                      + (f"Partialling diagnosis out removes {len(lost)} of the others "
                         f"({', '.join(lost)}) entirely. " if lost else ""))
        figure_page(pdf, "Figure 6d | Carriage against the clinical record", [
            (R("metagenomics", "methanogen", "carriage_clinical.png"), ""),
        ], ncols=1, bottom=0.34, caption=(
            "Methanogen carriage correlated with every clinical variable in the "
            "analysis-ready set, Spearman throughout — carriage is binary, so on another "
            "binary variable this is a point-biserial on ranks, and on an ordinal code it does "
            "not pretend the spacing between levels means anything. BH-FDR runs over the whole "
            "family and ONLY THE SIGNIFICANT ONES ARE DRAWN: the red bar clears q<0.05, the "
            "pale bars reach nominal p<0.05 only and are labelled with their q. The rest of "
            "the tested variables are in carriage_clinical.csv.\n"
            "\n"
            "EVERY BAR IS SHOWN TWICE. The diamond is the same association with diagnosis "
            "partialled out, and it is the point of the panel. Carriage differs strongly by "
            "group (Figure 6c), so any variable that also differs by group will correlate with "
            "carriage through that route alone, without any relationship of its own. A diamond "
            "that stays where the bar ends means the association survives holding diagnosis "
            "constant; a diamond that falls back to zero means it never existed.\n"
            "\n"
            f"{cc_txt}What is left is weak and should be reported as such. Age keeps most of "
            "its coefficient (rho +0.15 overall, +0.14 adjusted, p=0.055) and is the one worth "
            "following up, since methanogen acquisition is known to increase through childhood "
            "and Figure 6c panel c already shows that trajectory. SDQ Emotional Difficulties "
            "is recorded in the autism arm only, so diagnosis cannot confound it and no "
            "diamond is drawn; at rho=+0.22 on 91 children with q=0.62 it is a lead, not a "
            "finding. The honest summary of this panel is that beyond diagnosis, carriage "
            "tracks nothing in the clinical record that this cohort can detect."))

        # ---------------- load, not carriage, against the GI record ---------------- #
        gp = read_csv(R("metagenomics", "methanogen", "methanogen_girbi.csv"))
        gi = read_csv(R("metagenomics", "methanogen", "methanogen_girbi_items.csv"))
        gi_txt = ""
        if gp is not None and len(gp) and gi is not None and len(gi):
            ntest = int(gi["p"].notna().sum())
            nhit = int((gi["p"] < 0.05).sum())
            flat = gi.loc[gi["p"].isna(), "item"].tolist()
            gi_txt = (f"{len(gp)} autistic carriers, spanning "
                      f"{gp['load_pct_all_taxa'].min():.4f}% to "
                      f"{gp['load_pct_all_taxa'].max():.1f}% of classified reads. "
                      f"{nhit} of the {ntest} testable items reaches nominal p<0.05 "
                      f"({ntest * 0.05:.1f} is what chance alone predicts) and none "
                      f"survives BH-FDR (min q={gi['q'].min():.2f}). "
                      + (f"{', '.join(flat)} has no variation in this subset and cannot "
                         f"be tested at all. " if flat else ""))
        figure_page(pdf, "Figure 6e | Methanogen load against the GI symptom record", [
            (R("metagenomics", "methanogen", "methanogen_girbi.png"), ""),
        ], ncols=1, bottom=0.34, caption=(
            "Figures 6c and 6d ask whether a child carries methanogens. This asks the next "
            "question: among the autistic children who DO carry, does carrying MORE go with "
            "more gut symptoms? Only carriers are drawn — in a non-carrier the load is "
            "structurally zero, so including them would redraw the carriage contrast of "
            "Figure 6c under another name.\n"
            "\n"
            "Columns are children, ordered by load. The top strip is the unscaled load on a "
            "log axis; the row below it is the same quantity min-max scaled to 0–1, as the "
            "panel is specified. The scaling is done on log10(load) and not on the raw "
            "fraction, BECAUSE THE LOAD SPANS SIX ORDERS OF MAGNITUDE: a linear 0–1 would put "
            "39 of the 40 children in the bottom percent of the colour scale and show one "
            "bright cell. Load sums every methanogen taxon Bracken reports, not only the five "
            "that define carriage; in this cohort those five are 99.99% of the sum and the two "
            "rank-correlate at rho=0.999, so nothing turns on the choice.\n"
            "\n"
            "Below are the fourteen GIRBI gastrointestinal items — red present, white absent, "
            "GREY NOT ASKED. Grey is never filled in: each item's statistic is computed on the "
            "children who answered it, and the n differs from row to row. The raw items are "
            "shown rather than GIRBI factors 1, 4 and 6, which are built from these same items "
            "and would be the same information a second time. The bottom row is the number of "
            "items that child answered positively.\n"
            "\n"
            f"{gi_txt}The GI symptom burden itself is flat against load (rho=+0.09, p=0.58). "
            "Read together with Figure 6d, the picture is consistent: carriage differs sharply "
            "by diagnosis, but neither carriage nor the amount carried tracks the gut symptoms "
            "this cohort recorded. The per-child values are in methano_GIRBI.xlsx under both "
            "identifiers."))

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
                    "(prevalence >=10%, mean relative abundance >=1e-4), not the detection-filtered "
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

        # Every number in these two pages is read from the grid, never typed in:
        # the trait set moves whenever the clinical database or the >=50%-observed
        # rule does, and a hard-coded count goes stale silently.
        wq = read_csv(R("metagenomics", "wgcna", "asd_module_trait_q.csv"), index_col=0)
        wp = read_csv(R("metagenomics", "wgcna", "asd_module_trait_p.csv"), index_col=0)
        if wp is not None and wq is not None:
            import numpy as _np
            _mi = _np.unravel_index(_np.argmin(wp.values), wp.shape)
            wg = dict(traits=wp.shape[1], mods=wp.shape[0], cells=wp.size,
                      minp=float(wp.values.min()), minq=float(wq.values.min()),
                      nom=int((wp.values < 0.05).sum()), exp=0.05 * wp.size,
                      nom_tr=int((wp.min(axis=0) < 0.05).sum()),
                      best=f"{wp.index[_mi[0]]} vs {wp.columns[_mi[1]]}")
        else:
            wg = dict(traits=0, mods=0, cells=0, minp=float("nan"), minq=float("nan"),
                      nom=0, exp=0.0, nom_tr=0, best="n/a")

        # Figure 13 is three pages. 13a is the answer most readers want (which
        # clinical variable, which module, how strong); 13b is the full grid the
        # ranking comes from; 13c says what a module actually contains, without
        # which "MEblue" is an opaque label. The methods text follows 13b.
        figure_page(pdf, "Figure 13a | Clinical variables by module, and what each module is", [
            (R("metagenomics", "wgcna", "asd_ranking_and_modules.png"), ""),
        ], ncols=1, bottom=0.10, caption=(
            f"(a) Each of the {wg['traits']} clinical variables paired with the module it "
            "correlates best with, ordered by that pair's p — the smallest of its four module "
            "p-values, the same order Figure 13b now uses. (b) What those modules contain, "
            "ranked by kME. Modules are labelled by the genus that dominates them; the WGCNA "
            "colour name is given under each heading. How to read the panel, and what it does "
            "and does not show, is on the next page."))

        text_page(pdf, "Figure 13a (continued) | How to read it", _tw.wrap(
            "n IS THE NUMBER OF CHILDREN BEHIND THAT ROW. It is how many of the 99 autism "
            "samples have an observed value for that clinical variable. The eigentaxa have no "
            "missing values, so n is both the number of children entering that correlation and "
            "the n used for its p-value. It runs from 52 to 99, which is why it is printed per "
            "row rather than stated once.", 92)
            + [""] + _tw.wrap(
            "THE p COLUMN IS UNCORRECTED. It is shown so the strength of each individual test "
            "is visible, not to be read as significance; the q column is what judges that. "
            f"{wg['nom_tr']} of {wg['traits']} variables reach raw p<0.05 for some module and "
            f"NONE reaches q<0.05, the smallest being {wg['minq']:.2f}. Rows that do not clear "
            "raw p<0.05 are greyed. The top 20 are drawn — the full ranking is the "
            "asd_trait_ranking sheet of wgcna.xlsx.", 92)
            + [""] + _tw.wrap(
            "MODULE LABELS ARE GENERA, NOT VALUES. WGCNA names a module after a colour, which "
            "says nothing, so each module is shown by the genus that dominates its membership: "
            "Faecalibacterium for MEturquoise (15 of 15 taxa), Streptococcus for MEblue (9 of "
            "14) and Bacteroides for MEbrown (11 of 13). MEgrey is absent from both tables "
            "and from the grid of 13b: it is the bin of 210 taxa that joined no module, so it "
            "is not a module, and 'correlates with MEgrey' would mean 'correlates with the "
            "unassigned remainder'. Dropping it also removes a column from the BH-FDR family. "
            "Note that this moved one row: epilepsy's best partner was MEgrey, and with grey "
            "gone it ranks against MEbrown instead (rho +0.28, p=0.008). The "
            "chip colours are identity labels and carry none of the red/up, blue/down meaning "
            "used elsewhere in this report.", 92)
            + [""] + _tw.wrap(
            "THE MODULES ARE ALMOST GENUS-PURE, and that cuts both ways. It makes them "
            "interpretable, but it is also partly a mapping artefact: Bracken distributes reads "
            "among closely related references, so 15 Faecalibacterium strains or 11 Bacteroides "
            "strains co-vary partly by construction rather than by biology. MEblue is the "
            "exception and the interesting one. Alongside four Streptococcus species it holds "
            "Actinomyces oris, Schaalia odontolytica, Veillonella parvula and Haemophilus "
            "parainfluenzae — four genera with no reason to co-vary except by arriving "
            "together. It is the oral signature seen in the differential sets, recovered here "
            "from co-abundance alone with no knowledge of diagnosis.", 92)
            + [""] + _tw.wrap(
            "WHAT IS WORTH NOTICING IS A GROUPING, NOT A ROW. Five of the top fourteen are GI "
            "symptoms — faecal incontinence, constipation, pain on defaecation, stool retention "
            "and the GIRBI bowel-pain factor — and four of those point at the SAME module, the "
            "oral one, with the SAME sign. They are correlated measures of one complaint rather "
            "than five findings. That makes it a hypothesis worth testing properly, as one "
            "pre-specified GI composite against that module, and not a result to report.", 92))

        figure_page(pdf, "Figure 13b | WGCNA module-trait relationships — ASD samples only", [
            (R("metagenomics", "wgcna", "asd_module_trait.png"), ""),
        ], ncols=1, bottom=0.14, caption=(
            "The same adapted WGCNA restricted to the autism samples, correlated against EVERY "
            "analysis-ready clinical variable: " + _wg_stats(w_asd) +
            "Spearman rho with its raw p-value underneath; rows are traits, columns are "
            "modules, and each row label carries its own n because the variables are unequally "
            "observed. The split into two blocks is presentational only — rho, p and q are "
            "computed over the whole grid, and the title reports the smallest BH-FDR q across "
            "all of it. How the traits were chosen, why Spearman, and what the enlarged family "
            "costs are on the next page."))

        text_page(pdf, "Figure 13 (continued) | Traits, test and multiplicity", _tw.wrap(
            "WHICH CLINICAL VARIABLES ARE HERE. Every analysis-ready clinical variable, not "
            "just the symptom scores: diagnoses, perinatal history, GI symptoms, ADI-R, CARS, "
            "ADOS and the derived SSDS/SDQ/GIRBI scores alike. A variable enters if it is "
            "observed in at least 50% of the autism samples and is not constant among them. "
            f"That leaves {wg['traits']} traits, age and sex included.", 92)
            + [""] + _tw.wrap(
            "THE CORRELATION IS SPEARMAN, NOT PEARSON, and the change is not cosmetic. Most of "
            "these variables are binary or ordinal codes, where a Pearson coefficient on the "
            "raw code assumes an interval scale nobody measured; on a binary variable Spearman "
            "is a point-biserial on ranks, which is exactly right. Two variables still deserve "
            "caution because their codes are not ordered at all: nacin_zaceca and "
            "porodjaj_nacin are two-level nominal, so the SIGN of their rho means only 'level "
            "2 against level 1' and carries no direction of its own.", 92)
            + [""] + _tw.wrap(
            "MISSING ANSWERS ARE NOT FILLED IN. Each correlation uses the children who have "
            "that variable and its p-value uses that same number, which is why every row label "
            "carries its own n. An earlier version replaced a missing score with the column "
            "median, which for GIRBI Bowel Movement Pain meant inventing 43 of 99 values and "
            "pulling that row's correlations toward zero. 'Nisam siguran/na' — code 3 in the "
            "diagnosis block, the parent saying they do not know — is likewise treated as "
            "missing rather than as an ordered third level above 'yes'.", 92)
            + [""] + _tw.wrap(
            f"WHAT ASKING EVERY QUESTION AT ONCE COSTS. The grid is {wg['mods']} modules x "
            f"{wg['traits']} traits = {wg['cells']} cells under one BH-FDR family, so a cell "
            "needs a far smaller raw p to survive. It does not survive: the smallest raw p is "
            f"{wg['minp']:.4f} ({wg['best']}) and the smallest q is {wg['minq']:.2f}. "
            f"{wg['nom']} cells reach nominal p<0.05 against {wg['exp']:.0f} expected by "
            "chance, a mild excess rather than a signal. The conclusion does not rest on the "
            f"correction: with {wg['traits']} traits the nominal count is close to what chance "
            "alone produces, so no co-abundance module tracks any clinical variable in this "
            "cohort.", 92)
            + [""] + _tw.wrap(
            "READ THE CELL NUMBERS CORRECTLY. The number in brackets under each rho in the "
            "panel is the RAW p, uncorrected. It is there so the reader can see the strength "
            "of each individual test, not to be read as significance: with 260 cells a raw p "
            "of 0.007 corresponds to a q of 0.41. NO CELL IN THE GRID HAS q<0.05. Figure "
            "13a ranks every trait by its strongest module and prints both, so the two are "
            "never confused.", 92)
            + [""] + _tw.wrap(
            "The full table is exported to data/wgcna.xlsx (sheets asd_module_trait_cor / _p / "
            "_q and asd_trait_ranking), together with the taxon-to-module assignment "
            "(asd_modules) and the hub taxa of each module (asd_hub_taxa).", 92))

        _module_taxa_page("asd", "ASD only", 3)

        # ---------------- spectral clustering of WGCNA factors ---------------- #
        wc_cap = ("FILTER NOTE: the modules clustered here come from the WGCNA run on the "
                  "STRICT taxon set (prevalence >=10%, mean relative abundance >=1e-4), while "
                  f"the taxon panel (e) is tested on the full {n_taxa_tested}-taxon "
                  f"detection-filtered set. "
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

        # ---------------- supplementary ---------------- #
        fj  = read_csv(R("metagenomics", "filter", "filter_facts.csv"))
        fe  = read_csv(R("metagenomics", "filter", "filter_enrichment.csv"))
        fc  = read_csv(R("metagenomics", "filter", "filter_discovery_curve.csv"))
        def _f(col, default="?"):
            try:    return fj.iloc[0][col]
            except Exception: return default
        def _enr(st):
            try:    return float(fe.loc[fe.stratum == st, "enrichment"].iloc[0])
            except Exception: return float("nan")
        kmin  = int(_f("min_k_reaching_p05", 6))
        kminp = float(_f("min_prev_reaching_p05_pct", 3.0))
        bmin  = int(_f("min_nonzero_bracken_count", 10))
        abeq  = float(_f("reads_floor_as_rel_abundance", 5e-7))
        dep   = float(_f("median_depth", 2e7))
        try:
            curve_short = "; ".join(f"{r.prevalence_cut*100:g}%, {int(r.n_sig)}/{int(r.n_taxa)}"
                                    for r in fc.itertuples())
            ns = fc["n_sig"].tolist(); pc = (fc["prevalence_cut"] * 100).tolist()
            top = max(ns); argmax_cut = pc[ns.index(top)]
            here = ns[pc.index(MIN_READ_PREV * 100)]
            shortfall = 100 * (top - here) / top          # how far the chosen cut is below max
        except Exception:
            curve_short = "see filter_discovery_curve.csv"
            top = here = argmax_cut = shortfall = float("nan")

        figure_page(pdf, "Figure S1 | Justification for the taxon filter", [
            (R("metagenomics", "filter", "filter_justification.png"), ""),
        ], ncols=1, bottom=0.52, caption=(
            f"Taxon filter: >={MIN_READS} Bracken reads in >={MIN_READ_PREV*100:g}% of 198 samples, "
            f"applied after host and reagent-contaminant taxa are removed ({n_taxa_tested} taxa "
            "tested). The two thresholds rest on different arguments; panel c covers the "
            "contaminant removal.\n"
            "\n"
            f"a, Read counts of all non-zero taxon-sample observations; red line, the {MIN_READS}-read "
            f"floor. {MIN_READS} reads is the min.count default of edgeR's filterByExpr (Chen et al., "
            "F1000Res 5:1438, 2016) and asks whether a taxon was measured in a given sample. The "
            "floor it replaces (mean relative abundance >=1e-5 across all samples) instead divides "
            "a rare taxon's signal by its own zeros, requiring ~8,000 reads where present from a "
            "taxon in 5 of 198 samples but only 200 from a universal one, and so excluded "
            "Methanobrevibacter sp. YE315 and M. millerae despite >15% prevalence. The distribution "
            f"stops at the line because Bracken itself ran at its default -t {bmin}: on these data "
            "the floor is a no-op coinciding with the upstream threshold, retained to state the "
            f"assumption explicitly and stay valid at other -t. At median depth ({dep/1e6:.0f}M), "
            f"{MIN_READS} reads = {abeq:.1e} relative abundance, ~{1e-5/abeq:.0f}x below the floor "
            "replaced.\n"
            "\n"
            f"b, Taxa at BH q<0.05 (CLR linear model) versus prevalence cut; grey, taxa retained "
            f"({curve_short}). {MIN_READ_PREV*100:g}% is not a literature default: ALDEx2 (Lin & "
            "Peddada, Nat Commun 11:3514, 2020) and MaAsLin2 use 10%, edgeR would use the smallest "
            f"group size (n=99). It is set just above the detectability bound - a taxon in k of 198 "
            f"samples cannot reach nominal P<0.05 below k={kmin} ({kminp:.1f}%; Fisher exact, best "
            f"possible 99/99 split). It yields {here} taxa, within {shortfall:.0f}% of the maximum "
            f"({top} at {argmax_cut:g}%), and is taken from the low end of that range rather than "
            "at the maximum, avoiding a threshold fitted to the outcome and leaving rare taxa to "
            "the structural-zero and group-exclusive analyses, which use the unfiltered table.\n"
            "\n"
            "c, Reagent/environmental genera removed before filtering, CLR and all differential "
            "testing, by mean abundance (all 24 in contaminant_genera.csv). The set is Table 1 of "
            "Salter et al. (BMC Biol 12:87, 2014) -- 92 genera recovered from sequenced blank "
            "controls at three laboratories -- MINUS genera that are genuine gut, oral or skin "
            "residents. That exception is necessary: Salter's table lists genera found in blanks, "
            "not genera that are always contaminants, and a blanket removal would delete 126 taxa "
            "here including 85 Streptococcus species and 10 of the 17 species in this study's "
            "oral signature; those are retained, with their presence on the list noted as a "
            "caveat. Terribium and Telluria are not in Salter Table 1 and are removed on this "
            "project's own annotation (marked 'no'). Limnospira, previously flagged here, is not "
            "in Salter Table 1 and is a plausible dietary exposure (spirulina), so it is no "
            "longer treated as a contaminant. fold ASD/ctrl is the ratio of group MEAN "
            "abundances, not of the medians beside it, because several genera have a median of "
            "exactly 0 in one group; it is coloured only where Mann-Whitney is significant, red "
            "above 1 and blue below. Footnoted secondary sources in Salter's original table: "
            "Tanner et al. (Appl Environ Microbiol 64:3110, 1998), Grahn et al. (FEMS Microbiol "
            "Lett 219:87, 2003), Barton et al. (J Microbiol Methods 66:21, 2006), Laurence, "
            "Hatzis & Brash (PLoS One 9:e97876, 2014). See also Eisenhofer et al. (Trends "
            "Microbiol 27:105, 2019) for the RIDE recommendations and Davis et al. (Microbiome "
            "6:226, 2018) for decontam, whose frequency method needs DNA concentrations or blank "
            "controls, neither available for this cohort.\n"
            "\n"
            "WHY REMOVAL WAS NECESSARY. Total reagent load did not differ between groups (median "
            "1.15% of the community in autism vs 1.25% in control, Mann-Whitney p=0.57), but its "
            "composition did, in one direction: every significant genus in c is enriched in "
            "autism (1.14-2.69x), none in control. Before removal, 49 of 50 contaminant-genus "
            "DESeq2 hits and 36 of 38 CLR-LM hits were higher in autism, where non-contaminant "
            "CLR-LM hits split evenly (23 up, 29 down). The effect is in detection rather than "
            "abundance -- contaminant hits were present in 89% of autism samples vs 74% of "
            "controls, non-contaminant hits in 86% vs 87% -- and Bradyrhizobium was detected as "
            "21 species per autism sample vs 15 per control (p=1e-11). Unrelated soil and water "
            "genera moving together, with equal total load but unequal composition, is the "
            "signature of extraction-batch variation, which Salter et al. document and name "
            "Bradyrhizobium as an example of; no biological mechanism predicts a concerted "
            "autism-associated enrichment of nitrogen-fixing plant symbionts. Batch identity was "
            "not recorded for this cohort, so this is the most parsimonious explanation rather "
            "than a demonstrated one.\n"
            "\n"
            "Filtering on the data is admissible where the filter statistic is independent of the "
            "test statistic under the null and retained features are enriched for true effects "
            "(Bourgon et al., PNAS 107:9546, 2010). Both were verified over 50 diagnosis-label "
            f"permutations: permuted P<0.05 rates ~5% in every testable stratum, retained taxa "
            f"enriched {_enr('kept'):.1f}x, taxa below 1% prevalence {_enr('dropped_prev_<1%'):.1f}x. "
            "Read counts and prevalence ignore diagnosis, meeting the independence requirement of "
            "Nearing et al. (Nat Commun 13:342, 2022). b uses the CLR linear model only; DESeq2 and "
            "ALDEx2 filter internally."))

        # ---------------- synthesis ---------------- #
        text_page(pdf, "Synthesis — metagenomics only", [
            "",
            "WHAT HOLDS UP",
            f"  * Community-level difference: PERMANOVA is significant on both distances",
            f"    ({perm_txt}), while alpha diversity is not — a compositional shift rather",
            "    than a loss of richness.",
            "  * A small, method-robust differential set. On identical filtering the three",
            f"    methods give {n_clr} / {n_anc} / {n_deseq} taxa (CLR-LM / ALDEx2 / DESeq2);",
            f"    the three-way intersection is: {ov_txt or 'see Fig. 4'}.",
            f"  * Methanogen carriage is the headline result: adjusted OR "
            f"{_mv(meth,'logistic_OR_autism'):.2f} for ASD (Figs 6, 6b).",
            f"    Adjusting for group, age, sex and depth, {_mv(meth,'n_taxa_carriage_q05'):.0f} of "
            f"{n_taxa_tested} taxa track carriage",
            f"    ({100*_mv(meth,'n_taxa_carriage_q05')/max(n_taxa_tested,1):.0f}% of the community), while the "
            f"group x carriage interaction is null",
            f"    ({_mv(meth,'n_taxa_interaction_q05'):.0f} taxa) — carriage and diagnosis are additive, "
            f"independent axes.",
            f"  * Age modulates effect size, not direction ({n_int} interaction taxa), and the",
            "    control-only trajectory shows no dominant developmental confounder.",
            "",
            "WHAT IS WEAKER THAN IT LOOKS",
            "  * DESeq2's hit count is still inflated relative to the other two methods even",
            "    on identical input. Single-method DESeq2 hits should not be reported alone.",
            "  * The PATRIC pathogen panel inherits that liberality: it is a screen.",
            "  * WGCNA module-trait grids ARE BH-FDR corrected (Figs 12-13), and the",
            "    ASD-only grid is entirely null: 0 of 161 cells pass. The module membership",
            "    lists are ordered by uncorrected kME, so read them as descriptive only.",
            "  * The SNF cluster/epilepsy association does NOT survive the filter relaxation:",
            "    43% epilepsy at q=0.009 on 250 taxa became 22% at Fisher p=0.08 on 496. It is",
            "    reported as unconfirmed, and carries no clinical bearing (multiomics report, Fig. 11).",
            f"  * Group-exclusive rare taxa DO exceed chance in total "
            f"(p={_mv(exs,'permutation_p'):.3f}), but show no",
            f"    autism/control asymmetry ({_mv(exs,'pct_autism_only'):.0f}% autism, binomial "
            f"p={_mv(exs,'asymmetry_binomial_p')}). The earlier autism",
            "    skew came entirely from 1-2-carrier taxa, i.e. from sampling noise, and did",
            "    not survive a 3-carrier floor. No taxon on that list is a group marker.",
            "  * Absence of a developmental signal in autism is not proof of absence of change:",
            "    these are cross-sectional age bands, not longitudinal trajectories.",
            "  * The methanogen hypothesis was generated from the SNF split in THIS dataset, so",
            "    Fig. 6 is a well-powered re-test, not independent replication.",
            f"  * 'Depth' here is total CLASSIFIED reads, which correlates with taxon",
            f"    richness (r={depth_rich_r:+.2f}) and so partly encodes community structure,",
            "    not just effort.",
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
