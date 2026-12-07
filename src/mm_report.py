"""Assemble the final multi-omics PDF report (PLAN_MM.md §6).

Nature-journal style: related results are grouped into multi-panel figures with
panel letters (a, b, c, ...) and a detailed caption, using the project color
scheme. Embeds the per-stage PNGs as panels and additionally renders a clean,
fully-labelled DIABLO relevance network (no overlapping strings).
Output -> data/multiomics_report.pdf.
"""
from __future__ import annotations

import math
import os
import textwrap

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np
import pandas as pd

import mm_common as C

C.set_style()
log = C.get_logger("report")
OUT_PDF = os.path.join(C.DATA, "multiomics_report.pdf")
A4 = (8.27, 11.69)


NOTE_SNF = ("FILTER NOTE: this analysis uses the STRICT taxon filter (prevalence >=10%, mean relative abundance >=1e-4; 250 taxa and 441 pathways), not the detection-filtered set (>=10 reads in >=5% of samples) used everywhere else in these reports. SNF builds a sample-by-sample affinity graph, so each extra near-empty taxon adds a mostly-zero dimension to the distance defining that graph. ")


def R(*a):
    return os.path.join(C.RESULTS, *a)


def read_csv(path, **kw):
    return pd.read_csv(path, **kw) if os.path.exists(path) else None


# --------------------------------------------------------------------------- #
# Page builders
# --------------------------------------------------------------------------- #
def _wrap(text, width=88):
    out = []
    for para in text.split("\n"):
        out += textwrap.wrap(para, width) or [""]
    return out


def text_page(pdf, title, lines):
    fig = plt.figure(figsize=A4)
    fig.text(0.07, 0.95, title, fontsize=17, fontweight="bold", va="top")
    fig.text(0.07, 0.89, "\n".join(lines), fontsize=10, va="top", family="monospace")
    pdf.savefig(fig, dpi=300); plt.close(fig)


def _panel_letter(ax, letter):
    # fixed offset in points: an axes-fraction offset grows with panel height and
    # pushes the letter of a tall panel into the page title
    ax.annotate(letter, xy=(0, 1), xycoords="axes fraction", xytext=(-3, 2),
                textcoords="offset points", fontsize=18, fontweight="bold",
                va="bottom", ha="right")


def figure_page(pdf, title, panels, caption, ncols=2, bottom=0.17, draws=None,
                height_ratios=None):
    """Compose a multi-panel figure page.

    panels : list of (png_path, letter). A png_path of None pairs with a custom
             draw callback in `draws[letter] = fn(ax)` (used for native panels).
    """
    draws = draws or {}
    n = len(panels)
    nrows = math.ceil(n / ncols)
    fig = plt.figure(figsize=A4)
    fig.text(0.05, 0.975, title, fontsize=16, fontweight="bold", va="top")

    # Auto-fit the caption. At the larger type a long caption no longer fits in a
    # hand-tuned margin, so compute the space it actually needs and push the
    # panels up rather than letting text run off the page.
    cap_fs = 10.0
    cap_lines = _wrap(caption)
    line_h = (cap_fs + 2.6) / 72.0 / A4[1]          # line height as a figure fraction
    needed = len(cap_lines) * line_h + 0.025        # + bottom padding
    while needed > 0.62 and cap_fs > 7.0:           # pathological caption: shrink a little
        cap_fs -= 0.5
        cap_lines = _wrap(caption, width=int(88 * 10.0 / cap_fs))
        line_h = (cap_fs + 2.6) / 72.0 / A4[1]
        needed = len(cap_lines) * line_h + 0.025
    bottom = max(bottom, needed)

    gs = fig.add_gridspec(nrows, ncols, left=0.05, right=0.97, top=0.93,
                          bottom=bottom, hspace=0.18, wspace=0.08,
                          height_ratios=height_ratios)
    for i, (png, letter) in enumerate(panels):
        ax = fig.add_subplot(gs[i // ncols, i % ncols])
        if png is None and letter in draws:
            draws[letter](ax)
        else:
            ax.axis("off")
            if png and os.path.exists(png):
                ax.imshow(plt.imread(png))
            else:
                ax.text(0.5, 0.5, f"[missing: {os.path.basename(png or letter)}]",
                        ha="center", va="center", fontsize=10, color="grey")
        _panel_letter(ax, letter)
    fig.text(0.05, bottom - 0.022, "\n".join(cap_lines), fontsize=cap_fs,
             va="top", ha="left")
    pdf.savefig(fig, dpi=300); plt.close(fig)


# --------------------------------------------------------------------------- #
# Native panel: clean DIABLO relevance network (all labels visible)
# --------------------------------------------------------------------------- #
def draw_relevance_network(ax, cutoff=0.5, max_edges=70):
    """Bipartite relevance network from DIABLO-selected features.

    Reads the DIABLO loadings (selected taxa & pathways), subsets the CLR
    matrices, computes cross-block Pearson correlations and draws a bipartite
    graph with taxa on the left and pathways on the right. Labels are placed
    outside the node columns and evenly spaced, so no string overlaps another.
    """
    sel_mg, sel_pw = set(), set()
    for cc in (1, 2):
        a = read_csv(R("integration", "diablo", f"loadings_metagenomics_comp{cc}.csv"))
        b = read_csv(R("integration", "diablo", f"loadings_pathways_comp{cc}.csv"))
        if a is not None:
            sel_mg |= set(a[a["loading"].abs() > 0]["feature"])
        if b is not None:
            sel_pw |= set(b[b["loading"].abs() > 0]["feature"])
    mg = read_csv(os.path.join(C.PRE, "metagenomics_clr.tsv"), sep="\t", index_col=0)
    pw = read_csv(os.path.join(C.PRE, "metabolomics_clr.tsv"), sep="\t", index_col=0)
    sel_mg = [f for f in sel_mg if f in mg.columns]
    sel_pw = [f for f in sel_pw if f in pw.columns]
    if not sel_mg or not sel_pw:
        ax.axis("off"); ax.text(0.5, 0.5, "[no DIABLO selection]", ha="center"); return

    corr = np.corrcoef(np.c_[mg[sel_mg].values, pw[sel_pw].values].T)
    nmg = len(sel_mg)
    cross = corr[:nmg, nmg:]  # taxa x pathways
    edges = [(i, j, cross[i, j]) for i in range(nmg) for j in range(len(sel_pw))
             if abs(cross[i, j]) >= cutoff]
    edges.sort(key=lambda e: -abs(e[2]))
    edges = edges[:max_edges]
    li = sorted({i for i, _, _ in edges}); ri = sorted({j for _, j, _ in edges})
    if not li or not ri:
        ax.axis("off"); ax.text(0.5, 0.5, f"[no |r|>={cutoff} edges]", ha="center"); return
    ly = {i: k for k, i in enumerate(li)}; ry = {j: k for k, j in enumerate(ri)}

    def ypos(idx, total):
        return 1.0 - (idx + 0.5) / max(total, 1)

    for i, j, r in edges:
        ax.plot([0, 1], [ypos(ly[i], len(li)), ypos(ry[j], len(ri))],
                color=(C.SIG_UP if r > 0 else C.SIG_DOWN),
                lw=0.4 + 2.2 * (abs(r) - cutoff) / (1 - cutoff), alpha=0.55, zorder=1)
    for i in li:
        y = ypos(ly[i], len(li))
        ax.scatter(0, y, s=24, color=C.CAT_PALETTE[0], zorder=2)
        ax.text(-0.04, y, sel_mg[i][:34], ha="right", va="center", fontsize=5.2)
    for j in ri:
        y = ypos(ry[j], len(ri))
        ax.scatter(1, y, s=24, color=C.CAT_PALETTE[2], zorder=2)
        ax.text(1.04, y, sel_pw[j][:32], ha="left", va="center", fontsize=5.2)
    ax.set_xlim(-0.55, 1.55); ax.set_ylim(-0.02, 1.05)
    ax.axis("off")
    ax.set_title(f"Relevance network (|r|≥{cutoff})", fontsize=9)
    ax.text(0.0, 1.04, "taxa", ha="center", fontsize=7, color=C.CAT_PALETTE[0], fontweight="bold")
    ax.text(1.0, 1.04, "pathways", ha="center", fontsize=7, color=C.CAT_PALETTE[2], fontweight="bold")


# --------------------------------------------------------------------------- #
def main():
    cov = read_csv(os.path.join(C.PRE, "covariates.tsv"), sep="\t", index_col=0)
    gc = cov["group"].value_counts().to_dict()
    da_taxa = read_csv(R("metagenomics", "differential_abundance.csv"), index_col=0)
    da_path = read_csv(R("metabolomics", "differential_pathways.csv"), index_col=0)
    perm = read_csv(R("metagenomics", "permanova.csv"), index_col=0)
    clin = read_csv(R("clinical", "clinical_group_tests.csv"), index_col=0)
    conc = read_csv(R("integration", "snf", "concordance.csv"))
    mofa_assoc = read_csv(R("integration", "mofa", "factor_covariate_association.csv"), index_col=0)
    diablo_err = read_csv(R("integration", "diablo", "performance_error_rate.csv"), index_col=0)
    mgf = read_csv(os.path.join(C.PRE, "metagenomics_filt.tsv"), sep="\t", index_col=0)
    mbf = read_csv(os.path.join(C.PRE, "metabolomics_filt.tsv"), sep="\t", index_col=0)
    types = read_csv(os.path.join(C.PRE, "clinical_types.tsv"), sep="\t", index_col=0)
    deseq = read_csv(R("metagenomics", "deseq2_pathogen_annotated.csv"))
    logreg = read_csv(R("clinical", "logreg_metrics.csv"), index_col=0)
    xgb = read_csv(R("integration", "mofa", "xgboost_factor_metrics.csv"), index_col=0)
    netstats = read_csv(R("integration", "snf", "differential_network_stats.csv"), index_col=0)
    snfstats = read_csv(R("integration", "snf", "snf_cluster_stats.csv"), index_col=0)
    snf_clust = read_csv(R("integration", "snf", "snf_clusters.csv"), index_col=0)
    asdstats = read_csv(R("integration", "snf", "asd_snf_stats.csv"), index_col=0)
    eigstats = read_csv(R("integration", "snf", "eigengap_stats.csv"), index_col=0)
    clinstats = read_csv(R("integration", "snf", "asd_clinical_stats.csv"), index_col=0)
    k5stats = read_csv(R("integration", "snf", "asd_k5_stats.csv"), index_col=0)
    k5clin = read_csv(R("integration", "snf", "asd_k5_clinical.csv"))
    eps = read_csv(R("metagenomics", "snf_epilepsy", "epilepsy_stats.csv"), index_col=0)
    perm_ag = read_csv(R("metagenomics", "permanova_by_agegroup.csv"))
    inter_mg = read_csv(R("metagenomics", "differential_interaction.csv"), index_col=0)
    n_int_mg = int((inter_mg["q_interaction"] < 0.05).sum()) if inter_mg is not None and not inter_mg.empty else 0
    pw_perm_ag = read_csv(R("metabolomics", "pw_permanova_by_agegroup.csv"))
    mofa_ag = read_csv(R("integration", "mofa", "mofa_agegroup_assoc.csv"))
    diablo_ag = read_csv(R("integration", "diablo", "diablo_agegroup_perf.csv"))
    cad = read_csv(R("metagenomics", "control_age_taxa.csv"))
    n_cad = int((cad["qval"] < 0.05).sum()) if cad is not None else 0

    def _val(df, gcol, gval, col):
        try:
            return float(df.set_index(gcol).loc[gval, col])
        except Exception:
            return float("nan")
    p_diablo_812 = _val(diablo_ag, "age_group", "8-12", "perm_p")
    p_metag_812 = _val(perm_ag, "age_group", "8-12", "Aitchison_p")
    p_func_07 = _val(pw_perm_ag, "age_group", "0-7", "PERMANOVA_p")
    patric = read_csv(R("metagenomics", "pathogen_validation.csv"))
    n_patric_conf = int((patric["patric_status"] == "PATRIC disease-confirmed").sum()) if patric is not None else 0
    n_flag_conf = int(((patric["is_pathogen"]) & (patric["patric_status"] == "PATRIC disease-confirmed")).sum()) if patric is not None else 0
    n_flag_tot = int(patric["is_pathogen"].sum()) if patric is not None else 0
    # C1/C2: direction and identity of the PATRIC-confirmed set are read off the
    # table, not hardcoded. An earlier draft asserted "all ↑ASD" (one is ↑control)
    # and named C. jejuni / E. coli, neither of which is in the confirmed set.
    _pc = (patric[patric["patric_status"] == "PATRIC disease-confirmed"]
           if patric is not None else None)
    n_patric_up = int((_pc["log2FoldChange"] > 0).sum()) if _pc is not None else 0
    n_patric_dn = int((_pc["log2FoldChange"] < 0).sum()) if _pc is not None else 0
    patric_dir = (f"{n_patric_up} ↑ASD, {n_patric_dn} ↑control" if n_patric_dn
                  else f"all {n_patric_up} ↑ASD")

    def _sp_short(name):
        """'Clostridioides difficile' -> 'C. difficile'."""
        q = str(name).split()
        return f"{q[0][0]}. {q[1]}" if len(q) >= 2 else str(name)

    patric_eg = (", ".join(_sp_short(t) for t in _pc.sort_values("padj")["taxon"].head(5))
                 if _pc is not None and len(_pc) else "")
    n_patric_oral = (int(sum(C.ORAL_MARK in C.taxon_flag(t) for t in _pc["taxon"]))
                     if _pc is not None and len(_pc) else 0)

    def _agg_txt(df, fmt):
        return "; ".join(fmt(r) for _, r in df.iterrows()) if df is not None else ""

    n_sig_taxa = int((da_taxa["qval"] < 0.05).sum()) if da_taxa is not None else 0
    n_sig_path = int((da_path["qval"] < 0.05).sum()) if da_path is not None else 0
    n_sig_clin = int((clin["qval"] < 0.05).sum()) if clin is not None else 0
    n_deseq = int((deseq["padj"] < 0.05).sum()) if deseq is not None else 0
    n_deseq_path = int(((deseq["padj"] < 0.05) & deseq["is_pathogen"]).sum()) if deseq is not None else 0
    mantel = conc.set_index("metric")["value"] if conc is not None else None
    logreg_v = logreg.iloc[:, 0] if logreg is not None else None
    xgb_v = xgb.iloc[:, 0] if xgb is not None else None
    top_mg = (mofa_assoc.index[mofa_assoc["p_group"].astype(float).argmin()]
              if mofa_assoc is not None else "Factor1")

    with PdfPages(OUT_PDF) as pdf:
        # ---------- 1. title & executive summary ---------- #
        perm_txt = "; ".join(f"{i} p={perm.loc[i,'pval']:.3f}" for i in perm.index) if perm is not None else ""
        text_page(pdf, "Multi-omics Analysis Report — Autism vs. Control", [
            "=" * 66,
            "COHORT",
            f"  {gc.get('autism',0)} autism / {gc.get('control',0)} control = {sum(gc.values())} samples",
            "  Blocks: metagenomics (Bracken, CLR) + functional pathways (HUMAnN, CLR)",
            "",
            "SCOPE — this report covers CROSS-BLOCK work only.",
            "  Taxonomy-only analyses (diversity, ordination/PERMANOVA, the three differential",
            "  methods, pathogen validation, age strata, WGCNA) have moved to",
            "  data/metagenomics_report.pdf. Headline taxonomic results are repeated below",
            "  for context; the figures live in that report.",
            "",
            "HEADLINE FINDINGS",
            f"  * Community composition differs by group (PERMANOVA: {perm_txt}) [see mg report]",
            f"  * Differential taxa: CLR-LM {n_sig_taxa} (q<0.05); DESeq2 {n_deseq} "
            f"(padj<0.05); {n_patric_conf} are PATRIC disease-confirmed ({patric_dir})",
            f"  * Differential functional pathways (q<0.05, age/sex/depth-adj): {n_sig_path}",
            "      (all archaeal; the taxonomic methanogen signal in functional units)",
            f"  * Clinical variables differing by group (q<0.05): {n_sig_clin}",
            (f"  * Clinical L1-logistic CV: AUC={logreg_v['AUC']:.2f}, acc={logreg_v['accuracy']:.2f}"
             if logreg_v is not None else ""),
            (f"  * XGBoost on MOFA factors CV: AUC={xgb_v['AUC']:.2f}, acc={xgb_v['accuracy']:.2f}"
             if xgb_v is not None else ""),
            (f"  * Metagenomics<->pathways concordance: Mantel r={mantel['mantel_r']:.2f}, "
             f"p={mantel['mantel_p']:.3f}" if mantel is not None else ""),
            (f"  * DIABLO CV classification error (comp2): {diablo_err.loc['Overall.ER'].iloc[-1]:.2f}"
             if diablo_err is not None and 'Overall.ER' in diablo_err.index else ""),
            "",
            (f"  * Age-stratified microbiome (0-7/8-12/13+): composition differs most in "
             f"middle childhood; group×age interaction significant for {n_int_mg} taxa"
             if perm_ag is not None else ""),
            "",
            "FIGURE GUIDE (Nature-style multi-panel)",
            "  Fig 1 Functional pathways (HUMAnN) | Fig 2 Clinical | Fig 3 MOFA2",
            "  Fig 4-5 DIABLO | Fig 6 SNF / concordance / differential network",
            "  Fig 7 ASD-only SNF (within-autism subtypes) | Fig 8 Subtypes vs clinical (null)",
            "  Fig 9 Eigengap: optimal cluster number | Fig 10 ASD subtypes at k=5",
            "  Fig 11 SNF five-cluster solution vs epilepsy",
            "  Fig 12-14 Age-group-specific HUMAnN, MOFA2 & DIABLO",
            "  Fig 15 Autism-only MOFA2 | Appendix: 3-block MOFA, gene-families, contributions",
            "(UNMAPPED/UNINTEGRATED dropped)",
            f"  clinical: {len(types) if types is not None else '?'} variables retained for testing",
            "",
            "Transforms: CLR (centered log-ratio) for both omics blocks.",
            "Clinical integration block = 22 summary scores (SSDS/SDQ/GIRBI) + age",
            "  (used within-autism only — see caveat 4).",
            "Integer read counts (metagenomics_counts.tsv) exported for DESeq2.",
            "Missingness pattern shown in Figure 8b.",
        ])

        # ---------- Figure 5 — Functional pathways ---------- #
        figure_page(pdf, "Figure 1 | Functional pathways (HUMAnN)", [
            (R("metabolomics", "pca.png"), "a"),
            (R("metabolomics", "differential_volcano.png"), "b"),
            (R("metabolomics", "differential_top_pathways.png"), "c"),
        ], ncols=2, caption=(
            "Functional pathway data (HUMAnN), not true metabolites. (a) PCA of CLR pathway "
            "abundances by group. (b) Volcano of per-pathway CLR linear models "
            "(~group+age+sex+log_depth), BH-FDR: "
            f"{n_sig_path} pathways significant at q<0.05. (c) Top pathways by effect size "
            "(red up in autism, blue up in control). "
            "READ THIS BEFORE QUOTING THE COUNT. Two things make it smaller than it looks. "
            "First, it is entirely due to the sequencing-depth covariate: the identical "
            "pathway set tested with the previous ~group+age+sex model gives ZERO pathways at "
            "q<0.05 (min q=0.106); adding log_depth gives 12 (min q=0.004). Depth was the "
            "largest single driver of variance in these data and was masking the group effect, "
            "so the correction is right — but the result is new, and it should not be cited as "
            "an independently reproduced finding. Second, and more important, essentially every "
            "significant pathway is archaeal: factor 420 biosynthesis, CDP-archaeol, "
            "archaetidylinositol, methanogenesis from H2 and CO2, methyl-coenzyme M oxidation, "
            "archaeal chorismate and 3-dehydroquinate. All are raised in autism, and all are "
            "the Methanobrevibacter carriage signal restated in functional units. HUMAnN infers "
            "pathway abundance from the SAME reads that produced the taxonomy, so this is one "
            "observation in two units, not two independent lines of evidence. The conclusion "
            "that the pathway block carries no signal of its own is unchanged."))

        # ---------- Figure 6 — Clinical ---------- #
        top_clin = ""
        if clin is not None:
            sg = clin[clin["qval"] < 0.05].head(6)
            top_clin = ", ".join(f"{i} (q={r.qval:.3f})" for i, r in sg.iterrows())
        lr_cap = (f" (d) L1-regularized logistic regression on clinical variables present in both groups "
                  f"predicts diagnosis at CV AUC={logreg_v['AUC']:.2f}, accuracy={logreg_v['accuracy']:.2f} "
                  f"({int(logreg_v['n_features'])} candidate features); bars are retained non-zero coefficients "
                  "(+ → autism)." if logreg_v is not None else "")
        figure_page(pdf, "Figure 2 | Clinical characteristics", [
            (R("clinical", "age_sex_distribution.png"), "a"),
            (R("clinical", "missingness.png"), "b"),
            (R("clinical", "scores_heatmap.png"), "c"),
            (R("clinical", "logreg_coefficients.png"), "d"),
        ], ncols=2, caption=(
            "(a) Age (2024−birth year) and sex by group — groups are reasonably age-balanced, supporting "
            "age as a mild confounder. (b) Distribution of clinical-variable missingness. (c) Ward-clustered "
            "z-scored SSDS/SDQ/GIRBI summary scores (autism subjects only; controls lack these), revealing "
            f"symptom-profile structure. Clinical variables differing by group at q<0.05: {top_clin or 'few'}."
            + lr_cap))

        # ---------- Figure 7 — MOFA2 ---------- #
        mofa_grp = ""
        if mofa_assoc is not None:
            sigf = mofa_assoc.index[mofa_assoc["p_group"] < 0.05].tolist()
            mofa_grp = ", ".join(sigf) if sigf else "none strongly group-associated"
        xgb_cap = (f" (e) MOFA factors correlated with clinical variables (Spearman). (f) XGBoost trained "
                   f"on the factors predicts diagnosis at 5-fold CV AUC={xgb_v['AUC']:.2f}, "
                   f"accuracy={xgb_v['accuracy']:.2f}." if xgb_v is not None else "")
        figure_page(pdf, "Figure 3 | MOFA2 unsupervised integration", [
            (R("integration", "mofa", "variance_explained.png"), "a"),
            (R("integration", "mofa", "factor_scatter.png"), "b"),
            (R("integration", "mofa", f"weights_{top_mg}_metagenomics.png"), "c"),
            (R("integration", "mofa", f"weights_{top_mg}_pathways.png"), "d"),
            (R("integration", "mofa", "factor_clinical_heatmap.png"), "e"),
            (R("integration", "mofa", "xgboost_factors.png"), "f"),
        ], ncols=2, caption=(
            "(a) Variance explained per latent factor per omics view; factors loading on both views are "
            f"shared axes. (b) Samples on the two factors most associated with group ({mofa_grp}). "
            "(c,d) Top taxa and pathway weights on the leading group-associated factor (red +, blue −)."
            + xgb_cap))

        # ---------- Figure 8 — DIABLO discrimination ---------- #
        diablo_cap = ""
        if diablo_err is not None and "Overall.ER" in diablo_err.index:
            diablo_cap = f" CV weighted-vote error rate: {list(diablo_err.loc['Overall.ER'].round(2))}."
        figure_page(pdf, "Figure 4 | DIABLO supervised integration (Y = group)", [
            (R("integration", "diablo", "sample_plot.png"), "a"),
            (R("integration", "diablo", "arrow_plot.png"), "b"),
            (R("integration", "diablo", "loadings_comp1.png"), "c"),
            (None, "d"),
        ], ncols=2, draws={"d": draw_relevance_network}, caption=(
            "(a) Per-block sample projections with 95% ellipses; substantial overlap." + diablo_cap +
            " (b) Arrow plot linking each sample's block positions (short arrows = blocks agree). "
            "(c) Sparse-selected discriminative features on component 1. (d) Relevance network of cross-block "
            "correlations (|r|≥0.5) among DIABLO-selected taxa (left) and pathways (right); every feature "
            "label is shown without overlap (red = positive, blue = negative correlation)."))

        # ---------- Figure 9 — DIABLO cross-block detail ---------- #
        figure_page(pdf, "Figure 5 | DIABLO cross-block structure", [
            (R("integration", "diablo", "circos.png"), "a"),
            (R("integration", "diablo", "cim.png"), "b"),
        ], ncols=1, bottom=0.10, caption=(
            "(a) Circos plot: correlations (|r|>0.5) among DIABLO-selected features, arranged by block. "
            "(b) Clustered image map of selected features (rows) across samples (columns), with hierarchical "
            "clustering of both — shows whether the multi-omics signature co-clusters with group."))

        # ---------- Figure 10 — SNF / concordance / within-autism / diff network ---------- #
        snf_cap = (NOTE_SNF +
           "(a) SNF-fused sample similarity (diagonal masked) with spectral clusters. ")
        if snfstats is not None and snf_clust is not None:
            sv = snfstats.iloc[:, 0]
            ctab = pd.crosstab(snf_clust["cluster"], snf_clust["group"])
            enr = ctab.div(ctab.sum(axis=1), axis=0)["autism"].idxmax()
            n_e, p_e = int(ctab.loc[enr].sum()), 100 * ctab.div(ctab.sum(axis=1), axis=0).loc[enr, "autism"]
            snf_cap += (f"The two clusters are unbalanced ({int(sv.get('n_cluster0',0))} vs "
                        f"{int(sv.get('n_cluster1',0))} samples) and are significantly associated with "
                        f"group (chi-square p={sv.get('chi2_p_group', float('nan')):.3f}): cluster {enr} "
                        f"(n={n_e}) is {p_e:.0f}% autism. Both groups occur in both clusters, so this is "
                        f"an enrichment, not a clean separation; the clusters also track age "
                        f"(Kruskal p={sv.get('kruskal_p_age', float('nan')):.3f}). ")
        net_cap = ""
        if netstats is not None:
            nv = netstats.iloc[:, 0]
            net_cap = (f" (d) Taxon co-abundance networks built separately in autism and control "
                       f"(40 most-variable taxa, |Pearson r|≥0.4): {int(nv.get('edges_autism',0))} vs "
                       f"{int(nv.get('edges_control',0))} edges ({int(nv.get('shared',0))} shared), "
                       "indicating limited group rewiring of strong co-abundances.")
        figure_page(pdf, "Figure 6 | SNF, concordance, within-autism sPLS & differential network", [
            (R("integration", "snf", "snf_network.png"), "a"),
            (R("integration", "snf", "concordance_pls.png"), "b"),
            (R("integration", "snf", "within_autism_spls.png"), "c"),
            (R("integration", "snf", "differential_network.png"), "d"),
        ], ncols=2, caption=(
            snf_cap + "(b) Cross-omics PLS scores; "
            "significant Mantel correlation and high canonical correlation show microbiome and function "
            "are tightly coupled. (c) Within the autism subset, correlations between top omics features "
            "(sPLS) and ASD symptom scores (SSDS/SDQ/GIRBI)." + net_cap))

        # ---------- Figure 13 — ASD-only SNF ---------- #
        asd_cap = (NOTE_SNF +
           "SNF repeated on the autism subset alone (controls excluded), so the clusters "
                   "describe heterogeneity *within* ASD rather than case-control difference. ")
        if asdstats is not None:
            av = asdstats.iloc[:, 0]
            asd_cap = (NOTE_SNF + f"SNF repeated on the autism subset alone (n={int(av.get('n_asd',0))}, controls "
                       f"excluded), so the clusters describe heterogeneity *within* ASD rather than "
                       f"case-control difference. Spectral clustering splits "
                       f"{int(av.get('n_cluster0',0))}/{int(av.get('n_cluster1',0))} samples. ")
            asd_cap += (f"(a) Fused similarity (diagonal masked), samples ordered by cluster; the "
                        f"clusters are not explained by age (Mann-Whitney p={av.get('age_p',float('nan')):.3f}) "
                        f"or sex (chi-square p={av.get('sex_p',float('nan')):.3f}). (b) Ordination of the "
                        f"same fused network. (c) ASD symptom scores compared between clusters "
                        f"(Mann-Whitney, complete cases): {int(av.get('n_scores_sig',0))} of "
                        f"{int(av.get('n_scores_tested',0))} scores pass BH-FDR q<0.05, i.e. the two "
                        f"microbiome subtypes do NOT correspond to a symptom-severity split. "
                        f"(d) Omics features separating the clusters "
                        f"({int(av.get('n_features_sig',0))} at q<0.05) — descriptive only, and "
                        f"circular by construction, since the clusters were derived from these same "
                        f"features; it names what distinguishes the subtypes, it does not test them.")
        figure_page(pdf, "Figure 7 | ASD-only SNF (within-autism microbiome subtypes)", [
            (R("integration", "snf", "asd_snf_network.png"), "a"),
            (R("integration", "snf", "asd_snf_ordination.png"), "b"),
            (R("integration", "snf", "asd_cluster_scores.png"), "c"),
            (R("integration", "snf", "asd_cluster_features.png"), "d"),
        ], ncols=2, caption=asd_cap)

        # ---------- Figure 14 — ASD clusters vs clinical features ---------- #
        clin_cap = (NOTE_SNF +
           "The two ASD microbiome subtypes of Figure 7 tested against every "
                    "analysis-ready clinical variable - perinatal history, comorbidity, "
                    "medication, breastfeeding, parental age, ADI-R subscales, GI complaints and "
                    "the GIRBI factors - under a single BH-FDR family (Mann-Whitney for "
                    "continuous, Fisher/chi-square for categorical). ")
        if clinstats is not None:
            cv = clinstats.iloc[:, 0]
            clin_cap += (f"This is a null result and is reported as one: of "
                         f"{cv.get('n_tested','?')} variables, {cv.get('n_sig_fdr','?')} pass "
                         f"q<0.05 and the smallest q-value is {cv.get('min_q','?')}. "
                         f"(a) Observed vs expected -log10 p; the points fall BELOW the uniform "
                         f"null line, i.e. there is less association than chance alone would "
                         f"produce. The three labelled variables are the only ones reaching "
                         f"nominal p<0.05. (b) p-value distribution: {cv.get('n_nominal','?')} "
                         f"variables at p<0.05 against {cv.get('expected_nominal','?')} expected "
                         f"by chance. The spike at p~1 is a discreteness artifact of exact tests "
                         f"on sparse categorical tables, not evidence of anti-association. "
                         f"(c) The 15 strongest associations; none clears FDR, and all sit close "
                         f"to the nominal p=0.05 line. (d) The GI and medication variables "
                         f"specifically, because methanogen carriage - the feature that defines "
                         f"the split (Fig 13d) - predicts a constipation/slow-transit signal. "
                         f"The best of them is {cv.get('gi_best_var','?')} at "
                         f"p={cv.get('gi_best_p','?')}, so the targeted hypothesis fails as "
                         f"thoroughly as the untargeted scan. Conclusion: these are microbiome "
                         f"subtypes without a clinical signature. Power caveat - with 30 vs 69 "
                         f"samples and per-variable completeness often n~56-90, this excludes a "
                         f"strong clinical correlate, not a subtle one.")
        figure_page(pdf, "Figure 8 | ASD microbiome subtypes vs clinical features (null result)", [
            (R("integration", "snf", "asd_clinical_qq.png"), "a"),
            (R("integration", "snf", "asd_clinical_phist.png"), "b"),
            (R("integration", "snf", "asd_clinical_top.png"), "c"),
            (R("integration", "snf", "asd_clinical_gi.png"), "d"),
        ], ncols=2, caption=clin_cap)

        # ---------- Figure 14 — eigengap / optimal cluster number ---------- #
        eig_cap = (NOTE_SNF +
           "Data-driven choice of the number of SNF clusters. Figures 12-13 fix k=2 as a "
                   "default; here k is selected from the spectrum of the symmetric normalised "
                   "Laplacian of each fused network (eigengap heuristic: the k maximising "
                   "lambda_(k+1)-lambda_k over k=2..10), and the clustering is then redone at that k. ")
        if eigstats is not None and {"full", "asd"}.issubset(set(eigstats.index)):
            ef, ea = eigstats.loc["full"], eigstats.loc["asd"]
            eig_cap += (f"(a) Full cohort (n={int(ef['n'])}): k*={int(ef['k_opt'])} "
                        f"(gap={ef['eigengap']:.3f} vs {ef['gap_runner_up']:.3f} for the runner-up "
                        f"k={int(ef['k_runner_up'])}, a {ef['eigengap']/ef['gap_runner_up']:.1f}x margin). "
                        f"(b) ASD only (n={int(ea['n'])}): k*={int(ea['k_opt'])} "
                        f"(gap={ea['eigengap']:.3f} vs {ea['gap_runner_up']:.3f} for k="
                        f"{int(ea['k_runner_up'])}, only a {ea['eigengap']/ea['gap_runner_up']:.1f}x "
                        f"margin - the spectrum decays smoothly, so k=2 is the best-supported "
                        f"choice but not a decisive one, and k=3 is a defensible alternative). "
                        f"(c) Full cohort re-clustered at k*={int(ef['k_opt'])}, sizes "
                        f"{ef['cluster_sizes']} (lower strip: group); cluster~group chi-square "
                        f"p={ef['chi2_p_group']:.3f}. (d) ASD only re-clustered at "
                        f"k*={int(ea['k_opt'])}, sizes {ea['cluster_sizes']}; "
                        f"{int(ea['n_scores_sig'])} of {int(ea['n_scores_tested'])} symptom scores "
                        f"differ across clusters (Kruskal-Wallis, BH-FDR q<0.05). Both networks "
                        f"return the same partitions as the fixed-k=2 analyses, so Figures 12-13 "
                        f"are confirmed rather than superseded.")
        figure_page(pdf, "Figure 9 | Optimal cluster number from the SNF Laplacian spectrum", [
            (R("integration", "snf", "eigengap_full.png"), "a"),
            (R("integration", "snf", "eigengap_asd.png"), "b"),
            (R("integration", "snf", "eigengap_clusters_full.png"), "c"),
            (R("integration", "snf", "eigengap_clusters_asd.png"), "d"),
        ], ncols=2, caption=eig_cap)

        # ---------- Figure 16 — ASD-only SNF at the eigenvalue elbow k=5 ---------- #
        k5_cap = (NOTE_SNF +
           "The eigengap bars in Figure 9b favour k=2, but the eigenvalue curve itself "
                  "keeps rising by ~0.08-0.11 per step until k=5 and then flattens to ~0.02, so "
                  "k=5 is the elbow reading of the same spectrum. The Figure 7-8 analysis is "
                  "repeated at k=5. ")
        if k5stats is not None:
            kv = k5stats.iloc[:, 0]
            sig5 = k5clin[k5clin["q"] < 0.05]["variable"].tolist() if k5clin is not None else []
            k5_cap += (f"Clusters (n={kv.get('sizes','?')}) are unrelated to age "
                       f"(p={float(kv.get('age_p', float('nan'))):.3f}) and sex "
                       f"(p={float(kv.get('sex_p', float('nan'))):.3f}). "
                       f"(a) Fused similarity, samples ordered by cluster. (b) The same PCoA "
                       f"embedding as Figure 7b, now coloured by the five clusters. "
                       f"(c) Symptom scores remain null: {int(float(kv.get('n_scores_sig',0)))} of "
                       f"{int(float(kv.get('n_scores_tested',0)))} pass FDR, as at k=2. "
                       f"(d) Per-cluster mean CLR of the 25 most discriminating features "
                       f"(z-scored by row); circular by construction, shown to label the clusters. "
                       f"(e) Clinical variables: {int(float(kv.get('n_clinical_sig',0)))} of "
                       f"{int(float(kv.get('n_clinical_tested',0)))} now pass BH-FDR q<0.05 "
                       f"({', '.join(sig5)}), where k=2 gave none. (f) Why: the five clusters "
                       f"separate on TWO independent axes. Methanogen carriage, the k=2 axis, "
                       f"marks c2/c3 (carriage {kv.get('pct_carriers_by_cluster','?')} per "
                       f"cluster), while c0 is an epilepsy/anticonvulsant cluster that k=2 could "
                       f"not see because it was merged into the 69-sample non-carrier group. "
                       f"The two axes are independent (epilepsy vs carriage across all 99 ASD "
                       f"samples: Fisher p=1.0). Caveats: epilepsy and anticonvulsant use are the "
                       f"same clinical fact counted twice, so this is one signal, not two; cells "
                       f"are small (6 of 14 in c0), though a 5,000-label permutation test "
                       f"confirms it (p=0.0002 anticonvulsant, p=0.0034 epilepsy, Fisher c0 vs "
                       f"rest p=0.0002/0.0007); k=5 was chosen after inspecting the spectrum and "
                       f"the clinical family has now been tested at two values of k, which the "
                       f"FDR does not account for; and anticonvulsants are known to alter gut "
                       f"microbiota, so the direction of causality is open.")
        figure_page(pdf, "Figure 10 | ASD-only SNF at the eigenvalue elbow (k=5)", [
            (R("integration", "snf", "asd_k5_network.png"), "a"),
            (R("integration", "snf", "asd_k5_ordination.png"), "b"),
            (R("integration", "snf", "asd_k5_scores.png"), "c"),
            (R("integration", "snf", "asd_k5_features.png"), "d"),
            (R("integration", "snf", "asd_k5_clinical.png"), "e"),
            (R("integration", "snf", "asd_k5_profile.png"), "f"),
        ], ncols=2, bottom=0.22, caption=k5_cap)

        # ---------- Figure 11 — SNF k=5 and epilepsy (moved from the metagenomics report) ---------- #
        ep_cap = (NOTE_SNF +
           "The ASD-only SNF solution cut at the eigenvalue elbow (k=5), examined "
                  "specifically against epilepsy. The clusters come from the omics alone — "
                  "epilepsy was never used to build them — so panel (a) is a fair test; panel "
                  "(b) is descriptive labelling; panel (c) is the non-circular taxon test. ")
        if eps is not None:
            v = eps.iloc[:, 0]
            ep_cap += (f"(a) Epilepsy and anticonvulsant use across the five clusters. Cluster "
                       f"c{v.get('target_cluster','?')} (n={v.get('n_target','?')}) carries "
                       f"{v.get('epilepsy_pct_target','?')}% epilepsy against "
                       f"{v.get('epilepsy_pct_rest','?')}% elsewhere. The enrichment is "
                       f"NOMINAL ONLY: chi-square across clusters p={v.get('chi2_p_across_clusters','?')}, "
                       f"c{v.get('target_cluster','?')} versus rest Fisher "
                       f"p={v.get('fisher_p_target','?')}, label-permutation "
                       f"p={v.get('permutation_p','?')}, and no clinical variable survives FDR "
                       f"at this k. (b) Taxa separating that cluster "
                       f"({v.get('n_taxa_cluster_q05','?')} at q<0.05, with in/out prevalence in "
                       f"the labels) — circular by construction, since the cluster was built "
                       f"from these taxa. (c) The honest test: each taxon against epilepsy "
                       f"directly, adjusted for age, sex and depth. "
                       f"{v.get('n_taxa_epilepsy_q05','?')} of 496 taxa pass FDR (smallest "
                       f"q={v.get('min_q_epilepsy','?')}). ROBUSTNESS WARNING, AND IT IS THE "
                       f"MAIN MESSAGE OF THIS FIGURE: the same pipeline run at three taxon "
                       f"filtering thresholds gives three different answers. At 250 taxa "
                       f"(prevalence >=10%) a 14-child cluster at 43% epilepsy, q=0.009; at 496 "
                       f"taxa (>=5%) an 18-child cluster at 22%, Fisher p=0.08, not significant; "
                       f"at 507 taxa (>=2.5%) an 18-child cluster at 33%, Fisher p=0.002. The "
                       f"cluster membership itself changes, not just the p-value. An effect "
                       f"that appears, disappears and reappears as a preprocessing threshold "
                       f"moves is not a stable finding, whichever threshold happens to be in "
                       f"use. Note also that the direct taxon-level test in (c) finds nothing "
                       f"at ANY threshold, so there is no taxon-level mechanism underwriting "
                       f"the cluster-level association. The interpretive summary on the next "
                       f"page states what this does and does not support clinically.")
        figure_page(pdf, "Figure 11 | SNF five-cluster solution and epilepsy", [
            (R("metagenomics", "snf_epilepsy", "epilepsy_by_cluster.png"), "a"),
            (R("metagenomics", "snf_epilepsy", "cluster_taxa.png"), "b"),
            (R("metagenomics", "snf_epilepsy", "taxa_vs_epilepsy.png"), "c"),
        ], ncols=2, bottom=0.28, caption=ep_cap)

        concl_path = R("metagenomics", "snf_epilepsy", "clinical_conclusion.txt")
        if os.path.exists(concl_path):
            with open(concl_path) as fh:
                lines = [ln.rstrip() for ln in fh.read().split("\n")]
            text_page(pdf, "Interpretive summary — SNF cluster and epilepsy", lines)

        # ============ AGE-GROUP-SPECIFIC MULTI-OMIC ANALYSIS ============ #
        # ---------- Figure 11 — HUMAnN per age group ---------- #
        pw_ps = _agg_txt(pw_perm_ag, lambda r: f"{r.age_group} p={r.PERMANOVA_p:.3f} (n={int(r.n)})")
        figure_page(pdf, "Figure 12 | Age-group HUMAnN functional analysis", [
            (R("metabolomics", "pw_beta_by_agegroup.png"), "a"),
            (R("metabolomics", "pw_differential_stratified.png"), "b"),
        ], ncols=1, bottom=0.12, caption=(
            "Functional pathways analysed within each developmental age group. (a) Per-stratum PCoA + "
            f"PERMANOVA on CLR pathway profiles: {pw_ps}. Unlike taxonomy, the functional difference is "
            "significant in the youngest band (0–7) and not in older bands. (b) CLR effect sizes of leading "
            "pathways across the cohort and each stratum (* q<0.05); no individual pathway survived FDR in "
            "any stratum, consistent with functional redundancy."))

        # ---------- Figure 12 — MOFA per age group ---------- #
        mofa_ps = _agg_txt(mofa_ag, lambda r: f"{r.age_group}: {r.best_factor} q={r.q_best:.3f} (n={int(r.n)})")
        figure_page(pdf, "Figure 13 | Age-group-specific MOFA2 integration", [
            (R("integration", "mofa", "mofa_agegroup.png"), "a"),
        ], ncols=1, bottom=0.12, caption=(
            "A separate MOFA2 model was trained within each age group on the two CLR omics blocks; panels "
            "show samples on the two most group-associated latent factors. Significance of the best "
            f"group-associated factor (Mann-Whitney, BH-FDR across factors): {mofa_ps}. Associations are "
            "nominal in the youngest and oldest bands but do not survive FDR, reflecting reduced power per "
            "stratum; variance explained per view is reported in mofa_agegroup_assoc.csv."))

        # ---------- Figure 13 — DIABLO per age group ---------- #
        dia_ps = _agg_txt(diablo_ag, lambda r: f"{r.age_group}: BER={r.BER:.2f}, perm p={r.perm_p:.3f} (n={int(r.n)})")
        figure_page(pdf, "Figure 14 | Age-group-specific DIABLO supervised integration", [
            (R("integration", "diablo", "diablo_age_1.png"), "a"),
            (R("integration", "diablo", "diablo_age_2.png"), "b"),
            (R("integration", "diablo", "diablo_age_3.png"), "c"),
        ], ncols=1, bottom=0.12, caption=(
            "A DIABLO (block sPLS-DA, Y=group) model was fitted within each age group (a: 0–7, b: 8–12, "
            "c: 13+). Statistical significance per group (cross-validated balanced error rate BER, and a "
            f"199-fold label-permutation p-value on the multi-omic AUC): {dia_ps}. Multi-omic discrimination "
            "is significant in middle childhood (8–12) and a trend at 13+, mirroring the taxonomic PERMANOVA "
            "and confirming the ASD signal is strongest in mid-childhood."))

        # ---------- Figure 16 — autism-only MOFA2 ---------- #
        figure_page(pdf, "Figure 15 | Autism-only MOFA2 (factor–symptom structure)", [
            (R("integration", "mofa", "mofa_autism.png"), "a"),
        ], ncols=1, bottom=0.14, caption=(
            "MOFA2 retrained on the autism samples only (two CLR omics blocks). Left: variance explained "
            "per factor per view. Right: Spearman correlation of each latent factor with age, sex and the "
            "ASD symptom scores (SSDS/SDQ/GIRBI), which are available only within autism — this is the "
            "meaningful within-group use of the scores, linking multi-omic factors to symptom dimensions "
            "(group-prediction outputs are omitted as the subset is single-class)."))

        # ---------- 10. synthesis ---------- #
        text_page(pdf, "Synthesis & conclusions", [
            "CONVERGENT SIGNAL",
            f"  * Microbiome composition differs by group (PERMANOVA significant);",
            f"    CLR-LM {n_sig_taxa} and DESeq2 {n_deseq} differential taxa, the latter",
            f"    of which {n_patric_conf} are PATRIC database-confirmed disease-associated",
            f"    species ({patric_dir}; leading by padj: {patric_eg}).",
            f"    {n_patric_oral} of the {n_patric_conf} are oral/upper-respiratory taxa.",
            f"    Only {n_flag_conf}/{n_flag_tot} offline genus-flags were PATRIC-confirmed.",
            f"  * Functional pathways: {n_sig_path} at q<0.05, all archaeal/methanogenesis and",
            "    only after depth adjustment - the taxonomy restated, not new signal.",
            "  * Predictive models give modest, concordant accuracy: clinical L1-logistic",
            (f"    AUC~{logreg_v['AUC']:.2f}, XGBoost-on-MOFA-factors AUC~{xgb_v['AUC']:.2f},"
             if (logreg_v is not None and xgb_v is not None) else "    (see metrics),"),
            "    DIABLO CV error ~0.4 — groups overlap substantially in omics space.",
            "  * Microbiome and function are tightly coupled (significant Mantel). SNF",
            "    recovers one small, autism-enriched sample cluster (chi-square p<0.01) on a",
            "    background of largely shared co-abundance structure (limited rewiring).",
            "  * Age-stratified (0-7/8-12/13+): composition differs most in middle",
            f"    childhood (8-12); group×age interaction significant for {n_int_mg} taxa,",
            "    so the ASD effect is age-consistent in direction, stage-varying in size.",
            "  * Per-age-group integration: DIABLO multi-omic separation is significant in",
            f"    8-12 (permutation p={p_diablo_812:.3f}); taxonomic PERMANOVA at 8-12 p={p_metag_812:.3f}",
            f"    (borderline). HUMAnN function instead differs most at 0-7 (PERMANOVA p={p_func_07:.3f})",
            "    — taxonomy and function peak at different developmental ages.",
            "",
            "ROBUSTNESS",
            "  * All differential results age/sex-adjusted and FDR-controlled; groups",
            "    are age-balanced, so findings are not age artifacts.",
            "",
            "LIMITATIONS",
            "  * Two differential methods shown: CLR linear models (conservative) and",
            "    DESeq2 (count-based, sensitive to rare taxa with large fold changes).",
            "  * Pathogen hits validated against the live PATRIC/BV-BRC database via the",
            "    curated `disease` field; confirms overt pathogens, conservative for opportunists.",
            "  * Clinical scores autism-only -> within-autism sPLS is exploratory (n~95).",
            "  * 'Metabolomics' is functional-pathway data, not metabolites.",
            "",
            "RECOMMENDED NEXT STEPS",
            f"  * Confirm the PATRIC-validated species ({patric_eg})",
            "    by qPCR/culture; collect control",
            "    questionnaires for 3-block integration; verify K19/K23 ages at source.",
        ])

        # ============ APPENDIX: ASD-only 3-block MOFA2 (all modalities) ============ #
        r2 = read_csv(R("integration", "mofa", "mofa_asd3_variance.csv"), index_col=0)
        tot = r2.sum(axis=1).round(1).to_dict() if r2 is not None else {}
        text_page(pdf, "Appendix — ASD-only 3-block MOFA2 (metagenomics + pathways + clinical)", [
            "A separate MOFA2 model was trained on the AUTISM samples only (n=99),",
            "now integrating ALL THREE modalities as blocks:",
            "  * metagenomics (250 taxa, CLR)",
            "  * functional pathways (HUMAnN, CLR)",
            "  * clinical symptom scores (22 SSDS/SDQ/GIRBI dimensions)",
            "mofapy2 natively handles the ~17% missing entries in the clinical block.",
            "",
            "HOW TO READ THESE PAGES",
            "  * MOFA factors are latent axes of variation shared across the blocks.",
            "  * 'Importance' of a factor = the % variance it explains in each view",
            "    (next page). A factor loading on >1 view is a shared multi-omic axis;",
            "    one loading on a single view is modality-specific.",
            "",
            f"TOTAL VARIANCE EXPLAINED PER VIEW: " +
            ", ".join(f"{k} {v}%" for k, v in tot.items()),
            "NOTE: the clinical block is small (22 features) so its % variance is high;",
            "compare factors WITHIN a view, not across views.",
        ])

        figure_page(pdf, "Appendix Fig A1 | ASD 3-block MOFA — factor importance (variance explained)", [
            (R("integration", "mofa", "mofa_asd3_variance.png"), "a"),
        ], ncols=1, bottom=0.30, caption=(
            "Percent variance each MOFA factor explains in each of the three views (left; the factor "
            "importance) and per-view totals (right). Factors with non-trivial variance in BOTH an omics "
            "view AND the clinical view are candidate microbiome/function↔symptom axes; factors confined to "
            "one view capture modality-specific structure."))

        figure_page(pdf, "Appendix Fig A2 | ASD 3-block MOFA — factor vs covariates & symptom scores", [
            (R("integration", "mofa", "mofa_asd3_association.png"), "a"),
        ], ncols=1, bottom=0.24, caption=(
            "Spearman correlation of each factor with age, sex and every ASD symptom score "
            "(SSDS/SDQ/GIRBI). This identifies which latent axis tracks which clinical dimension. Because "
            "the symptom scores are themselves a block in this model, factor–score correlations are partly "
            "by construction; age and sex are external and thus the informative confound checks — a factor "
            "correlating with age/sex is a nuisance axis rather than a symptom axis."))

        # ============ APPENDIX: extra Chen-parity analyses ============ #
        gf = read_csv(R("genefamilies", "genefamilies_differential.csv"), index_col=0)
        n_gf = int((gf["qval"] < 0.05).sum()) if gf is not None else 0
        n_gf_tot = len(gf) if gf is not None else 0
        figure_page(pdf, "Appendix Fig B | Gene-family (UniRef90) differential abundance", [
            (R("genefamilies", "genefamilies_volcano.png"), "a"),
            (R("genefamilies", "genefamilies_top.png"), "b"),
        ], ncols=2, bottom=0.18, caption=(
            "The gene/enzyme functional layer analysed by Chen et al., here at the HUMAnN UniRef90 "
            f"gene-family level ({n_gf_tot} prevalent genes tested; the UniRef90->EC utility map was "
            "unreachable offline, so features remain gene families rather than named enzymes). "
            "(a) Volcano of per-gene CLR linear models (~group+age+sex, BH-FDR); "
            f"{n_gf} gene families significant at q<0.05 (red ↑autism, blue ↑control) — comparable in "
            "magnitude to the 213 differential genes Chen reported. (b) Top differential gene families by "
            "effect size. This shows the group signal extends from taxa/pathways down to the gene level. "
            "Full table: results/genefamilies/genefamilies_differential.csv."))

        figure_page(pdf, "Appendix Fig C | Species contributions to top differential pathways", [
            (R("metabolomics", "pathway_species_contrib.png"), "a"),
        ], ncols=1, bottom=0.14, caption=(
            "Host-microbe functional attribution using HUMAnN's per-species stratification: for the six "
            "most differential pathways, the mean stratified abundance of the top contributing species is "
            "shown for autism (lavender) vs control (green). This reveals WHICH taxa drive each pathway "
            "difference — e.g. the factor-420 / CDP-archaeol / archaeal pathways are contributed by "
            "Methanobrevibacter, consistent with the methanogen enrichment in the taxonomic analysis, "
            "linking the taxonomic and functional findings mechanistically."))

    log.info("multi-omics report written -> %s", os.path.relpath(OUT_PDF, C.ROOT))

    # also export the clean relevance network as a standalone figure (for the manuscript)
    fig, ax = plt.subplots(figsize=(7, 8))
    draw_relevance_network(ax)
    net_png = R("integration", "diablo", "relevance_network_clean.png")
    fig.savefig(net_png, dpi=200, bbox_inches="tight"); plt.close(fig)
    log.info("relevance network exported -> %s", os.path.relpath(net_png, C.ROOT))


if __name__ == "__main__":
    main()
