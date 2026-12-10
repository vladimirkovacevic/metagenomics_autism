"""Export the differential-abundance and WGCNA result tables to Excel workbooks.

Produces two files under data/:

  diff_taxa.xlsx
    README            what each sheet is, and the filters behind it
    CLR_LM            CLR linear model, every tested taxon
    DESeq2            DESeq2, every tested taxon
    ALDEx2         ALDEx2, every tested taxon
    *_significant     the q<0.05 subset of each of the three
    Union_significant taxa called by at least one method, with each method's verdict
    Overlap_summary   the set intersections drawn in the overlap figure
    Overlap_<set>     one sheet per intersection, with members
    Exclusive_taxa    the group-exclusive rare taxa table (the figure's table panel)
    PATRIC_pathogens  differential taxa carrying a curated PATRIC disease record

  wgcna.xlsx
    README
    <tag>_module_trait_r / _p / _q   the module-trait heatmap panels as tables
    <tag>_modules                    which taxon belongs to which module
    <tag>_module_sizes               taxa per module
    <tag>_hub_taxa                   highest-kME taxa per module

  methanogen.xlsx
    README
    Carriage_by_sample   one row per child: carriage call, strains detected,
                         total Methanobrevibacter concentration and reads
    Concentration_pct    samples x strains, relative abundance as % (Figure 6 panel b
                         as numbers rather than filled cells)
    Concentration        the same, as the raw Bracken relative-abundance fraction
    Reads                the same, as Bracken read counts
    Strain_inventory     per-strain prevalence and whether it clears the filter
    Carriage_by_ageband  carriers per developmental band, per group
    Carriage_summary     the headline carriage statistics

Output -> data/
"""
from __future__ import annotations

import os

import numpy as np
import pandas as pd

import mm_common as C
from mm_preprocess import (MIN_READS, MIN_READ_PREV,
                           SNF_PREVALENCE as SNF_PREV, SNF_MIN_MEAN_ABUND as SNF_AB)

log = C.get_logger("export_tables")
DIFF_XLSX = os.path.join(C.DATA, "diff_taxa.xlsx")
WGCNA_XLSX = os.path.join(C.DATA, "wgcna.xlsx")
METH_XLSX = os.path.join(C.DATA, "methanogen.xlsx")
GIRBI_XLSX = os.path.join(C.DATA, "methano_GIRBI.xlsx")
GENUS = "Methanobrevibacter"


def _read(*parts, **kw):
    p = os.path.join(C.RESULTS, *parts)
    return pd.read_csv(p, **kw) if os.path.exists(p) else None


def _sheet(xl, name, df, index=False):
    """Write a sheet, truncating the name to Excel's 31-character limit."""
    if df is None or len(df) == 0:
        return 0
    df.to_excel(xl, sheet_name=name[:31], index=index)
    return len(df)


def export_diff():
    rows_readme = []
    clr = _read("metagenomics", "differential_abundance.csv", index_col=0)
    if clr is not None:
        clr = clr.rename_axis("taxon").reset_index().sort_values("qval")
    des = _read("metagenomics", "deseq2_results.csv")
    if des is not None:
        des = des.sort_values("padj")
    anc = _read("metagenomics", "aldex2", "aldex2_results.csv")
    if anc is not None:
        anc = anc.sort_values("qval")
    ov = _read("metagenomics", "taxa_overlap.csv")
    exc = _read("metagenomics", "exclusive", "exclusive_taxa.csv")
    pat = _read("metagenomics", "pathogen_validation.csv")
    deseq_ann = _read("metagenomics", "deseq2_pathogen_annotated.csv")

    with pd.ExcelWriter(DIFF_XLSX, engine="openpyxl") as xl:
        xl.book.create_sheet("README")        # placeholder, filled last

        n_clr = _sheet(xl, "CLR_LM", clr)
        n_des = _sheet(xl, "DESeq2", des)
        n_anc = _sheet(xl, "ALDEx2", anc)
        s_clr = _sheet(xl, "CLR_LM_significant",
                       clr[clr["qval"] < 0.05] if clr is not None else None)
        s_des = _sheet(xl, "DESeq2_significant",
                       des[des["padj"] < 0.05] if des is not None else None)
        s_anc = _sheet(xl, "ALDEx2_significant",
                       anc[anc["qval"] < 0.05] if anc is not None else None)
        # ---- union: every taxon called by at least one of the three ---- #
        # Joined on the normalised name (mm_common.norm_taxon), the same key the
        # overlap figure uses, because the R outputs can encode species names with
        # dots where the Python output uses spaces.
        def _sig(df, col, thr=0.05, flag=None):
            if df is None:
                return pd.DataFrame()
            d = df[df[flag].astype(bool)] if flag and flag in df.columns else df[df[col] < thr]
            return d.copy()

        parts = {
            "CLR_LM": (_sig(clr, "qval"), "coef_group", "qval", None),
            "DESeq2": (_sig(des, "padj"), "log2FoldChange", "padj", None),
            "ALDEx2": (_sig(anc, "qval"), "lfc", "qval", None),
        }
        rows, disp = {}, {}
        for meth, (d, eff, qc, extra) in parts.items():
            for r in d.itertuples():
                key = C.norm_taxon(r.taxon)
                disp.setdefault(key, str(r.taxon))
                row = rows.setdefault(key, {})
                row[f"{meth}_sig"] = True
                row[f"{meth}_effect"] = getattr(r, eff, None)
                row[f"{meth}_q"] = getattr(r, qc, None)
                if extra:
                    row[f"{meth}_{extra}"] = getattr(r, extra, None)
        union = None
        if rows:
            union = pd.DataFrame.from_dict(rows, orient="index")
            for meth in parts:
                union[f"{meth}_sig"] = union.get(f"{meth}_sig", False).fillna(False).astype(bool)
            union.insert(0, "taxon", [disp[k] for k in union.index])
            union.insert(1, "n_methods", union[[f"{m}_sig" for m in parts]].sum(axis=1))
            effs = union[[f"{m}_effect" for m in parts]]
            # do the methods that called it agree on the direction of the effect?
            union.insert(2, "direction", np.where(
                effs.gt(0).sum(axis=1).eq(union["n_methods"]), "up in autism",
                np.where(effs.lt(0).sum(axis=1).eq(union["n_methods"]), "up in control",
                         "DISAGREE")))
            union.insert(3, "provenance_flag", [C.taxon_flag(t) for t in union["taxon"]])
            union["min_q"] = union[[f"{m}_q" for m in parts]].min(axis=1)
            union = (union.sort_values(["n_methods", "min_q"], ascending=[False, True])
                          .reset_index(drop=True))
        n_union = _sheet(xl, "Union_significant", union)
        n_two = _sheet(xl, "Two_or_more_methods",
                       union[union["n_methods"] >= 2] if union is not None else None)
        n_ann = _sheet(xl, "Taxa_annotation", pd.DataFrame(
            C.TAXA_ANNOTATION, columns=["functional_group", "taxon", "description",
                                        "asd_literature"]))
        if union is not None:
            nm = union["n_methods"].value_counts().to_dict()
            log.info("union of significant taxa: %d (3 methods: %d, 2: %d, 1: %d); "
                     "direction disagreements: %d", n_union, nm.get(3, 0), nm.get(2, 0),
                     nm.get(1, 0), int((union["direction"] == "DISAGREE").sum()))

        rows_readme += [
            ("CLR_LM", f"CLR linear model ~group+age+sex+log_depth; {n_clr} taxa tested"),
            ("DESeq2", f"DESeq2 negative binomial ~age+sex+group; {n_des} taxa tested"),
            ("ALDEx2", f"ALDEx2 ~age+sex+group; {n_anc} taxa tested"),
            ("CLR_LM_significant", f"{s_clr} taxa at q<0.05"),
            ("DESeq2_significant", f"{s_des} taxa at padj<0.05"),
            ("ALDEx2_significant", f"{s_anc} taxa at BH q<0.05"),
            ("Taxa_annotation",
             f"{n_ann} literature annotations for the taxa shared by the CLR linear model and "
             f"DESeq2, grouped by function. The asd_literature column records what is and is NOT "
             f"published: none of the 14 has a species-level autism association, and the "
             f"genus-level claims that exist are either contradictory or point the other way. "
             f"Provenance and plausible function only - not independent support."),
            ("Two_or_more_methods",
             f"{n_two} taxa called by AT LEAST TWO of the three methods - the same columns as "
             f"Union_significant, restricted to the cross-method agreement tier. This is the "
             f"set to prefer over any single method's list: the three differ widely on identical "
             f"input, so agreement between two of them is a stronger filter than one method's "
             f"q-value."),
            ("Union_significant",
             f"{n_union} taxa called by AT LEAST ONE of the three methods - the union, not the "
             f"intersection. n_methods says how many called it; <METHOD>_sig / _effect / _q give "
             f"each method's verdict, effect size and q-value (blank where that method did not "
             f"call it); direction flags whether the calling methods agree on the sign, and "
             f"DISAGREE marks the ones that do not; provenance_flag carries the "
             f"{C.CONTAMINANT_MARK}/{C.ORAL_MARK} marks. Sorted by n_methods then by the smallest "
             f"q. Effect sizes are NOT on one scale: CLR_LM is a CLR coefficient, DESeq2 is "
             f"log2 fold change and ALDEx2 is its own log fold change, so compare signs "
             f"across methods and magnitudes only within a method."),
        ]

        # ---- the intersections drawn in the overlap figure ---- #
        if ov is not None:
            _sheet(xl, "Overlap_summary",
                   ov.assign(n_members=ov["members"].fillna("").apply(
                       lambda x: 0 if not x else len(x.split("; ")))))
            rows_readme.append(("Overlap_summary",
                                "set intersections as drawn in the overlap figure"))
            for _, r in ov.iterrows():
                raw = r["members"]
                members = ([] if pd.isna(raw)
                           else [m.strip() for m in str(raw).split(";") if m.strip()])
                nm = ("Ovl_" + str(r["overlap"])
                      .replace("∩", "_and_").replace("(", "_").replace(")", "")
                      .replace("/", "_").replace("\\", "_").replace("*", "")
                      .replace("[", "").replace("]", "").replace(":", "")
                      .replace(" ", "_"))
                if _sheet(xl, nm, pd.DataFrame({"taxon": members})):
                    rows_readme.append((nm[:31], f"{len(members)} taxa in '{r['overlap']}'"))

        # ---- figure 6C: group-exclusive rare taxa ---- #
        if _sheet(xl, "Exclusive_taxa", exc):
            rows_readme.append(("Exclusive_taxa",
                                f"{len(exc)} taxa present in ONE group only, at <=3% of that "
                                f"group's samples; from the UNFILTERED 3205-taxon table"))

        # ---- PATRIC: differential taxa with a curated disease record ---- #
        pat_sheet = None
        if pat is not None:
            pat_sheet = pat.copy()
            conf_col = next((c for c in pat_sheet.columns
                             if "confirm" in c.lower() or "disease" in c.lower()), None)
            if conf_col is not None and pat_sheet[conf_col].dtype == bool:
                pat_sheet = pat_sheet.sort_values(conf_col, ascending=False)
        elif deseq_ann is not None and "is_pathogen" in deseq_ann.columns:
            pat_sheet = deseq_ann[deseq_ann["is_pathogen"]]
        if pat_sheet is not None and "patric_status" in pat_sheet.columns:
            pat_sheet = pat_sheet.copy()
            pat_sheet.insert(
                1, "PATRIC_disease_confirmed",
                pat_sheet["patric_status"].astype(str).str.contains("confirm", case=False))
            pat_sheet = pat_sheet.sort_values(
                ["PATRIC_disease_confirmed", "padj"], ascending=[False, True])
        if _sheet(xl, "PATRIC_pathogens", pat_sheet):
            rows_readme.append(("PATRIC_pathogens",
                                "DESeq2-significant taxa queried against BV-BRC/PATRIC; a taxon "
                                "counts as disease-confirmed when >=1 genome carries a curated "
                                "disease annotation. NOTE: this inherits DESeq2's liberal "
                                "calling and is a SCREEN, not a confirmed pathogen set."))

        # ---- README, written last so it carries the real counts ---- #
        readme = pd.DataFrame(rows_readme, columns=["sheet", "contents"])
        hdr = pd.DataFrame({
            "sheet": ["# diff_taxa.xlsx", "# filtering", "# note", "# note", "# note", ""],
            "contents": [
                "Differential-abundance results, one tool per sheet.",
                f"All three tools run on an IDENTICAL filtered set: >={MIN_READS} reads in "
                f">={MIN_READ_PREV*100:g}% of samples.",
                "DESeq2 is the most liberal of the three even on identical input; "
                "negative-binomial models are anti-conservative on sparse counts.",
                "The cross-method intersection is the robust set, not any single tool.",
                f"SNF-based figures use a different, stricter filter "
                f"(>={SNF_PREV*100:g}% / >={SNF_AB:g}) and are NOT in this workbook.",
                ""]})
        pd.concat([hdr, readme], ignore_index=True).to_excel(
            xl, sheet_name="README", index=False)
        xl.book.move_sheet("README", offset=-len(xl.book.sheetnames) + 1)
    log.info("wrote %s (%d sheets)", os.path.relpath(DIFF_XLSX, C.ROOT),
             len(pd.ExcelFile(DIFF_XLSX).sheet_names))


def export_wgcna():
    rows_readme = []
    with pd.ExcelWriter(WGCNA_XLSX, engine="openpyxl") as xl:
        xl.book.create_sheet("README")
        for tag, label in [("all", "all samples"), ("asd", "ASD subset")]:
            for kind, desc in [("cor", "correlation coefficient"),
                               ("p", "RAW p-value (not corrected)"), ("q", "BH-FDR q")]:
                df = _read("metagenomics", "wgcna", f"{tag}_module_trait_{kind}.csv",
                           index_col=0)
                if df is not None:
                    df = df.rename_axis("module").reset_index()
                nm = f"{tag}_module_trait_{kind}"
                if _sheet(xl, nm, df):
                    rows_readme.append((nm, f"module-trait {desc}, {label} "
                                            f"(the heatmap panel of the WGCNA figure)"))
            mods = _read("metagenomics", "wgcna", f"{tag}_modules.csv")
            if _sheet(xl, f"{tag}_modules", mods):
                rows_readme.append((f"{tag}_modules",
                                    f"which module each taxon belongs to, {label}; "
                                    f"'grey' = assigned to no module"))
                sizes = (mods.groupby("module").size().rename("n_taxa")
                         .sort_values(ascending=False).reset_index())
                _sheet(xl, f"{tag}_module_sizes", sizes)
                rows_readme.append((f"{tag}_module_sizes", f"taxa per module, {label}"))
            rk = _read("metagenomics", "wgcna", f"{tag}_trait_ranking.csv")
            if _sheet(xl, f"{tag}_trait_ranking", rk):
                rows_readme.append((f"{tag}_trait_ranking",
                                    f"every trait ranked by its strongest module, {label}: "
                                    f"the module it pairs best with, that pair's rho, its RAW "
                                    f"p and its BH-FDR q. The heatmap panel prints the raw p "
                                    f"under each cell; only q judges significance."))
            hubs = _read("metagenomics", "wgcna", f"{tag}_hub_taxa.csv")
            if _sheet(xl, f"{tag}_hub_taxa", hubs):
                rows_readme.append((f"{tag}_hub_taxa",
                                    f"highest-kME (most central) taxa per module, {label}"))
        hdr = pd.DataFrame({
            "sheet": ["# wgcna.xlsx", "# method", "# filter", "# caution", ""],
            "contents": [
                "Adapted WGCNA co-abundance modules on CLR taxa.",
                f"Signed-hybrid network, biweight midcorrelation, minimum module size 8.",
                f"FILTER: WGCNA runs on the STRICT taxon set (prevalence >={SNF_PREV*100:g}%, "
                f"mean relative abundance >={SNF_AB:g}), the same one SNF uses - NOT the "
                f"relaxed >={MIN_READS}-reads-in->={MIN_READ_PREV*100:g}% set used for the differential tests in "
                f"diff_taxa.xlsx. Co-abundance correlations between taxa that are zero in "
                f">90% of samples are driven by the shared zeros rather than by co-variation.",
                "Module-trait p-values are per cell and UNCORRECTED, and that is what "
                "the heatmap panel prints under each cell. The q sheets carry the BH-FDR "
                "correction across the whole module x trait grid; judge significance by "
                "those. The ASD run correlates every clinical variable with Spearman, so "
                "its grid is large and the gap between p and q is correspondingly wide.",
                ""]})
        pd.concat([hdr, pd.DataFrame(rows_readme, columns=["sheet", "contents"])],
                  ignore_index=True).to_excel(xl, sheet_name="README", index=False)
        xl.book.move_sheet("README", offset=-len(xl.book.sheetnames) + 1)
    log.info("wrote %s (%d sheets)", os.path.relpath(WGCNA_XLSX, C.ROOT),
             len(pd.ExcelFile(WGCNA_XLSX).sheet_names))


def export_methanogen():
    """Figure 6 panel b as a table: every child, every strain, with the values.

    The figure fills a cell when a strain is present; this is the same matrix
    with the numbers behind each cell, so a carriage call can be checked and a
    reader can apply their own threshold. Two quantities are given because they
    answer different questions. Bracken READS are what the detection filter is
    defined on, so they are what decides carriage. Relative ABUNDANCE is the
    concentration, which is what a reader comparing against another cohort
    needs; it is Bracken's fraction of classified reads, given both as a
    fraction and as a percentage.

    Strain columns are in the figure's order (most prevalent first) and the row
    order is the figure's too: carriers first, by how many strains they carry,
    autism before control.
    """
    inv = _read("metagenomics", "methanogen", "carriage_overview.csv")
    if inv is None:
        log.warning("no carriage_overview.csv -- run mg_methanogen_overview.py first; "
                    "skipping methanogen.xlsx")
        return
    mg = pd.read_csv(os.path.join(C.DATA, "metagenomics.tsv"), sep="\t", index_col=0)
    cov = pd.read_csv(os.path.join(C.PRE, "covariates.tsv"), sep="\t", index_col=0)
    mg = mg.loc[[s for s in mg.index if s in cov.index]]
    cov = cov.loc[mg.index]
    cnt = pd.read_csv(os.path.join(C.PRE, "metagenomics_counts.tsv"),
                      sep="\t", index_col=0).T.reindex(index=mg.index)

    # Both identifiers in every sheet: the Novogen sample id the omics files use,
    # and the clinical code the patient database uses. Where a sample has no
    # clinical record at all (five controls), the code is still known from the
    # Sifrarnik register, so the link is shown and only the record is absent.
    clin_id = pd.Series(dtype=object)
    cpath = os.path.join(C.DATA, "clinical.tsv")
    if os.path.exists(cpath):
        cl = pd.read_csv(cpath, sep="\t", index_col=0, dtype=str)
        if "Šifra" in cl.columns:
            clin_id = cl["Šifra"]
    try:
        import harmonization as _H
        reg = _H.load_mapping()
    except Exception as exc:                       # register is optional here
        log.warning("Sifrarnik register unavailable (%s); clinical_id left blank "
                    "for samples without a clinical record", exc)
        reg = {}
    n_from_reg = 0

    def _clin(sample):
        v = clin_id.get(sample)
        if isinstance(v, str) and v.strip():
            return v
        return reg.get(sample, "")

    sp = inv["species"].tolist()
    keep = inv.loc[inv["passes_filter"], "species"].tolist()
    rel = mg.reindex(columns=sp).fillna(0.0)
    reads = cnt.reindex(columns=sp).fillna(0.0)
    pres = rel > 0
    carr = rel[keep].sum(axis=1) > 0
    is_asd = cov["group"].astype(str) == "autism"
    order = sorted(rel.index, key=lambda s: (not bool(carr[s]), -int(pres.loc[s].sum()),
                                             0 if bool(is_asd[s]) else 1, s))
    rel, reads, pres = rel.loc[order], reads.loc[order], pres.loc[order]
    cv = cov.loc[order]

    clin_col = [_clin(x) for x in order]
    n_from_reg = sum(1 for x, c in zip(order, clin_col)
                     if c and not isinstance(clin_id.get(x), str))
    per = pd.DataFrame({
        "sample_id": order,
        "clinical_id": clin_col,
        # Whether that code came from the clinical database or only from the
        # register. The two forms also look different ("2024-kk210" vs "kk210"),
        # but a reader should not have to infer it from the spelling.
        "has_clinical_record": [isinstance(clin_id.get(x), str) for x in order],
        "group": cv["group"].values,
        "age": cv["age"].values,
        "sex": cv["sex"].values,
        "age_group": cv["age_group"].values,
        "carriage": carr.loc[order].astype(int).values,
        "n_strains_detected": pres.sum(axis=1).values,
        "n_qualifying_strains_detected": pres[keep].sum(axis=1).values,
        "concentration_pct": 100 * rel[keep].sum(axis=1).values,
        "concentration_fraction": rel[keep].sum(axis=1).values,
        "concentration_pct_all_10_strains": 100 * rel.sum(axis=1).values,
        "reads": reads[keep].sum(axis=1).astype(int).values,
        "reads_all_10_strains": reads.sum(axis=1).astype(int).values,
        "sequencing_depth": cv["depth"].values,
    })

    def _matrix(df, scale=1.0, as_int=False):
        out = df * scale
        if as_int:
            out = out.round().astype(int)
        out.insert(0, "clinical_id", clin_col)
        out.insert(1, "group", cv["group"].values)
        out.insert(2, "carriage", carr.loc[order].astype(int).values)
        return out.rename_axis("sample_id").reset_index()

    band = _read("metagenomics", "methanogen", "carriage_by_ageband.csv")
    stats = _read("metagenomics", "methanogen", "methanogen_stats.csv")

    rows_readme = []
    with pd.ExcelWriter(METH_XLSX, engine="openpyxl") as xl:
        xl.book.create_sheet("README")
        _sheet(xl, "Carriage_by_sample", per)
        rows_readme.append(("Carriage_by_sample",
                            "One row per child, under BOTH identifiers: sample_id is the "
                            "Novogen id the omics files use, clinical_id is the code in the "
                            "patient database. 'carriage' is the Figure 6c definition: 1 if "
                            f"the sum over the {len(keep)} qualifying strains is above zero. "
                            "'concentration' columns sum those strains only; the "
                            "'all_10_strains' columns add the five that fail the filter."))
        _sheet(xl, "Concentration_pct", _matrix(rel, 100.0))
        rows_readme.append(("Concentration_pct",
                            "Samples x strains, relative abundance as a PERCENTAGE of "
                            "classified reads. This is Figure 6 panel b with the value in each "
                            "cell instead of a filled square. 0 means no reads of that strain."))
        _sheet(xl, "Concentration", _matrix(rel))
        rows_readme.append(("Concentration",
                            "The same matrix as the raw Bracken relative-abundance fraction "
                            "(0-1), for calculations that should not carry a factor of 100."))
        _sheet(xl, "Reads", _matrix(reads, as_int=True))
        rows_readme.append(("Reads",
                            "The same matrix as Bracken read counts. The detection filter is "
                            f"defined on these: a strain is kept if it reaches {MIN_READS} "
                            f"reads in at least {MIN_READ_PREV*100:g}% of samples."))
        _sheet(xl, "Strain_inventory", inv)
        rows_readme.append(("Strain_inventory",
                            f"The {len(sp)} Methanobrevibacter strains Bracken reports, with "
                            "prevalence, carriers per group, and whether each clears the "
                            f"filter. {len(keep)} do and define carriage."))
        if _sheet(xl, "Carriage_by_ageband", band):
            rows_readme.append(("Carriage_by_ageband",
                                "Carriers per developmental band in each group, with a Fisher "
                                "exact test per band."))
        if _sheet(xl, "Carriage_summary", stats):
            rows_readme.append(("Carriage_summary",
                                "The headline carriage statistics: prevalence per group, "
                                "unadjusted Fisher test and the age/sex/depth-adjusted "
                                "logistic model."))

        readme = pd.DataFrame(rows_readme, columns=["sheet", "contents"])
        hdr = pd.DataFrame({
            "sheet": ["# methanogen.xlsx", "# units", "# units", "# carriage", "# note",
                      "# ids", ""],
            "contents": [
                "Methanobrevibacter per sample: the Figure 6 panel b matrix, with values.",
                "Concentration = Bracken relative abundance, the fraction of CLASSIFIED reads "
                "assigned to that strain. It is not cells per gram and not absolute abundance; "
                "shotgun metagenomics without a spike-in cannot give either.",
                "Reads = Bracken read counts, the quantity the detection filter is defined on.",
                f"carriage = 1 if the sum over the {len(keep)} qualifying strains is > 0. The "
                "call is unchanged for read thresholds from 50 down to 1, so it is not an "
                "artifact of where the threshold sits.",
                "Row order matches the figure: carriers first, by how many strains they carry, "
                "autism before control. Strain columns are most prevalent first.",
                "Every sheet carries both identifiers: sample_id (Novogen, used by the omics "
                "files) and clinical_id (the patient database code). Where the clinical "
                "database has no row for a sample, the code is taken from the Sifrarnik "
                "register instead and appears in its normalised ka/kk form; "
                "has_clinical_record in Carriage_by_sample says which is which.",
                ""]})
        pd.concat([hdr, readme], ignore_index=True).to_excel(
            xl, sheet_name="README", index=False)
        xl.book.move_sheet("README", offset=-len(xl.book.sheetnames) + 1)
    n_blank = sum(1 for c in clin_col if not c)
    log.info("wrote %s (%d sheets): %d samples x %d strains, %d carriers; clinical_id "
             "from the register for %d sample(s) without a clinical record, blank for %d",
             os.path.relpath(METH_XLSX, C.ROOT),
             len(pd.ExcelFile(METH_XLSX).sheet_names), len(order), len(sp),
             int(carr.sum()), n_from_reg, n_blank)


def export_methano_girbi():
    """Figure 6e as a table: the autistic carriers, their load and their GI items.

    Same shape as methanogen.xlsx -- one row per child under both identifiers,
    plus the drawn matrix with the numbers instead of the coloured cells, so
    every column of the figure can be traced back to a named child.

    The figure shows the load twice (unscaled on a log axis, and min-max scaled
    to 0-1) because the span is six orders of magnitude. Both are here, with
    the log10 in between, so a reader can reproduce either row. The GI items
    keep their missing values as blanks: they are never imputed, upstream or
    here.
    """
    per = _read("metagenomics", "methanogen", "methanogen_girbi.csv")
    items = _read("metagenomics", "methanogen", "methanogen_girbi_items.csv")
    if per is None or not len(per):
        log.warning("no methanogen_girbi.csv -- run mg_methanogen_overview.py first; "
                    "skipping methano_GIRBI.xlsx")
        return
    item_cols = [c for c in per.columns if items is not None and c in set(items["item"])]
    # The matrix as drawn: the 0-1 load row on top of the GI item rows, children
    # in the figure's column order (strongest carrier first).
    mat = per[["sample_id", "clinical_id", "group", "rank_by_load",
               "load_normalized_0_1"] + item_cols].copy()

    rows_readme = []
    with pd.ExcelWriter(GIRBI_XLSX, engine="openpyxl") as xl:
        xl.book.create_sheet("README")
        _sheet(xl, "Carrier_load_and_GI", per)
        rows_readme.append(("Carrier_load_and_GI",
                            "One row per autistic carrier, in the figure's column order "
                            "(highest load first). sample_id is the Novogen id the omics "
                            "files use, clinical_id is the code in the patient database. "
                            "Load columns: *_pct and *_fraction are the unscaled sum over "
                            "every methanogen taxon, *_qualifying_strains is the sum over "
                            "the five strains that define carriage, *_log10 is what the "
                            "statistics use, *_normalized_0_1 is the drawn row."))
        _sheet(xl, "Heatmap_matrix", mat)
        rows_readme.append(("Heatmap_matrix",
                            "Exactly the cells of Figure 6e: the 0-1 load row and the GI "
                            "item rows, as numbers. 1 = symptom present, 0 = absent, blank "
                            "= not asked (the grey cells; never imputed)."))
        if _sheet(xl, "GI_item_statistics", items):
            rows_readme.append(("GI_item_statistics",
                                "Per item: how many carriers answered it, how many "
                                "positively, and the Spearman of log10 load against it "
                                "with BH-FDR over the testable items. An item every child "
                                "answered the same way has no variation and no test."))

        readme = pd.DataFrame(rows_readme, columns=["sheet", "contents"])
        hdr = pd.DataFrame({
            "sheet": ["# methano_GIRBI.xlsx", "# selection", "# load", "# scaling",
                      "# missing", "# ids", ""],
            "contents": [
                "Figure 6e as a table: methanogen load against the GIRBI gastrointestinal "
                "items, child by child.",
                "Autistic children who carry methanogens, by the Figure 6c definition. "
                "Non-carriers are excluded because their load is structurally zero.",
                "Load = Bracken relative abundance summed over every methanogen taxon, i.e. "
                "the fraction of CLASSIFIED reads. It is not cells per gram and not absolute "
                "abundance. The qualifying strains are 99.99% of it in this cohort.",
                "The 0-1 column is min-max scaled on log10(load), not on the raw fraction: "
                "the load spans six orders of magnitude, and a linear 0-1 would place all "
                "but the top child in the bottom percent of the scale.",
                "Blank GI cells are unanswered items. They are left blank on purpose -- no "
                "value is imputed anywhere in this workbook, and every statistic in "
                "GI_item_statistics is computed on the children who answered that item.",
                "Both identifiers are in every sheet; where the clinical database has no row "
                "for a sample the code comes from the Sifrarnik register instead.",
                ""]})
        pd.concat([hdr, readme], ignore_index=True).to_excel(
            xl, sheet_name="README", index=False)
        xl.book.move_sheet("README", offset=-len(xl.book.sheetnames) + 1)
    log.info("wrote %s (%d sheets): %d carriers x %d GI items",
             os.path.relpath(GIRBI_XLSX, C.ROOT),
             len(pd.ExcelFile(GIRBI_XLSX).sheet_names), len(per), len(item_cols))


def main():
    export_diff()
    export_wgcna()
    export_methanogen()
    export_methano_girbi()


if __name__ == "__main__":
    main()
