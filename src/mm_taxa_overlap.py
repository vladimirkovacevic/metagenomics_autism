"""Overlap of ASD-associated differential taxa across the three methods.

Three-set comparison, all on the SAME filtered taxon set:
  A = CLR linear-model significant taxa (age/sex/depth-adjusted, q<0.05)
  D = ANCOM-BC2 significant taxa (q<0.05 AND passed_ss, i.e. diff_robust)
  C = DESeq2 significant taxa (padj<0.05)

The comparison against the 19 species of Chen et al. (Cell Rep Med 2025) was
removed: it set a cross-study literature overlap beside three within-study
method overlaps in one diagram, which invited reading the four regions as
comparable when they are not. Six of those 19 species were absent from this
dataset and could never overlap at all.

Species names normalised (dots/underscores/brackets/"Candidatus"/case) before
matching — the R outputs encode names with dots, so this matters. Produces a
3-set Venn with a side panel naming the intersections.
Output -> results/metagenomics/.
"""
from __future__ import annotations

import os
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from venn import venn

import mm_common as C

C.set_style()
log = C.get_logger("taxa_overlap")
OUT = os.path.join(C.RESULTS, "metagenomics")


def norm(n):
    n = re.sub(r"[\[\]]", "", str(n)).strip().lower()
    n = re.sub(r"[._]+", " ", n)
    n = re.sub(r"\s+", " ", n).strip()
    return n[11:] if n.startswith("candidatus ") else n


def main():
    da = pd.read_csv(os.path.join(OUT, "differential_abundance.csv"), index_col=0)
    A = da[da["qval"] < 0.05].index.tolist()
    de = pd.read_csv(os.path.join(OUT, "deseq2_results.csv"))
    Cset = de[de["padj"] < 0.05]["taxon"].tolist()
    mg = pd.read_csv(os.path.join(OUT, "ancombc", "ancombc2_results.csv"))
    # `robust` = q<0.05 AND passed_ss (ancombc2's pseudocount sensitivity check).
    # Taxa failing passed_ss are non-significant by the method's own definition.
    Dcol = "robust" if "robust" in mg.columns else None
    Dset = (mg[mg[Dcol].astype(bool)] if Dcol else mg[mg["qval"] < 0.05])["taxon"].tolist()

    disp = {}
    for x in Cset + A + Dset:
        disp.setdefault(norm(x), C.mark_taxon(x.replace("_", " ")))
    An, Cn, Dn = ({norm(x) for x in A}, {norm(x) for x in Cset}, {norm(x) for x in Dset})

    sets = {f"CLR-LM ({len(An)})": An, f"ANCOM-BC2 ({len(Dn)})": Dn,
            f"DESeq2 ({len(Cn)})": Cn}
    study3 = sorted(An & Cn & Dn)
    clr_anc = sorted(An & Dn)
    log.info("CLR-LM=%d ANCOM-BC2=%d DESeq2=%d | study3=%d CLR∩ANCOM-BC2=%d",
             len(An), len(Dn), len(Cn), len(study3), len(clr_anc))

    # Provenance tallies per method, for the figure footer and the caption.
    def _tally(names):
        # Test set membership, NOT substring presence in the marker: CONTAMINANT_MARK
        # is "*" and ORAL_MARK is "**", so `"*" in flag` was true for every oral
        # taxon and the contaminant tally silently included all of them.
        c = sum(1 for x in names if C.taxon_genus(x) in C.CONTAMINANT_GENERA)
        o = sum(1 for x in names if C.norm_taxon(x) in C.ORAL_SPECIES)
        return c, o
    tally = {"CLR-LM": _tally(A), "ANCOM-BC2": _tally(Dset), "DESeq2": _tally(Cset)}
    for m, (c, o) in tally.items():
        log.info("provenance flags, %s: %d contaminant-genus (*), %d oral (**)", m, c, o)
    pd.DataFrame([{"method": m, "n_sig": n, "n_contaminant_genus": c, "n_oral": o}
                  for m, n, (c, o) in [("CLR-LM", len(A), tally["CLR-LM"]),
                                       ("ANCOM-BC2", len(Dset), tally["ANCOM-BC2"]),
                                       ("DESeq2", len(Cset), tally["DESeq2"])]]).to_csv(
        os.path.join(OUT, "taxa_provenance_flags.csv"), index=False)
    tally_txt = "; ".join(f"{m} {c}/{n}" for m, n, c in
                          [("CLR-LM", len(A), tally["CLR-LM"][0]),
                           ("ANCOM-BC2", len(Dset), tally["ANCOM-BC2"][0]),
                           ("DESeq2", len(Cset), tally["DESeq2"][0])])

    fig = plt.figure(figsize=(13.5, 6.6))
    axv = fig.add_axes([0.0, 0.0, 0.6, 1.0]); axt = fig.add_axes([0.6, 0.02, 0.4, 0.96]); axt.axis("off")
    venn(sets, ax=axv, cmap=[C.CAT_PALETTE[0], C.CAT_PALETTE[1], C.CAT_PALETTE[2]],
         fontsize=12, legend_loc="upper left")
    axv.set_title("Overlap of ASD differential taxa across the three methods",
                  fontsize=18, fontweight="bold")

    def block(title, items, col):
        out = [(title, True, col)]
        out += [("  • " + disp.get(x, x), False, "black") for x in items] or [("  (none)", False, "grey")]
        return out
    import textwrap
    rows = []
    rows += block(f"All 3 methods (CLR∩DESeq2∩ANCOM-BC2, n={len(study3)}):", study3, C.SIG_UP)
    rows += [("", False, "black")]
    rows += block(f"CLR-LM ∩ ANCOM-BC2 (the two LMs, n={len(clr_anc)}):", clr_anc, C.CAT_PALETTE[0])
    rows += [("", False, "black"), ("PROVENANCE FLAGS", True, "black")]
    for w in textwrap.wrap(
            f"{C.CONTAMINANT_MARK} environmental / extraction-kit genus "
            f"({', '.join(sorted(C.CONTAMINANT_GENERA)).title()}). Bradyrhizobium is a "
            "classic reagent contaminant (Salter et al. 2014) and appears here as 47 "
            "congeneric species at 99% prevalence and 2.3e-4 mean abundance. No blank "
            "controls were sequenced, so these cannot be separated from genuine rare gut "
            f"members. Contaminant-genus hits per method: {tally_txt}.", 46):
        rows.append(("  " + w, False, "#8a6d3b"))
    rows += [("", False, "black")]
    for w in textwrap.wrap(
            f"{C.ORAL_MARK} oral / upper-respiratory taxon. These co-occur, so their joint "
            "enrichment in stool is one observation - an oralisation-of-the-gut pattern - "
            "rather than many independent gut findings.", 46):
        rows.append(("  " + w, False, "#31708f"))

    y = 0.99
    for text, bold, col in rows:
        axt.text(0.0, y, text, transform=axt.transAxes, fontsize=11.4, va="top",
                 fontweight="bold" if bold else "normal", color=col,
                 fontstyle="italic" if text.strip().startswith("•") else "normal")
        y -= 0.028
    pd.DataFrame({"overlap": ["study3(CLR∩DESeq2∩ANCOM-BC2)", "CLR∩ANCOM-BC2"],
                  "members": ["; ".join(disp.get(x, x) for x in s)
                              for s in [study3, clr_anc]]}).to_csv(
        os.path.join(OUT, "taxa_overlap.csv"), index=False)
    fig.savefig(os.path.join(OUT, "taxa_overlap_venn.png"), dpi=300, bbox_inches="tight")
    plt.close(fig)
    log.info("3-method taxa overlap figure written -> %s", os.path.relpath(OUT, C.ROOT))


if __name__ == "__main__":
    main()
