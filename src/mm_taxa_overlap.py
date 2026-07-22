"""Overlap of ASD-associated taxa: our CLR-LM & DESeq2 hits vs a published list.

Compares three taxon sets:
  A = CLR linear-model significant taxa (age/sex-adjusted, q<0.05)   [this study]
  B = 19 species reported by Chen et al. (Cell Rep Med 2025), "Integrative
      multi-omics ... autism
      spectrum disorder"                                            [literature]
  C = DESeq2 significant taxa (padj<0.05)                           [this study]

Species names are normalised (underscores, brackets, "Candidatus" prefix, case)
before matching. Produces a Nature-style 3-set Venn with a side panel naming the
members of every 2-of-3 and 3-of-3 overlap. Output -> results/metagenomics/.
"""
from __future__ import annotations

import os
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
import pandas as pd

import mm_common as C

C.set_style()
log = C.get_logger("taxa_overlap")
OUT = os.path.join(C.RESULTS, "metagenomics")

PAPER = ["Streptococcus_parasanguinis", "Phocaeicola_plebeius", "Alistipes_putredinis",
         "Prevotella_copri", "Anaerobutyricum_soehngenii", "Phocaeicola_coprocola",
         "Parabacteroides_merdae", "Bacteroides_faecis", "Clostridium_butyricum",
         "Veillonella_rogosae", "Alistipes_communis", "TM7_phylum_sp_oral_taxon_352",
         "Blautia_producta", "Klebsiella_pneumoniae", "Phocaeicola_massiliensis",
         "Barnesiella_intestinihominis", "Paraprevotella_clara", "Phocaeicola_coprophilus",
         "Klebsiella_quasipneumoniae"]


def norm(n):
    n = re.sub(r"[\[\]]", "", str(n)).strip().lower().replace("_", " ")
    n = re.sub(r"\s+", " ", n)
    return n[11:] if n.startswith("candidatus ") else n


def main():
    da = pd.read_csv(os.path.join(OUT, "differential_abundance.csv"), index_col=0)
    A = da[da["qval"] < 0.05].index.tolist()
    de = pd.read_csv(os.path.join(OUT, "deseq2_results.csv"))
    Cset = de[de["padj"] < 0.05]["taxon"].tolist()
    universe = set(norm(x) for x in de["taxon"])

    disp = {}  # normalized -> display name (prefer study naming)
    for x in Cset + A + PAPER:
        disp.setdefault(norm(x), x.replace("_", " "))
    An, Bn, Cn = {norm(x) for x in A}, {norm(x) for x in PAPER}, {norm(x) for x in Cset}
    absent = sorted(Bn - universe)

    ab = sorted(An & Bn - Cn); ac = sorted(An & Cn - Bn); bc = sorted(Bn & Cn - An)
    abc = sorted(An & Bn & Cn)
    log.info("A(CLR-LM)=%d B(paper)=%d C(DESeq2)=%d | A∩B=%d A∩C=%d B∩C=%d A∩B∩C=%d | paper absent=%d",
             len(An), len(Bn), len(Cn), len(An & Bn), len(An & Cn), len(Bn & Cn), len(abc), len(absent))

    # region counts for a schematic (equal-circle) 3-set Venn
    nA, nB, nC = len(An), len(Bn), len(Cn)
    iAB, iAC, iBC, iABC = len(An & Bn), len(An & Cn), len(Bn & Cn), len(abc)
    reg = {
        "A":  nA - iAB - iAC + iABC, "B": nB - iAB - iBC + iABC, "C": nC - iAC - iBC + iABC,
        "AB": iAB - iABC, "AC": iAC - iABC, "BC": iBC - iABC, "ABC": iABC,
    }
    fig = plt.figure(figsize=(12, 6.4))
    axv = fig.add_axes([0.0, 0.04, 0.55, 0.88]); axt = fig.add_axes([0.57, 0.02, 0.42, 0.96]); axt.axis("off")
    axv.set_xlim(-2.2, 2.2); axv.set_ylim(-2.3, 2.1); axv.set_aspect("equal"); axv.axis("off")
    r = 1.25
    cen = {"A": (-0.62, 0.42), "B": (0.62, 0.42), "C": (0.0, -0.6)}
    cols = {"A": C.CAT_PALETTE[0], "B": C.CAT_PALETTE[3], "C": C.CAT_PALETTE[2]}
    for k, (x, y) in cen.items():
        axv.add_patch(Circle((x, y), r, facecolor=cols[k], alpha=0.45, edgecolor=cols[k], lw=1.5))
    pos = {"A": (-1.5, 1.3), "B": (1.5, 1.3), "C": (0.0, -1.85), "AB": (0.0, 1.15),
           "AC": (-1.0, -0.55), "BC": (1.0, -0.55), "ABC": (0.0, -0.05)}
    for k, (x, y) in pos.items():
        axv.text(x, y, str(reg[k]), ha="center", va="center", fontsize=13, fontweight="bold")
    axv.text(-1.55, 1.72, f"CLR-LM\n(this study, {nA})", ha="center", fontsize=9,
             fontweight="bold", color=cols["A"])
    axv.text(1.55, 1.72, f"Chen et al.\n(paper, {nB})", ha="center", fontsize=9,
             fontweight="bold", color=cols["B"])
    axv.text(0.0, -2.15, f"DESeq2 (this study, {nC})", ha="center", fontsize=9,
             fontweight="bold", color=cols["C"])
    axv.set_title("Overlap of ASD-associated taxa across methods and literature",
                  fontsize=12, fontweight="bold")

    def block(title, items, color):
        lines = [(title, True, color)]
        lines += [("  • " + disp.get(x, x), False, "black") for x in items] or [("  (none)", False, "grey")]
        return lines
    rows = []
    rows += block(f"In all three (A∩B∩C, n={len(abc)}):", abc, C.SIG_UP)
    rows += [("", False, "black")]
    rows += block(f"CLR-LM ∩ paper (n={len(ab)}):", ab, C.CAT_PALETTE[0])
    rows += [("", False, "black")]
    rows += block(f"paper ∩ DESeq2 (n={len(bc)}):", bc, C.CAT_PALETTE[2])
    rows += [("", False, "black")]
    rows += block(f"CLR-LM ∩ DESeq2 (n={len(ac)}):", ac, C.CAT_PALETTE[1])
    rows += [("", False, "black")]
    rows += [(f"Paper taxa absent from our data (n={len(absent)}):", True, "grey")]
    rows += [("  " + ", ".join(disp.get(x, x) for x in absent), False, "grey")]

    y = 0.98
    for text, bold, col in rows:
        wrapped = [text] if len(text) < 52 else __import__("textwrap").wrap(text, 50, subsequent_indent="   ")
        for w in wrapped:
            axt.text(0.0, y, w, transform=axt.transAxes, fontsize=8.2, va="top",
                     fontweight="bold" if bold else "normal", color=col,
                     fontstyle="italic" if w.strip().startswith("•") else "normal")
            y -= 0.032
    pd.DataFrame({"overlap": ["A∩B∩C", "A∩B", "B∩C", "A∩C", "paper_absent"],
                  "members": ["; ".join(disp.get(x, x) for x in s) for s in [abc, ab, bc, ac, absent]]}
                 ).to_csv(os.path.join(OUT, "taxa_overlap.csv"), index=False)
    fig.savefig(os.path.join(OUT, "taxa_overlap_venn.png"), dpi=170, bbox_inches="tight")
    plt.close(fig)
    log.info("taxa overlap figure written -> %s", os.path.relpath(OUT, C.ROOT))


if __name__ == "__main__":
    main()
