"""Overlap of ASD-associated differential taxa: our three methods vs literature.

Four-set comparison:
  A = CLR linear-model significant taxa (age/sex-adjusted, q<0.05)   [this study]
  D = MaAsLin2 significant taxa (q<0.05)                             [this study]
  C = DESeq2 significant taxa (padj<0.05)                            [this study]
  B = 19 species reported by Chen et al. (Cell Rep Med 2025),
      "Integrative multi-omics ... autism spectrum disorder"        [literature]

Species names normalised (dots/underscores/brackets/"Candidatus"/case) before
matching — MaAsLin2 encodes names with dots, so this matters. Produces a
Nature-style 4-set Venn with a side panel naming the key intersections.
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

PAPER = ["Streptococcus_parasanguinis", "Phocaeicola_plebeius", "Alistipes_putredinis",
         "Prevotella_copri", "Anaerobutyricum_soehngenii", "Phocaeicola_coprocola",
         "Parabacteroides_merdae", "Bacteroides_faecis", "Clostridium_butyricum",
         "Veillonella_rogosae", "Alistipes_communis", "TM7_phylum_sp_oral_taxon_352",
         "Blautia_producta", "Klebsiella_pneumoniae", "Phocaeicola_massiliensis",
         "Barnesiella_intestinihominis", "Paraprevotella_clara", "Phocaeicola_coprophilus",
         "Klebsiella_quasipneumoniae"]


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
    mg = pd.read_csv(os.path.join(OUT, "maaslin2", "maaslin2_group_results.csv"))
    Dset = mg[mg["qval"] < 0.05]["feature"].tolist()
    universe = set(norm(x) for x in de["taxon"])

    disp = {}
    for x in Cset + A + Dset + PAPER:
        disp.setdefault(norm(x), x.replace("_", " "))
    An, Cn, Dn, Bn = ({norm(x) for x in A}, {norm(x) for x in Cset},
                      {norm(x) for x in Dset}, {norm(x) for x in PAPER})
    absent = sorted(Bn - universe)

    sets = {f"CLR-LM ({len(An)})": An, f"MaAsLin2 ({len(Dn)})": Dn,
            f"DESeq2 ({len(Cn)})": Cn, f"Chen et al. ({len(Bn)})": Bn}
    all4 = sorted(An & Cn & Dn & Bn)
    study3 = sorted(An & Cn & Dn)
    clr_maas = sorted(An & Dn)
    log.info("CLR-LM=%d MaAsLin2=%d DESeq2=%d paper=%d | all4=%d study3=%d CLR∩MaAsLin2=%d",
             len(An), len(Dn), len(Cn), len(Bn), len(all4), len(study3), len(clr_maas))

    fig = plt.figure(figsize=(13.5, 6.6))
    axv = fig.add_axes([0.0, 0.0, 0.6, 1.0]); axt = fig.add_axes([0.6, 0.02, 0.4, 0.96]); axt.axis("off")
    venn(sets, ax=axv, cmap=[C.CAT_PALETTE[0], C.CAT_PALETTE[1], C.CAT_PALETTE[2], C.CAT_PALETTE[3]],
         fontsize=8, legend_loc="upper left")
    axv.set_title("Overlap of ASD differential taxa: 3 methods vs Chen et al.",
                  fontsize=12, fontweight="bold")

    def block(title, items, col):
        out = [(title, True, col)]
        out += [("  • " + disp.get(x, x), False, "black") for x in items] or [("  (none)", False, "grey")]
        return out
    import textwrap
    rows = []
    rows += block(f"All four sets (n={len(all4)}):", all4, C.SIG_UP)
    rows += [("", False, "black")]
    rows += block(f"All 3 study methods (CLR∩DESeq2∩MaAsLin2, n={len(study3)}):", study3, C.CAT_PALETTE[2])
    rows += [("", False, "black")]
    rows += block(f"CLR-LM ∩ MaAsLin2 (the two LMs, n={len(clr_maas)}):", clr_maas, C.CAT_PALETTE[0])
    rows += [("", False, "black")]
    rows += block(f"CLR-LM ∩ Chen (n={len(An & Bn)}):", sorted(An & Bn), C.CAT_PALETTE[3])
    rows += block(f"DESeq2 ∩ Chen (n={len(Cn & Bn)}):", sorted(Cn & Bn), C.CAT_PALETTE[3])
    rows += block(f"MaAsLin2 ∩ Chen (n={len(Dn & Bn)}):", sorted(Dn & Bn), C.CAT_PALETTE[3])
    rows += [("", False, "black"), (f"Chen taxa absent from our data (n={len(absent)}):", True, "grey")]
    for w in textwrap.wrap(", ".join(disp.get(x, x) for x in absent), 46):
        rows.append(("  " + w, False, "grey"))

    y = 0.99
    for text, bold, col in rows:
        axt.text(0.0, y, text, transform=axt.transAxes, fontsize=7.6, va="top",
                 fontweight="bold" if bold else "normal", color=col,
                 fontstyle="italic" if text.strip().startswith("•") else "normal")
        y -= 0.028
    pd.DataFrame({"overlap": ["all4", "study3(CLR∩DESeq2∩MaAsLin2)", "CLR∩MaAsLin2",
                              "CLR∩Chen", "DESeq2∩Chen", "MaAsLin2∩Chen", "Chen_absent"],
                  "members": ["; ".join(disp.get(x, x) for x in s) for s in
                              [all4, study3, clr_maas, sorted(An & Bn), sorted(Cn & Bn),
                               sorted(Dn & Bn), absent]]}).to_csv(
        os.path.join(OUT, "taxa_overlap.csv"), index=False)
    fig.savefig(os.path.join(OUT, "taxa_overlap_venn.png"), dpi=170, bbox_inches="tight")
    plt.close(fig)
    log.info("4-set taxa overlap figure written -> %s", os.path.relpath(OUT, C.ROOT))


if __name__ == "__main__":
    main()
