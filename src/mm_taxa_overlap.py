"""Overlap of ASD-associated differential taxa across the three methods.

Three-set comparison, all on the SAME filtered taxon set:
  A = CLR linear-model significant taxa (age/sex/depth-adjusted, q<0.05)
  D = ALDEx2 significant taxa (BH q<0.05 on the Dirichlet-Monte-Carlo CLR model)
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
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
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
    mg = pd.read_csv(os.path.join(OUT, "aldex2", "aldex2_results.csv"))
    Dset = mg[mg["qval"] < 0.05]["taxon"].tolist()

    disp = {}
    for x in Cset + A + Dset:
        disp.setdefault(norm(x), C.mark_taxon(x.replace("_", " ")))
    An, Cn, Dn = ({norm(x) for x in A}, {norm(x) for x in Cset}, {norm(x) for x in Dset})

    sets = {f"CLR-LM ({len(An)})": An, f"ALDEx2 ({len(Dn)})": Dn,
            f"DESeq2 ({len(Cn)})": Cn}
    study3 = sorted(An & Cn & Dn)
    clr_anc = sorted(An & Dn)
    log.info("CLR-LM=%d ALDEx2=%d DESeq2=%d | study3=%d CLR∩ALDEx2=%d",
             len(An), len(Dn), len(Cn), len(study3), len(clr_anc))

    # Provenance tallies per method, for the figure footer and the caption.
    def _tally(names):
        # Test set membership, NOT substring presence in the marker: CONTAMINANT_MARK
        # is "*" and ORAL_MARK is "**", so `"*" in flag` was true for every oral
        # taxon and the contaminant tally silently included all of them.
        c = sum(1 for x in names if C.taxon_genus(x) in C.CONTAMINANT_GENERA)
        o = sum(1 for x in names if C.norm_taxon(x) in C.ORAL_SPECIES)
        return c, o
    tally = {"CLR-LM": _tally(A), "ALDEx2": _tally(Dset), "DESeq2": _tally(Cset)}
    for m, (c, o) in tally.items():
        log.info("provenance flags, %s: %d contaminant-genus (*), %d oral (**)", m, c, o)
    pd.DataFrame([{"method": m, "n_sig": n, "n_contaminant_genus": c, "n_oral": o}
                  for m, n, (c, o) in [("CLR-LM", len(A), tally["CLR-LM"]),
                                       ("ALDEx2", len(Dset), tally["ALDEx2"]),
                                       ("DESeq2", len(Cset), tally["DESeq2"])]]).to_csv(
        os.path.join(OUT, "taxa_provenance_flags.csv"), index=False)

    # Aspect matters for the report page: figure_page preserves it, and the panel
    # is width-limited in its column, so a very wide figure renders short and
    # wastes the vertical band. Roughly 3:2 fills the page without shrinking.
    fig = plt.figure(figsize=(13.2, 8.6))
    axv = fig.add_axes([0.0, 0.03, 0.56, 0.94]); axt = fig.add_axes([0.57, 0.02, 0.43, 0.96]); axt.axis("off")
    venn(sets, ax=axv, cmap=[C.CAT_PALETTE[0], C.CAT_PALETTE[1], C.CAT_PALETTE[2]],
         fontsize=12, legend_loc="upper left")
    axv.set_title("Overlap of ASD differential taxa", loc="left",
                  fontsize=15, fontweight="bold")

    def block(title, items, col):
        out = [(title, True, col)]
        out += [("  • " + disp.get(x, x), False, "black") for x in items] or [("  (none)", False, "grey")]
        return out
    import textwrap
    rows = []
    rows += block(f"All 3 methods (CLR∩DESeq2∩ALDEx2, n={len(study3)}):", study3, C.SIG_UP)
    rows += [("", False, "black")]
    rows += block(f"CLR-LM ∩ ALDEx2 (the two CLR models, n={len(clr_anc)}):", clr_anc, C.CAT_PALETTE[0])
    rows += [("", False, "black")]
    clr_des = sorted((An & Cn) - Dn)
    rows += block(f"CLR-LM ∩ DESeq2 only (n={len(clr_des)}):", clr_des, C.CAT_PALETTE[2])
    y = 0.99
    for text, bold, col in rows:
        axt.text(0.0, y, text, transform=axt.transAxes, fontsize=11.0, va="top",
                 fontweight="bold" if bold else "normal", color=col,
                 fontstyle="italic" if text.strip().startswith("•") else "normal")
        y -= 0.0268
    pd.DataFrame({"overlap": ["study3(CLR∩DESeq2∩ALDEx2)", "CLR∩ALDEx2"],
                  "members": ["; ".join(disp.get(x, x) for x in s)
                              for s in [study3, clr_anc]]}).to_csv(
        os.path.join(OUT, "taxa_overlap.csv"), index=False)
    fig.savefig(os.path.join(OUT, "taxa_overlap_venn.png"), dpi=300, bbox_inches="tight")
    plt.close(fig)

    # ---- companion panel: every taxon called by at least TWO methods ---- #
    # The three methods disagree widely on identical input (158 / 45 / 3), so
    # cross-method agreement is a stronger filter than any single q-value. All of
    # these happen to include the CLR linear model, so its coefficient serves as
    # one common effect scale; the per-method q columns show who called what.
    rel = pd.read_csv(os.path.join(C.PRE, "metagenomics_filt.tsv"), sep="\t", index_col=0)
    cov = pd.read_csv(os.path.join(C.PRE, "covariates.tsv"), sep="\t", index_col=0).loc[rel.index]
    is_asd = cov["group"].astype(str) == "autism"
    qmap = {"CLR-LM": dict(zip(da.index.map(norm), da["qval"])),
            "ALDEx2": dict(zip(mg["taxon"].map(norm), mg["qval"])),
            "DESeq2": dict(zip(de["taxon"].map(norm), de["padj"]))}
    sets3 = {"CLR-LM": An, "ALDEx2": Dn, "DESeq2": Cn}
    multi = sorted((An & Cn) | (An & Dn) | (Cn & Dn),
                   key=lambda k: (-sum(k in v for v in sets3.values()),
                                  min(qmap[m].get(k, 1.0) for m in sets3)))
    coef = dict(zip(da.index.map(norm), da["coef_group"]))
    trows = []
    multi_orig = []          # the same taxa, under their original column names
    for k in multi:
        name = disp.get(k, k)
        orig = next((t for t in rel.columns if norm(t) == k), None)
        if orig is None:
            continue
        multi_orig.append(orig)
        called = [m for m, v in sets3.items() if k in v]
        c = coef.get(k, float("nan"))
        trows.append([
            name, " + ".join(called), f"{c:+.2f}",
            *[(f"{qmap[m][k]:.1e}" if k in sets3[m] else "-") for m in ("CLR-LM", "ALDEx2", "DESeq2")],
            f"{100*(rel[orig][is_asd] > 0).mean():.0f}% / {100*(rel[orig][~is_asd] > 0).mean():.0f}%",
            f"{rel[orig][is_asd].mean():.1e} / {rel[orig][~is_asd].mean():.1e}",
            "up in autism" if c > 0 else "up in control"])
    figt = plt.figure(figsize=(14.6, 0.95 + 0.33 * max(len(trows), 1)))
    axt2 = figt.add_axes([0.0, 0.0, 1.0, 1.0]); axt2.axis("off")
    hdr = ["taxon", "called by", "CLR coef.", "q CLR-LM", "q ALDEx2", "q DESeq2",
           "prevalence\nASD / control", "mean abundance\nASD / control", "direction"]
    w = [0.235, 0.155, 0.075, 0.075, 0.075, 0.075, 0.105, 0.125, 0.09]
    xs = np.cumsum([0.008] + w[:-1])
    hrow = 0.33 / (0.95 + 0.33 * max(len(trows), 1))     # one text row, in axes units
    yv = 1.0 - 0.55 * hrow
    for x, h in zip(xs, hdr):
        axt2.text(x, yv, h, transform=axt2.transAxes, fontsize=10.2,
                  fontweight="bold", va="top")
    axt2.plot([0.008, sum(w)], [yv - 1.05 * hrow] * 2, transform=axt2.transAxes,
              color="#333333", lw=1.1)
    yv -= 1.5 * hrow
    for row in trows:
        n_called = row[1].count("+") + 1
        for kk, (x, cell) in enumerate(zip(xs, row)):
            axt2.text(x, yv, cell, transform=axt2.transAxes, fontsize=9.8, va="top",
                      fontstyle="italic" if kk == 0 else "normal",
                      color=(C.SIG_UP if "autism" in cell else C.SIG_DOWN) if kk == 8 else "black",
                      fontweight="bold" if (kk == 8 or (kk == 1 and n_called == 3)) else "normal")
        yv -= hrow
    figt.savefig(os.path.join(OUT, "aldex2_hits_table.png"), dpi=300, bbox_inches="tight")
    plt.close(figt)
    log.info("multi-method table: %d taxa called by >=2 methods -> aldex2_hits_table.png",
             len(trows))

    presence_grid(multi_orig, [disp.get(norm(t), t) for t in multi_orig], rel.index, is_asd,
                  {disp.get(norm(t), t): coef.get(norm(t), float("nan")) for t in multi_orig},
                  called={disp.get(norm(t), t): " + ".join(
                      m for m, v in sets3.items() if norm(t) in v) for t in multi_orig})
    log.info("3-method taxa overlap figure written -> %s", os.path.relpath(OUT, C.ROOT))


def _trunc(cmap, lo=0.30):
    """Drop the pale end of a sequential colormap so one read is still visible."""
    return mcolors.LinearSegmentedColormap.from_list(
        cmap.name + "_t", cmap(np.linspace(lo, 1.0, 256)))


def presence_grid(taxa, labels, samples, is_asd, coefs, called=None):
    """Sample-by-sample presence of the multi-method taxa, in Figure 6b's style.

    A q-value says a taxon differs; it does not say whether that rests on a broad
    shift across the cohort or on a handful of heavy carriers. This draws the raw
    evidence: one column per child, one row per taxon, shaded by the Bracken read
    count. Reads, not relative abundance -- the taxon filter is defined on reads
    and the three methods all counted reads, so shading anything else would put a
    different quantity beside the q-values it is meant to explain.

    Lavender = autism child, green = control child, grey = taxon absent; the
    shade is log10(reads) on a scale shared by both colormaps, so a dark
    lavender and a dark green cell mean the same read count.
    """
    cnt = pd.read_csv(os.path.join(C.PRE, "metagenomics_counts.tsv"),
                      sep="\t", index_col=0).T.reindex(index=samples)
    M = cnt[taxa].fillna(0.0)
    pres = M > 0
    rich = pres.sum(axis=1)
    # autism block first, then control; within each, the children carrying most
    # of the panel on the left, so the two blocks can be compared by eye.
    order = (sorted(M.index[is_asd], key=lambda s: (-rich[s], s))
             + sorted(M.index[~is_asd], key=lambda s: (-rich[s], s)))
    n_asd = int(is_asd.sum())

    vals = M.values[M.values > 0]
    nrm = mcolors.Normalize(vmin=np.log10(vals.min()), vmax=np.log10(vals.max()))
    cmaps = {True: _trunc(C.GROUP_CMAPS["autism"]), False: _trunc(C.GROUP_CMAPS["control"])}
    img = np.tile(np.array(mcolors.to_rgb("#f0f0f0")), (len(taxa), len(order), 1))
    for j, s in enumerate(order):
        cm_ = cmaps[bool(is_asd[s])]
        col = M.loc[s]
        for i, t in enumerate(taxa):
            v = col[t]
            if v > 0:
                img[i, j] = cm_(nrm(np.log10(v)))[:3]

    # Aspect, not font size, decides how big this renders on the report page:
    # figure_page preserves it, and a very wide panel comes out short and wastes
    # the vertical band. Roughly 5:4 fills the page.
    fig = plt.figure(figsize=(13.0, 10.2))
    ax = fig.add_axes([0.255, 0.105, 0.565, 0.800])
    strip = fig.add_axes([0.255, 0.915, 0.565, 0.017])
    ax.imshow(img, aspect="auto", interpolation="nearest")
    ax.set_yticks(range(len(taxa)))
    ax.set_yticklabels(labels, fontsize=10.2, fontstyle="italic")
    for tick, lab in zip(ax.get_yticklabels(), labels):
        tick.set_color(C.SIG_UP if coefs.get(lab, 0) > 0 else C.SIG_DOWN)
    ax.set_xticks([])
    for i in range(1, len(taxa)):
        ax.axhline(i - 0.5, color="white", lw=1.2)
    ax.axvline(n_asd - 0.5, color="#111111", lw=2.0)

    strip.imshow(np.array([[0] * n_asd + [1] * (len(order) - n_asd)]), aspect="auto",
                 cmap=mcolors.ListedColormap([C.GROUP_COLORS["autism"],
                                              C.GROUP_COLORS["control"]]),
                 vmin=0, vmax=1, interpolation="nearest")
    strip.set_xticks([]); strip.set_yticks([])
    strip.text(n_asd / 2, 0, f"autism (n={n_asd})", ha="center", va="center",
               fontsize=10.5, color="#222222", fontweight="bold")
    strip.text(n_asd + (len(order) - n_asd) / 2, 0, f"control (n={len(order)-n_asd})",
               ha="center", va="center", fontsize=10.5, color="#222222", fontweight="bold")

    # prevalence of each taxon in each group, immediately right of its row
    for i, t in enumerate(taxa):
        pa, pc = 100 * pres[t][is_asd].mean(), 100 * pres[t][~is_asd].mean()
        ax.text(1.008, 1 - (i + 0.5) / len(taxa), f"{pa:.0f}% / {pc:.0f}%",
                transform=ax.transAxes, va="center", ha="left", fontsize=9.4,
                family="monospace")
    ax.text(1.008, 1.012, "prev.\nASD/ctrl", transform=ax.transAxes, va="bottom",
            ha="left", fontsize=8.8, fontweight="bold")

    for k, (lo_y, grp) in enumerate([(0.545, "autism"), (0.145, "control")]):
        cax = fig.add_axes([0.925, lo_y, 0.014, 0.32])
        sm = plt.cm.ScalarMappable(
            norm=mcolors.LogNorm(vmin=vals.min(), vmax=vals.max()),
            cmap=cmaps[grp == "autism"])
        cb = fig.colorbar(sm, cax=cax)
        cb.ax.tick_params(labelsize=8.5)
        cb.set_label(f"{grp}: Bracken reads", fontsize=9.2)

    ax.set_xlabel(
        f"one column per child ({len(order)} total), sorted within each group by how many of "
        f"the {len(taxa)} taxa are present\n"
        f"grey = taxon absent  ·  shade = read count (shared log scale)  ·  "
        f"row label red = up in autism, blue = up in control", fontsize=10.6)
    ax.set_title(f"Where the {len(taxa)} multi-method taxa actually are, child by child",
                 loc="left", fontsize=14.5, fontweight="bold", pad=26)

    fig.savefig(os.path.join(OUT, "two_method_presence.png"), dpi=300, bbox_inches="tight")
    plt.close(fig)

    rows = []
    for t, lab in zip(taxa, labels):
        p = pres[t]
        v = M[t][p]
        rows.append({"taxon": lab, "called_by": (called or {}).get(lab, ""),
                     "n_asd": int(p[is_asd].sum()),
                     "n_control": int(p[~is_asd].sum()),
                     "prev_asd_pct": round(100 * p[is_asd].mean(), 1),
                     "prev_control_pct": round(100 * p[~is_asd].mean(), 1),
                     "median_reads_when_present": float(v.median()) if len(v) else 0.0,
                     "max_reads": float(M[t].max()),
                     "direction": "up in autism" if coefs.get(lab, 0) > 0 else "up in control"})
    pd.DataFrame(rows).to_csv(os.path.join(OUT, "two_method_presence.csv"), index=False)
    log.info("presence grid: %d taxa x %d samples -> two_method_presence.png",
             len(taxa), len(order))


if __name__ == "__main__":
    main()
