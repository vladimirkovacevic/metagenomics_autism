"""Figure 13a — the WGCNA result as two readable tables on one panel.

The module-trait heatmap (Figure 13b) answers "is anything associated?" but it
is a 4 x 65 grid, and two things a reader actually wants are hard to get out of
it by eye. Both are drawn here, one above the other:

  (a) which clinical variable is most strongly associated, and with which
      module -- every trait ranked by its best p across the modules, the same
      order the heatmap rows now use.
  (b) what a module actually IS, i.e. which taxa it contains, ranked by kME
      (module membership), so "MEblue" stops being an opaque label.

LABELS. A module is NAMED after a colour by WGCNA, which says nothing about it,
so each is labelled by the genus that dominates its membership -- computed from
the membership itself, so it cannot drift from the clustering. The chip colour
is the module's own colour and is an identity label: it carries none of the
red/up, blue/down meaning the rest of the report uses, and the shades are muted
so they are not mistaken for it.

The grey bin appears in NEITHER table. It is not a module: it holds the taxa
that joined none, 210 of 252 here, so "correlates with MEgrey" means
"correlates with the unassigned remainder". It is excluded from the
module-trait grid upstream, so no trait can rank against it either.

Output -> results/metagenomics/wgcna/{asd,all}_ranking_and_modules.png
"""
from __future__ import annotations

import os
import textwrap

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import mm_common as C

log = C.get_logger("wgcna_tables")
OUT = os.path.join(C.RESULTS, "metagenomics", "wgcna")
C.set_style()

# Muted stand-ins for the WGCNA module names. The literal CSS colours are too
# saturated to sit behind text, and "grey" needs to look inert.
MODULE_FILL = {
    "blue": "#cfe0f3", "brown": "#e4d3c4", "turquoise": "#c8eae6",
    "green": "#d4ecd0", "yellow": "#f3ecc4", "red": "#f3d2d2",
    "black": "#d8d8d8", "pink": "#f3d9e8", "magenta": "#e9d3ee",
    "purple": "#ddd3ee", "grey": "#ececec",
}
MODULE_INK = {
    "blue": "#1f4e79", "brown": "#6b4423", "turquoise": "#136f66",
    "green": "#2f6b2a", "yellow": "#7a6a12", "red": "#9c2a2a",
    "black": "#333333", "pink": "#8f3d68", "magenta": "#7b2f8a",
    "purple": "#51308f", "grey": "#707070",
}


def genus_labels(mods: pd.DataFrame) -> dict:
    """Module -> the genus that dominates it, for use as the module's label.

    "MEturquoise" says nothing; "Faecalibacterium" says what the module is. The
    label is computed from the membership rather than written down, so it cannot
    drift from the clustering. The grey bin has no dominant genus by
    construction -- it is everything that joined no module -- so it is labelled
    as what it is.
    """
    out = {}
    for m, d in mods.groupby("module"):
        if str(m).lower() == "grey":
            out[m] = "unassigned"
            continue
        g = pd.Series([C.taxon_genus(t) for t in d["taxon"]]).value_counts()
        top, share = g.index[0], g.iloc[0] / len(d)
        out[m] = str(top).capitalize() if share >= 0.40 else str(m)
        log.info("module %-10s -> %-18s (%d/%d taxa, %.0f%%)",
                 m, out[m], int(g.iloc[0]), len(d), 100 * share)
    return out


def fill(mod: str) -> str:
    return MODULE_FILL.get(str(mod).replace("ME", "").lower(), "#ececec")


def ink(mod: str) -> str:
    return MODULE_INK.get(str(mod).replace("ME", "").lower(), "#707070")


def _read(name):
    p = os.path.join(OUT, name)
    return pd.read_csv(p) if os.path.exists(p) else None


def combined_panel(tag: str, top: int = 20) -> None:
    """Figure 13a: the trait ranking over the module membership, one panel.

    The two tables answer halves of the same question -- which clinical variable
    goes with which module, and what that module actually is -- so they belong
    on one page. `top` rows of the ranking are drawn; all of them fit only at a
    type size nobody can read, and the full list is the <tag>_trait_ranking
    sheet of wgcna.xlsx.
    """
    rk_all = _read(f"{tag}_trait_ranking.csv")
    mods = _read(f"{tag}_modules.csv")
    if rk_all is None or not len(rk_all) or mods is None or not len(mods):
        log.warning("%s: ranking or membership missing; skipping panel", tag)
        return
    rk = rk_all.head(top)
    lab = genus_labels(mods)

    sizes = mods.groupby("module").size().sort_values(ascending=False)
    real = [m for m in sizes.index if str(m).lower() != "grey"]
    cols = {m: (mods[mods["module"] == m].sort_values("kME", ascending=False)
                .reset_index(drop=True)) for m in real}
    mrow = max((len(d) for d in cols.values()), default=0)

    RH_T, RH_M = 0.285, 0.300            # row heights, ranking and membership
    W = 10.2
    h_top = 0.55 + RH_T * (len(rk) + 1.6)
    h_bot = 0.95 + RH_M * (mrow + 4.4)
    H = h_top + h_bot + 0.45
    fig = plt.figure(figsize=(W, H))
    ax = fig.add_axes([0, 0, 1, 1]); ax.axis("off")
    U = 1.0 / H                          # one inch in axes units

    # ---------------- upper table: trait ranking ---------------- #
    hdr = ["#", "clinical variable", "n", "module", "rho", "raw p", "q (BH)"]
    w = [0.032, 0.360, 0.048, 0.210, 0.085, 0.095, 0.095]
    xs = np.cumsum([0.010] + w[:-1])
    HT = RH_T * U
    y = 1.0 - 0.75 * HT
    ax.text(0.010, y + 1.15 * HT, "a   Clinical variables ranked by their strongest module",
            transform=ax.transAxes, fontsize=12.6, fontweight="bold", va="top")
    for x, h in zip(xs, hdr):
        ax.text(x, y, h, transform=ax.transAxes, fontsize=10.2, fontweight="bold", va="top")
    ax.plot([0.010, sum(w)], [y - 1.05 * HT] * 2, transform=ax.transAxes,
            color="#333333", lw=1.1)
    y -= 1.55 * HT
    for r in rk.itertuples():
        # the ranking stores eigentaxon names ("MEbrown"); the label map and the
        # colour maps are keyed by the bare module name.
        mod = str(r.best_module).replace("ME", "", 1)
        sig = r.raw_p < 0.05
        ax.add_patch(plt.Rectangle((xs[3] - 0.006, y - 0.78 * HT), w[3] - 0.014, 0.93 * HT,
                                   transform=ax.transAxes, facecolor=fill(mod),
                                   edgecolor=ink(mod), lw=0.8, zorder=0))
        cells = [str(int(r.rank)), str(r.clinical_variable), str(int(r.n)),
                 lab.get(mod, mod), f"{r.rho:+.2f}", f"{r.raw_p:.4f}", f"{r.q_BH:.2f}"]
        for k, (x, cell) in enumerate(zip(xs, cells)):
            ax.text(x, y, cell, transform=ax.transAxes, fontsize=9.7, va="top",
                    fontstyle="italic" if k == 3 and lab.get(mod) != "unassigned" else "normal",
                    color=ink(mod) if k == 3 else ("#111111" if sig else "#6a6a6a"),
                    fontweight="bold" if (k == 3 or (k == 5 and sig)) else "normal")
        y -= HT
    n05 = int((rk_all["raw_p"] < 0.05).sum())
    nq = int((rk_all["q_BH"] < 0.05).sum())
    # Footnotes are wrapped: an unwrapped line runs past the figure edge and
    # bbox_inches="tight" then widens the whole panel to contain it.
    ax.text(0.010, y - 0.15 * HT, "\n".join(textwrap.wrap(
            f"Top {len(rk)} of {len(rk_all)} traits (full list: {tag}_trait_ranking in "
            f"wgcna.xlsx).  n = autism children with an observed value for that variable, "
            f"which is also the n behind that row's p.  "
            f"{n05} traits reach RAW p<0.05 for some module; {nq} reach q<0.05.", 126)),
            transform=ax.transAxes, fontsize=8.9, va="top", color="#444444")

    # ---------------- lower table: module membership ---------------- #
    HM = RH_M * U
    ytop = h_bot * U
    ax.text(0.010, ytop, "b   What each module contains, ranked by kME",
            transform=ax.transAxes, fontsize=12.6, fontweight="bold", va="top")
    ncol = len(real)
    colw = 1.0 / max(ncol, 1)
    for jj, m in enumerate(real):
        d = cols[m]
        x0 = jj * colw + 0.012
        y = ytop - 1.5 * HM
        ax.add_patch(plt.Rectangle((x0 - 0.008, y - 1.9 * HM), colw - 0.030, 2.1 * HM,
                                   transform=ax.transAxes, facecolor=fill(m),
                                   edgecolor=ink(m), lw=1.2, zorder=0))
        ax.text(x0, y, f"{lab.get(m, m)}  ({len(d)} taxa)", transform=ax.transAxes,
                fontsize=11.0, fontweight="bold", va="top", color=ink(m),
                fontstyle="italic" if lab.get(m) != m else "normal")
        ax.text(x0, y - 0.95 * HM, f"module ME{m}", transform=ax.transAxes,
                fontsize=8.3, va="top", color=ink(m))
        y -= 2.55 * HM
        ax.text(x0, y, "kME", transform=ax.transAxes, fontsize=8.4,
                fontweight="bold", va="top", color="#555555")
        ax.text(x0 + 0.048, y, "taxon", transform=ax.transAxes, fontsize=8.4,
                fontweight="bold", va="top", color="#555555")
        y -= HM
        for r in d.itertuples():
            ax.text(x0, y, f"{r.kME:.2f}", transform=ax.transAxes, fontsize=8.6,
                    va="top", family="monospace", color=ink(m))
            ax.text(x0 + 0.048, y, str(r.taxon)[:38], transform=ax.transAxes,
                    fontsize=8.6, va="top", fontstyle="italic", color="#111111")
            y -= HM
    grey = int(sizes.get("grey", 0))
    ax.text(0.012, 0.008, "\n".join(textwrap.wrap(
            f"kME is the taxon's correlation with its own module eigentaxon, so the top of "
            f"each column is that module's hub. Module names are WGCNA's (a module is named "
            f"after a colour); the genus shown is the one that dominates its membership. The "
            f"grey bin ({grey} taxa) joined no module, so it is not a module and is excluded "
            f"from both tables and from the grid of Figure 13b.", 128)),
            transform=ax.transAxes, fontsize=8.7, va="bottom", color="#444444")

    out = os.path.join(OUT, f"{tag}_ranking_and_modules.png")
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    log.info("%s: combined panel (top %d of %d traits; %s) -> %s",
             tag, len(rk), len(rk_all),
             ", ".join(f"{lab.get(m, m)}={len(cols[m])}" for m in real), os.path.basename(out))


def main():
    for tag in ("asd", "all"):
        combined_panel(tag)


if __name__ == "__main__":
    main()
