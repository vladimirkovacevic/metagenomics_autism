"""Figures 13a and 13c — the WGCNA results as readable tables.

The module-trait heatmap (Figure 13b) answers "is anything associated?" but it
is a 4 x 65 grid, and two things a reader actually wants are hard to get out of
it by eye:

  (a) which clinical variable is most strongly associated, and with which
      module -- Figure 13a ranks every trait by its best p across the modules,
      the same order the heatmap rows now use.
  (c) what a module actually IS, i.e. which taxa it contains -- Figure 13c
      lists the members of every real module, ranked by kME (module
      membership), so "MEblue" stops being an opaque label.

COLOUR. Modules are coloured by their own name: WGCNA names a module after a
colour, so "blue" IS the module's identity, not a value on the report's
red/blue/lavender/green semantic scale. The shades here are muted so they read
as category labels and are not mistaken for the significance palette.

The grey module is NOT listed in (c). It is the unassigned bin -- taxa that
joined no module -- and at 210 of 252 taxa it is a leftover, not a programme.

Output -> results/metagenomics/wgcna/{asd,all}_trait_ranking_table.png
          results/metagenomics/wgcna/{asd,all}_module_members.png
"""
from __future__ import annotations

import os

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


def fill(mod: str) -> str:
    return MODULE_FILL.get(str(mod).replace("ME", "").lower(), "#ececec")


def ink(mod: str) -> str:
    return MODULE_INK.get(str(mod).replace("ME", "").lower(), "#707070")


def _read(name):
    p = os.path.join(OUT, name)
    return pd.read_csv(p) if os.path.exists(p) else None


def ranking_table(tag: str, top: int = 25) -> None:
    """Figure 13a: the traits with the strongest module, best first.

    Only the top `top` rows are drawn. All 65 fit on a page only at a type size
    nobody can read; the full ranking is the asd_trait_ranking sheet of
    wgcna.xlsx, and the cut is stated on the figure itself.
    """
    rk_all = _read(f"{tag}_trait_ranking.csv")
    if rk_all is None or not len(rk_all):
        log.warning("no %s_trait_ranking.csv; skipping", tag)
        return
    rk = rk_all.head(top)
    hdr = ["#", "clinical variable", "n", "best module", "rho", "raw p", "q (BH)"]
    w = [0.035, 0.400, 0.050, 0.150, 0.080, 0.090, 0.090]
    xs = np.cumsum([0.010] + w[:-1])
    rowh = 0.30
    fig = plt.figure(figsize=(11.0, 0.95 + rowh * (len(rk) + 1)))
    ax = fig.add_axes([0, 0, 1, 1]); ax.axis("off")
    H = rowh / (0.95 + rowh * (len(rk) + 1))        # one row in axes units
    y = 1.0 - 0.6 * H
    for x, h in zip(xs, hdr):
        ax.text(x, y, h, transform=ax.transAxes, fontsize=10.4, fontweight="bold", va="top")
    ax.plot([0.010, sum(w)], [y - 1.05 * H] * 2, transform=ax.transAxes,
            color="#333333", lw=1.1)
    y -= 1.5 * H
    for r in rk.itertuples():
        mod = str(r.best_module)
        sig = r.raw_p < 0.05
        # The module cell is the only coloured thing in the row: it is a category
        # label, so it gets a chip rather than text colour alone.
        ax.add_patch(plt.Rectangle((xs[3] - 0.006, y - 0.80 * H), w[3] - 0.012, 0.95 * H,
                                   transform=ax.transAxes, facecolor=fill(mod),
                                   edgecolor=ink(mod), lw=0.8, zorder=0))
        cells = [str(int(r.rank)), str(r.clinical_variable), str(int(r.n)),
                 mod.replace("ME", ""), f"{r.rho:+.2f}", f"{r.raw_p:.4f}", f"{r.q_BH:.2f}"]
        for k, (x, cell) in enumerate(zip(xs, cells)):
            ax.text(x, y, cell, transform=ax.transAxes, fontsize=9.8, va="top",
                    color=ink(mod) if k == 3 else ("#111111" if sig else "#6a6a6a"),
                    fontweight="bold" if (k == 3 or (k == 5 and sig)) else "normal")
        y -= H
    n05 = int((rk_all["raw_p"] < 0.05).sum())
    nq = int((rk_all["q_BH"] < 0.05).sum())
    ax.text(0.010, y - 0.3 * H,
            f"Top {len(rk)} of {len(rk_all)} traits; the full ranking is the "
            f"{tag}_trait_ranking sheet of wgcna.xlsx.  "
            f"{n05} traits reach RAW p<0.05 for some module (grey rows do not); "
            f"{nq} reach q<0.05. The p column is UNCORRECTED.",
            transform=ax.transAxes, fontsize=9.4, va="top", color="#444444")
    out = os.path.join(OUT, f"{tag}_trait_ranking_table.png")
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    log.info("%s: trait ranking table (top %d of %d; %d at raw p<0.05) -> %s",
             tag, len(rk), len(rk_all), n05, os.path.basename(out))


def module_members(tag: str, ncol_max: int = 4) -> None:
    """Figure 13c: the taxa inside each real module, ranked by kME."""
    mods = _read(f"{tag}_modules.csv")
    if mods is None or not len(mods):
        log.warning("no %s_modules.csv; skipping", tag)
        return
    sizes = mods.groupby("module").size().sort_values(ascending=False)
    real = [m for m in sizes.index if str(m).lower() != "grey"]
    if not real:
        log.warning("%s: only the grey bin exists; nothing to list", tag)
        return
    cols = {m: (mods[mods["module"] == m].sort_values("kME", ascending=False)
                .reset_index(drop=True)) for m in real}
    nrow = max(len(d) for d in cols.values())
    ncol = min(len(real), ncol_max)
    colw = 1.0 / ncol
    # Aspect decides how large this renders on the report page, so keep it near
    # square rather than letting three columns make a short wide strip.
    rowh = 0.40
    fig = plt.figure(figsize=(3.15 * ncol, 1.25 + rowh * (nrow + 2)))
    ax = fig.add_axes([0, 0, 1, 1]); ax.axis("off")
    H = rowh / (1.25 + rowh * (nrow + 2))
    for j, m in enumerate(real[:ncol]):
        d = cols[m]
        x0 = j * colw + 0.012
        y = 1.0 - 0.7 * H
        ax.add_patch(plt.Rectangle((x0 - 0.008, y - 1.05 * H), colw - 0.020, 1.25 * H,
                                   transform=ax.transAxes, facecolor=fill(m),
                                   edgecolor=ink(m), lw=1.2, zorder=0))
        ax.text(x0, y, f"ME{m}  ({len(d)} taxa)", transform=ax.transAxes,
                fontsize=11.6, fontweight="bold", va="top", color=ink(m))
        y -= 1.7 * H
        ax.text(x0, y, "kME", transform=ax.transAxes, fontsize=8.6,
                fontweight="bold", va="top", color="#555555")
        ax.text(x0 + 0.052, y, "taxon", transform=ax.transAxes, fontsize=8.6,
                fontweight="bold", va="top", color="#555555")
        y -= H
        for r in d.itertuples():
            ax.text(x0, y, f"{r.kME:.2f}", transform=ax.transAxes, fontsize=8.8,
                    va="top", family="monospace", color=ink(m))
            ax.text(x0 + 0.052, y, str(r.taxon)[:40], transform=ax.transAxes,
                    fontsize=8.8, va="top", fontstyle="italic", color="#111111")
            y -= H
    grey = int(sizes.get("grey", 0))
    ax.text(0.012, 0.012,
            f"Ranked by kME, the taxon's correlation with its own module eigentaxon, so the "
            f"top of each column is that module's hub. The grey bin ({grey} taxa) is NOT a "
            f"module — it is everything that joined none — and is not listed.",
            transform=ax.transAxes, fontsize=9.0, va="bottom", color="#444444")
    out = os.path.join(OUT, f"{tag}_module_members.png")
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    log.info("%s: module membership table (%s) -> %s",
             tag, ", ".join(f"{m}={len(cols[m])}" for m in real[:ncol]), os.path.basename(out))


def main():
    for tag in ("asd", "all"):
        ranking_table(tag)
        module_members(tag)


if __name__ == "__main__":
    main()
