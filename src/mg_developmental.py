"""Within-group developmental taxon trajectories, run identically for both groups.

The pipeline already mapped the neurotypical age trajectory (control-only) as a
reference. This script runs the SAME analysis for BOTH groups from one code
path, so the autism trajectory is directly comparable to the control one rather
than being a near-copy that can drift.

For each group independently:
  * omnibus Kruskal-Wallis per taxon across 0-7 / 8-12 / 13+, BH-FDR;
  * pairwise Mann-Whitney between adjacent and extreme age bands, BH-FDR
    within each contrast;
  * a direct comparison of the two trajectories: do the same taxa move, and in
    the same direction, in autism as in controls?

Output -> results/metagenomics/developmental/
"""
from __future__ import annotations

import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests

import mm_common as C

log = C.get_logger("developmental")
OUT = os.path.join(C.RESULTS, "metagenomics", "developmental")
C.set_style()
AGES = ["0-7", "8-12", "13+"]
CONTRASTS = [("0-7", "8-12"), ("8-12", "13+"), ("0-7", "13+")]
MIN_PER_BAND = 5


def trajectory(clr, cov, grp):
    """Omnibus + pairwise age-band tests for one diagnostic group."""
    idx = {a: [s for s in cov.index[cov["age_group"] == a] if cov.loc[s, "group"] == grp]
           for a in AGES}
    log.info("[%s] samples per age band: %s", grp, {a: len(v) for a, v in idx.items()})
    if not all(len(v) >= MIN_PER_BAND for v in idx.values()):
        log.info("[%s] a band has <%d samples; omnibus test skipped", grp, MIN_PER_BAND)
        return None, None, idx

    rows = []
    for t in clr.columns:
        vals = [clr.loc[idx[a], t].dropna() for a in AGES]
        if not all(len(v) >= MIN_PER_BAND for v in vals):
            continue
        try:
            p = stats.kruskal(*vals)[1]
        except Exception:
            continue
        rows.append({"taxon": t, "p": p, **{f"mean_{a}": v.mean() for a, v in zip(AGES, vals)}})
    omni = pd.DataFrame(rows)
    if len(omni):
        omni["qval"] = multipletests(omni["p"], method="fdr_bh")[1]
        omni = omni.sort_values("p").reset_index(drop=True)

    prows = []
    for a, b in CONTRASTS:
        sub = []
        for t in clr.columns:
            x, y = clr.loc[idx[a], t].dropna(), clr.loc[idx[b], t].dropna()
            if len(x) < MIN_PER_BAND or len(y) < MIN_PER_BAND:
                continue
            try:
                p = stats.mannwhitneyu(x, y)[1]
            except Exception:
                continue
            sub.append({"comparison": f"{a}_vs_{b}", "taxon": t,
                        "delta": y.mean() - x.mean(), "p": p})
        sdf = pd.DataFrame(sub)
        if len(sdf):
            sdf["qval"] = multipletests(sdf["p"], method="fdr_bh")[1]
            prows.append(sdf)
    pair = pd.concat(prows, ignore_index=True) if prows else pd.DataFrame()
    return omni, pair, idx


def main():
    C.ensure_dirs(OUT)
    clr = pd.read_csv(os.path.join(C.PRE, "metagenomics_clr.tsv"), sep="\t", index_col=0)
    cov = pd.read_csv(os.path.join(C.PRE, "covariates.tsv"), sep="\t", index_col=0)
    cov = cov.loc[clr.index]

    res, summary = {}, []
    for grp in ["control", "autism"]:
        omni, pair, idx = trajectory(clr, cov, grp)
        res[grp] = (omni, pair, idx)
        if omni is None:
            continue
        omni.to_csv(os.path.join(OUT, f"dev_{grp}_taxa.csv"), index=False)
        pair.to_csv(os.path.join(OUT, f"dev_{grp}_pairwise.csv"), index=False)
        n_sig = int((omni["qval"] < 0.05).sum())
        pc = {c: int((g["qval"] < 0.05).sum()) for c, g in pair.groupby("comparison")} if len(pair) else {}
        summary.append({"group": grp, "n_taxa_tested": len(omni), "n_omnibus_q05": n_sig,
                        "n_per_band": str({a: len(v) for a, v in idx.items()}),
                        "pairwise_sig": str(pc)})
        log.info("[%s] omnibus age-varying taxa q<0.05: %d of %d | pairwise: %s",
                 grp, n_sig, len(omni), pc)

        # ---- heatmap of the leading age-varying taxa ---- #
        top = omni.head(20)
        if len(top):
            M = top[[f"mean_{a}" for a in AGES]].values
            Mz = (M - M.mean(axis=1, keepdims=True)) / np.where(
                M.std(axis=1, keepdims=True) == 0, 1, M.std(axis=1, keepdims=True))
            fig, ax = plt.subplots(figsize=(5.6, 6.0))
            im = ax.imshow(Mz, cmap=C.DIVERGING, vmin=-2, vmax=2, aspect="auto")
            ax.set_xticks(range(len(AGES))); ax.set_xticklabels(AGES, fontsize=12)
            ax.set_yticks(range(len(top)))
            ax.set_yticklabels([f"{t[:36]}{'*' if q < 0.05 else ''}"
                                for t, q in zip(top["taxon"], top["qval"])], fontsize=9)
            ax.set_title(f"{grp.capitalize()}: taxa varying across age bands\n"
                         f"{n_sig} of {len(omni)} at q<0.05 (* significant)", fontsize=13.5)
            fig.colorbar(im, ax=ax, shrink=0.6, label="z-scored mean CLR")
            fig.tight_layout()
            fig.savefig(os.path.join(OUT, f"dev_{grp}_taxa.png"), dpi=300); plt.close(fig)

        # ---- pairwise volcanoes ---- #
        if len(pair):
            fig, axes = plt.subplots(1, 3, figsize=(12, 4))
            for ax, (a, b) in zip(axes, CONTRASTS):
                sub = pair[pair["comparison"] == f"{a}_vs_{b}"]
                col = np.where(sub["qval"] >= 0.05, "#B0B0B0",
                               np.where(sub["delta"] > 0, C.SIG_UP, C.SIG_DOWN))
                ax.scatter(sub["delta"], -np.log10(sub["p"]), s=10, c=col, alpha=0.8)
                ax.axvline(0, lw=0.6, color="grey")
                ax.set_xlabel(f"mean CLR change ({a} -> {b})", fontsize=12)
                ax.set_ylabel("$-\\log_{10}p$", fontsize=12)
                ax.set_title(f"{a} vs {b} ({int((sub['qval'] < 0.05).sum())} sig)", fontsize=13.5)
            fig.suptitle(f"{grp.capitalize()}: pairwise developmental contrasts", fontsize=15)
            fig.tight_layout()
            fig.savefig(os.path.join(OUT, f"dev_{grp}_pairwise.png"), dpi=300); plt.close(fig)

    # ---- do the two trajectories agree? ---- #
    oc, oa = res["control"][0], res["autism"][0]
    if oc is not None and oa is not None:
        m = oc.merge(oa, on="taxon", suffixes=("_ctrl", "_asd"))
        # trajectory slope proxy: oldest band minus youngest band
        m["slope_ctrl"] = m["mean_13+_ctrl"] - m["mean_0-7_ctrl"]
        m["slope_asd"] = m["mean_13+_asd"] - m["mean_0-7_asd"]
        r, pr = stats.pearsonr(m["slope_ctrl"], m["slope_asd"])
        same_dir = float(((m["slope_ctrl"] > 0) == (m["slope_asd"] > 0)).mean())
        sig_c = set(oc[oc["qval"] < 0.05]["taxon"]); sig_a = set(oa[oa["qval"] < 0.05]["taxon"])
        shared = sorted(sig_c & sig_a)
        m.to_csv(os.path.join(OUT, "trajectory_comparison.csv"), index=False)
        log.info("trajectory agreement: slope r=%.3f (p=%.3g), same direction in %.0f%% of taxa; "
                 "significant in control=%d, autism=%d, shared=%d",
                 r, pr, 100 * same_dir, len(sig_c), len(sig_a), len(shared))
        summary.append({"group": "comparison", "n_taxa_tested": len(m),
                        "n_omnibus_q05": len(shared),
                        "n_per_band": f"slope_r={r:.3f}",
                        "pairwise_sig": f"same_direction={100*same_dir:.0f}%"})

        fig, ax = plt.subplots(figsize=(5.8, 5.2))
        col = ["#B0B0B0"] * len(m)
        for i, t in enumerate(m["taxon"]):
            if t in sig_c and t in sig_a: col[i] = C.SIG_UP
            elif t in sig_c: col[i] = C.GROUP_COLORS["control"]
            elif t in sig_a: col[i] = C.GROUP_COLORS["autism"]
        ax.scatter(m["slope_ctrl"], m["slope_asd"], s=14, c=col, alpha=0.85)
        lim = np.nanmax(np.abs(np.r_[m["slope_ctrl"], m["slope_asd"]])) * 1.05
        ax.plot([-lim, lim], [-lim, lim], ls="--", lw=0.8, color="grey")
        ax.axhline(0, lw=0.5, color="grey"); ax.axvline(0, lw=0.5, color="grey")
        ax.set_xlabel("control trajectory (mean CLR, 13+ minus 0-7)")
        ax.set_ylabel("autism trajectory (13+ minus 0-7)")
        ax.set_title(f"Do the two age trajectories agree?\nr={r:.2f}, same direction in "
                     f"{100*same_dir:.0f}% of taxa", fontsize=13.5)
        fig.tight_layout()
        fig.savefig(os.path.join(OUT, "trajectory_comparison.png"), dpi=300); plt.close(fig)

    pd.DataFrame(summary).to_csv(os.path.join(OUT, "summary.csv"), index=False)
    log.info("developmental trajectories complete -> %s", os.path.relpath(OUT, C.ROOT))


if __name__ == "__main__":
    main()
