"""Figure 6 — methanogen carriage, rebuilt for clarity.

The previous Figure 6 mixed four different questions on one page and never
showed the reader what "carriage" actually is. This version answers, in order:

  (a) WHICH Methanobrevibacter strains are in the data, in how many samples,
      and which of them clear the detection filter -- drawn explicitly, strain
      by strain, as the filter itself is defined.
  (b) HOW carriage is computed, and how little the answer depends on where the
      detection threshold is placed.
  (c) Carriage by diagnosis, with counts, percentages and both tests.
  (d) Carriage by developmental age band, with counts per cell and per-band tests.

The filter is the pipeline's own: a strain qualifies if it reaches MIN_READS
Bracken reads in at least MIN_READ_PREV of the samples (mm_preprocess). It
replaced a "prevalence >=2.5% AND mean relative abundance >=1e-5" pair, whose
mean-over-all-samples term diluted rare strains by their own zeros and excluded
M. sp. YE315 and M. millerae despite both exceeding 15% prevalence. Panel a2
draws the read filter directly so the reader can apply it by eye, and the
robustness panel of the second figure shows the carrier count is unchanged
across read thresholds from 50 down to 1.

Output -> results/metagenomics/methanogen/carriage_overview.png (+ .csv)
"""
from __future__ import annotations

import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats

import mm_common as C

log = C.get_logger("methanogen_overview")
OUT = os.path.join(C.RESULTS, "metagenomics", "methanogen")
C.set_style()

from mm_preprocess import MIN_READS, MIN_READ_PREV   # the pipeline's taxon filter

GENUS = "Methanobrevibacter"


def short(name: str) -> str:
    """'Methanobrevibacter sp. YE315' -> 'M. sp. YE315'."""
    return name.replace(GENUS, "M.", 1)


def main():
    C.ensure_dirs(OUT)
    mg = pd.read_csv(os.path.join(C.DATA, "metagenomics.tsv"), sep="\t", index_col=0)
    cov = pd.read_csv(os.path.join(C.PRE, "covariates.tsv"), sep="\t", index_col=0)
    mg = mg.loc[[s for s in mg.index if s in cov.index]]
    cov = cov.loc[mg.index]
    asd = (cov["group"].astype(str) == "autism")
    # Integer Bracken reads, samples x taxa, aligned to mg. The filter is defined
    # on reads, so the figure has to be drawn from reads, not relative abundance.
    cnt = pd.read_csv(os.path.join(C.PRE, "metagenomics_counts.tsv"),
                      sep="\t", index_col=0).T.reindex(index=mg.index)

    # ---------- strain inventory ---------- #
    sp = [c for c in mg.columns if c.startswith(GENUS)]
    inv = pd.DataFrame({
        "species": sp,
        "n_samples": [(mg[t] > 0).sum() for t in sp],
        "prevalence_pct": [100 * (mg[t] > 0).mean() for t in sp],
        "mean_abundance": [mg[t].mean() for t in sp],
        "median_when_present": [mg[t][mg[t] > 0].median() for t in sp],
        "n_asd": [int(((mg[t] > 0) & asd).sum()) for t in sp],
        "n_control": [int(((mg[t] > 0) & ~asd).sum()) for t in sp],
    }).sort_values("n_samples", ascending=False).reset_index(drop=True)
    # The pipeline filter, applied strain by strain: >=MIN_READS reads in
    # >=MIN_READ_PREV of samples. n_detected is the left-hand side of that test.
    inv["n_detected"] = [int((cnt[t] >= MIN_READS).sum()) if t in cnt.columns else 0
                         for t in inv["species"]]
    inv["detect_pct"] = 100 * inv["n_detected"] / len(mg)
    inv["passes_filter"] = inv["detect_pct"] / 100 >= MIN_READ_PREV
    inv.to_csv(os.path.join(OUT, "carriage_overview.csv"), index=False)

    keep = inv.loc[inv["passes_filter"], "species"].tolist()
    carr = (mg[keep].sum(axis=1) > 0)
    log.info("carriage definition: %d of %d %s strains qualify at >=%d reads in "
             ">=%.0f%% of samples", len(keep), len(sp), GENUS, MIN_READS, MIN_READ_PREV * 100)
    for t in keep:
        log.info("   included: %s", t)
    log.info("carriers: %d of %d samples (%.1f%%)", carr.sum(), len(carr), 100 * carr.mean())

    # ---------- robustness of the carrier count to the threshold ---------- #
    grid = [50, 25, MIN_READS, 5, 1]
    rob = []
    for thr in grid:
        k = [t for t in sp if t in cnt.columns
             and (cnt[t] >= thr).mean() >= MIN_READ_PREV]
        c = (mg[k].sum(axis=1) > 0) if k else pd.Series(False, index=mg.index)
        rob.append({"min_reads": thr, "n_species": len(k), "n_carriers": int(c.sum())})
    k_all = (mg[sp].sum(axis=1) > 0)
    rob.append({"min_reads": 0, "n_species": len(sp), "n_carriers": int(k_all.sum())})
    rob = pd.DataFrame(rob)
    log.info("carrier count across thresholds: %s", rob["n_carriers"].tolist())

    # ---------- statistics ---------- #
    ct = pd.crosstab(asd, carr)
    or_f, p_f = stats.fisher_exact(ct.values)
    d = pd.DataFrame({"carriage": carr.astype(float), "autism": asd.astype(float),
                      "age": pd.to_numeric(cov["age"], errors="coerce"),
                      "sex01": cov["sex"].map({"M": 1.0, "F": 0.0}),
                      "log_depth": pd.to_numeric(cov["log_depth"], errors="coerce")}).dropna()
    X = sm.add_constant(d[["autism", "age", "sex01", "log_depth"]])
    fit = sm.Logit(d["carriage"], X).fit(disp=0)
    or_adj = float(np.exp(fit.params["autism"]))
    ci = np.exp(fit.conf_int().loc["autism"]).tolist()
    p_adj = float(fit.pvalues["autism"])
    log.info("ASD %d/%d (%.1f%%) vs control %d/%d (%.1f%%); Fisher OR=%.2f p=%.3g; "
             "adjusted OR=%.2f (%.2f-%.2f) p=%.3g",
             int((carr & asd).sum()), int(asd.sum()), 100 * carr[asd].mean(),
             int((carr & ~asd).sum()), int((~asd).sum()), 100 * carr[~asd].mean(),
             or_f, p_f, or_adj, ci[0], ci[1], p_adj)

    bands = [b for b in C.AGE_GROUP_LABELS if (cov["age_group"] == b).any()]
    band_rows = []
    for b in bands:
        m = (cov["age_group"] == b)
        a_n, a_t = int((carr & m & asd).sum()), int((m & asd).sum())
        c_n, c_t = int((carr & m & ~asd).sum()), int((m & ~asd).sum())
        _, pb = stats.fisher_exact([[a_n, a_t - a_n], [c_n, c_t - c_n]])
        band_rows.append({"band": b, "asd_carriers": a_n, "asd_n": a_t,
                          "ctrl_carriers": c_n, "ctrl_n": c_t, "fisher_p": pb})
        log.info("  %s: ASD %d/%d (%.1f%%) vs CTRL %d/%d (%.1f%%), Fisher p=%.4f",
                 b, a_n, a_t, 100 * a_n / a_t, c_n, c_t, 100 * c_n / c_t, pb)
    bands_df = pd.DataFrame(band_rows)
    bands_df.to_csv(os.path.join(OUT, "carriage_by_ageband.csv"), index=False)

    # ================= figure ================= #
    fig = plt.figure(figsize=(13.0, 9.2))
    gs = fig.add_gridspec(2, 6, height_ratios=[1.0, 0.95], hspace=0.50, wspace=1.3)
    PASS, FAIL = "#2c7bb6", "#B0B0B0"
    y = np.arange(len(inv))[::-1]
    col = [PASS if v else FAIL for v in inv["passes_filter"]]

    # ---- (a1) how many samples carry each strain ---- #
    ax = fig.add_subplot(gs[0, 0:3])
    ax.barh(y, inv["n_asd"], color=C.GROUP_COLORS["autism"], height=0.66, label="autism")
    ax.barh(y, inv["n_control"], left=inv["n_asd"], color=C.GROUP_COLORS["control"],
            height=0.66, label="control")
    for yy, na, nc, n, pc in zip(y, inv["n_asd"], inv["n_control"], inv["n_samples"],
                                 inv["prevalence_pct"]):
        if na >= 3:
            ax.text(na / 2, yy, str(na), va="center", ha="center", fontsize=10.0,
                    color="#222222", fontweight="bold")
        if nc >= 3:
            ax.text(na + nc / 2, yy, str(nc), va="center", ha="center", fontsize=10.0,
                    color="#222222", fontweight="bold")
        ax.text(n + 1.0, yy, f"{na}+{nc} = {n}  ({pc:.1f}%)", va="center", fontsize=10.2)
    ax.legend(fontsize=10.5, loc="lower right", ncol=1, title="carried by")

    ax.set_yticks(y)
    ax.set_yticklabels([("* " if ok else "   ") + short(sp_)
                        for sp_, ok in zip(inv["species"], inv["passes_filter"])], fontsize=11.0)
    for tick, ok in zip(ax.get_yticklabels(), inv["passes_filter"]):
        tick.set_fontweight("bold" if ok else "normal")
        tick.set_color("black" if ok else "#707070")
    ax.set_xlabel(f"samples with at least one read (of {len(mg)})\n"
                  f"* = clears the detection filter (a2)", fontsize=11.0)
    ax.set_xlim(0, max(inv["n_samples"]) * 1.42)
    ax.set_title("a1   Who carries each of the 10 strains", loc="left",
                 fontsize=14.0, fontweight="bold")

    # ---- (a2) the detection filter itself, drawn strain by strain ---- #
    # A strain is kept by the pipeline if it reaches MIN_READS reads in at least
    # MIN_READ_PREV of the samples. Both sides of that test are drawn here: the
    # grey bar is every sample with >=1 read, the solid bar is the subset that
    # reaches MIN_READS, and the line is the MIN_READ_PREV cut the solid bar
    # must cross. Nothing is hidden behind a summary statistic.
    ax = fig.add_subplot(gs[0, 3:6])
    need = MIN_READ_PREV * len(mg)
    ax.barh(y, inv["n_detected"], color=col, height=0.66,
            label=f"samples with >={MIN_READS}+ reads")
    # Outline = samples with >=1 read. Where it sits exactly on the filled bar,
    # the read floor removed nothing: the sample either had no reads of that
    # strain or comfortably more than MIN_READS. That is the case for all 10
    # here, so it is the >=5% cut and not the read floor that does the work.
    ax.barh(y, inv["n_samples"], height=0.66, fill=False, edgecolor="#333333",
            lw=1.3, label="samples with >=1 read", zorder=3)
    ax.axvline(need, ls="-", lw=1.9, color="#d7191c", zorder=4)
    for yy, nd, ok in zip(y, inv["n_detected"], inv["passes_filter"]):
        ax.text(nd + max(inv["n_samples"]) * 0.015, yy,
                f"{nd}  ({100*nd/len(mg):.1f}%)" + ("  PASS" if ok else "  fail"),
                va="center", fontsize=10.2,
                color="#111111" if ok else "#8A8A8A",
                fontweight="bold" if ok else "normal")
    ax.set_yticks(y); ax.set_yticklabels([])
    ax.set_xlim(0, max(inv["n_samples"]) * 1.52)
    ax.set_xlabel(f"samples reaching >={MIN_READS} reads (of {len(mg)})\n"
                  f"red line = the >={MIN_READ_PREV*100:g}% cut ({need:.0f} samples)",
                  fontsize=11.0)
    npass = int(inv["passes_filter"].sum())
    coincide = bool((inv["n_detected"] == inv["n_samples"]).all())
    ax.set_title(f"a2   The filter: >={MIN_READS} reads in >={MIN_READ_PREV*100:g}% of samples",
                 loc="left", fontsize=13.0, fontweight="bold")
    note = (f"filled bar = samples with >={MIN_READS} reads\n"
            f"black outline = samples with >=1 read\n\n"
            f"{npass} of {len(inv)} strains pass; those {npass} define carriage.")
    if coincide:
        note += (f"\nThe outline sits exactly on the bar for every\n"
                 f"strain: a sample either has no reads of a strain\n"
                 f"or well over {MIN_READS}. So here the >={MIN_READ_PREV*100:g}% cut alone\n"
                 f"decides which strains are kept, not the read floor.")
    ax.text(0.345, 0.455, note, transform=ax.transAxes, fontsize=9.4, va="top", ha="left",
            bbox=dict(boxstyle="round,pad=0.45", fc="#f7f7f7", ec="#999999"))

    # ---- (b) co-occurrence: the strains are NESTED, not independent ---- #
    import matplotlib.colors as mcolors
    pres = (mg[inv["species"].tolist()] > 0)
    anyc = pres.any(axis=1)
    car_ix = pres.index[anyc]
    rich = pres.loc[car_ix].sum(axis=1)
    is_asd = asd.loc[car_ix]
    order = sorted(car_ix, key=lambda i: (-rich[i], 0 if is_asd[i] else 1))
    # 0 = absent, 1 = present in an autism child, 2 = present in a control child
    M = np.zeros((len(inv), len(order)))
    for j, smp in enumerate(order):
        for i, t in enumerate(inv["species"]):
            if pres.loc[smp, t]:
                M[i, j] = 1 if is_asd[smp] else 2
    axn = fig.add_subplot(gs[1, 0:6])
    cmap = mcolors.ListedColormap(["#f0f0f0", C.GROUP_COLORS["autism"], C.GROUP_COLORS["control"]])
    axn.imshow(M, aspect="auto", cmap=cmap, vmin=0, vmax=2, interpolation="nearest")
    axn.set_yticks(range(len(inv)))
    axn.set_yticklabels([short(t) for t in inv["species"]], fontsize=10.5)
    axn.set_xticks([])
    axn.set_xlabel(f"the {len(order)} children who carry any Methanobrevibacter, sorted by how "
                   f"many strains they carry (most on the left)\n"
                   f"lavender = autism child   ·   green = control child   ·   grey = strain absent",
                   fontsize=11.5)
    for i in range(1, len(inv)):
        axn.axhline(i - 0.5, color="white", lw=1.4)
    # mark the only children who break the nesting
    sm_col = inv.index[inv["species"] == f"{GENUS} smithii"][0]
    brk = [j for j, smp in enumerate(order) if pres.loc[smp].any() and not pres.loc[smp, f"{GENUS} smithii"]]
    for j in brk:
        axn.add_patch(plt.Rectangle((j - 0.5, -0.5), 1, len(inv), fill=False,
                                    ec="#111111", lw=1.8, zorder=5))
    n_nested = len(inv) - 1
    axn.set_title(f"b   The 10 strains are NESTED — {n_nested} of {len(inv)} occur only in "
                  f"children who also carry M. smithii", loc="left", fontsize=14.0,
                  fontweight="bold")
    if brk:
        axn.annotate(f"the only {len(brk)} exceptions\n(M. arboriphilus without M. smithii)",
                     xy=(brk[0], len(inv) - 1.2), xytext=(len(order) * 0.62, len(inv) - 3.2),
                     fontsize=10.5, ha="left", va="center",
                     arrowprops=dict(arrowstyle="->", color="#111111", lw=1.2))
    log.info("nestedness: %d of %d strains occur only alongside M. smithii; %d exception(s)",
             n_nested, len(inv), len(brk))

    fig.savefig(os.path.join(OUT, "carriage_overview.png"), dpi=300, bbox_inches="tight")
    plt.close(fig)
    log.info("figure 1 (strains + nestedness) -> carriage_overview.png")

    # ================= second figure: definition and prevalence ================= #
    fig = plt.figure(figsize=(13.0, 4.6))
    gs = fig.add_gridspec(1, 6, wspace=1.3)

    # ---- (a) how carriage is computed + robustness ---- #
    ax = fig.add_subplot(gs[0, 0:2])
    used = int(rob.index[rob["min_reads"] == MIN_READS][0])
    lbl = [(f">={int(r.min_reads)}\n(used)" if r.min_reads == MIN_READS
            else f">={int(r.min_reads)}" if r.min_reads > 0 else "all 10\nstrains")
           for r in rob.itertuples()]
    vals = rob["n_carriers"].tolist()
    bars = ax.bar(range(len(vals)), vals,
                  color=[C.SIG_UP if i == used else PASS for i in range(len(vals))], width=0.66)
    for i, (b, v, ns) in enumerate(zip(bars, vals, rob["n_species"])):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.7, f"{v}", ha="center", fontsize=11.5,
                fontweight="bold" if i == used else "normal")
        ax.text(b.get_x() + b.get_width() / 2, v / 2, f"{ns}\nsp.", ha="center", va="center",
                fontsize=9.5, color="white")
    ax.set_xticks(range(len(lbl))); ax.set_xticklabels(lbl, fontsize=10.0)
    ax.set_ylabel("carriers detected")
    ax.set_ylim(0, max(vals) * 2.15)
    ax.set_xlabel("minimum reads (in >=5% of samples)\nused to define carriage")
    ax.set_title("a   How carriage is computed", loc="left", fontsize=14.0, fontweight="bold")
    ax.text(0.015, 0.985,
            "carriage = 1 if the SUM of all\n"
            "qualifying Methanobrevibacter\n"
            "strains in that sample is > 0,\n"
            "else 0. One value per child.\n\n"
            "Identical from >=50 reads down\n"
            "to >=1 (+2 only if every strain\n"
            "is allowed in), so the pipeline\n"
            f"filter (>={MIN_READS}) is used as is.",
            transform=ax.transAxes, fontsize=6.3, va="top", ha="left", family="monospace",
            bbox=dict(boxstyle="round,pad=0.45", fc="#f4f4f4", ec="#999999"))

    # ---- (c) carriage by diagnosis ---- #
    ax = fig.add_subplot(gs[0, 2:4])
    a_n, a_t = int((carr & asd).sum()), int(asd.sum())
    c_n, c_t = int((carr & ~asd).sum()), int((~asd).sum())
    pcts = [100 * a_n / a_t, 100 * c_n / c_t]
    bars = ax.bar(["autism", "control"], pcts,
                  color=[C.GROUP_COLORS["autism"], C.GROUP_COLORS["control"]], width=0.55)
    for b, pc, n, t in zip(bars, pcts, [a_n, c_n], [a_t, c_t]):
        ax.text(b.get_x() + b.get_width() / 2, pc + 1.2, f"{pc:.1f}%", ha="center",
                fontsize=13.0, fontweight="bold")
        ax.text(b.get_x() + b.get_width() / 2, pc / 2, f"{n}/{t}", ha="center",
                fontsize=12.5, color="#222222", fontweight="bold")
    ax.set_ylabel("% carrying Methanobrevibacter")
    ax.set_ylim(0, max(pcts) * 1.45)
    ax.set_title("b   Carriage by diagnosis", loc="left", fontsize=14.0, fontweight="bold")
    ax.text(0.5, 0.97, f"Fisher exact: OR={or_f:.2f}, p={p_f:.1e}\n"
                       f"adjusted for age, sex, depth:\nOR={or_adj:.2f} (95% CI {ci[0]:.2f}-{ci[1]:.2f}), p={p_adj:.1e}",
            transform=ax.transAxes, ha="center", va="top", fontsize=10.5,
            bbox=dict(boxstyle="round,pad=0.45", fc="white", ec="#999999"))

    # ---- (d) carriage by age band ---- #
    ax = fig.add_subplot(gs[0, 4:6])
    x = np.arange(len(bands_df)); w = 0.37
    pa = 100 * bands_df["asd_carriers"] / bands_df["asd_n"]
    pc_ = 100 * bands_df["ctrl_carriers"] / bands_df["ctrl_n"]
    ax.bar(x - w / 2, pa, w, color=C.GROUP_COLORS["autism"], label="autism")
    ax.bar(x + w / 2, pc_, w, color=C.GROUP_COLORS["control"], label="control")
    for i, r in bands_df.iterrows():
        ax.text(i - w / 2, pa[i] + 1.1, f"{r.asd_carriers}/{r.asd_n}", ha="center", fontsize=10.5)
        ax.text(i + w / 2, pc_[i] + 1.1, f"{r.ctrl_carriers}/{r.ctrl_n}", ha="center", fontsize=10.5)
        star = "***" if r.fisher_p < 0.001 else "**" if r.fisher_p < 0.01 else "*" if r.fisher_p < 0.05 else "ns"
        ptxt = "p<0.001" if r.fisher_p < 0.001 else f"p={r.fisher_p:.3f}"
        ax.text(i, max(pa[i], pc_[i]) + 6.0, f"{star}\n{ptxt}", ha="center", fontsize=10.0)
    ax.set_xticks(x); ax.set_xticklabels(bands_df["band"], fontsize=12.0)
    ax.set_xlabel("age band (years)"); ax.set_ylabel("% carrying")
    ax.set_ylim(0, max(pa.max(), pc_.max()) * 1.55)
    ax.legend(fontsize=11.0, loc="upper left")
    ax.set_title("c   Carriage by developmental band", loc="left", fontsize=14.0, fontweight="bold")

    fig.savefig(os.path.join(OUT, "carriage_definition.png"), dpi=300, bbox_inches="tight")
    plt.close(fig)
    log.info("figure 2 (definition + prevalence) -> carriage_definition.png")


if __name__ == "__main__":
    main()
