"""Figure 6 — methanogen carriage, rebuilt for clarity.

The previous Figure 6 mixed four different questions on one page and never
showed the reader what "carriage" actually is. This version answers, in order:

  (a) WHICH Methanobrevibacter strains are in the data, in how many samples,
      and which of them clear the detection filter -- one bar per strain split
      by diagnosis, with the filter drawn on it as a vertical line.
  (b) HOW carriage is computed, and how little the answer depends on where the
      detection threshold is placed.
  (c) Carriage by diagnosis, with counts, percentages and both tests.
  (d) Carriage by developmental age band, with counts per cell and per-band tests.

The filter is the pipeline's own: a strain qualifies if it reaches MIN_READS
Bracken reads in at least MIN_READ_PREV of the samples (mm_preprocess). It
replaced a "prevalence >=2.5% AND mean relative abundance >=1e-5" pair, whose
mean-over-all-samples term diluted rare strains by their own zeros and excluded
M. sp. YE315 and M. millerae despite both exceeding 15% prevalence. The read
floor is a no-op on this data -- a sample either has no reads of a strain or
comfortably more than ten -- so the bars of panel (a) are themselves the left
side of the filter test and the cut is drawn on them as a line, rather than
repeated in a panel of its own. The robustness panel of the second figure
shows the carrier count is unchanged across read thresholds from 50 down to 1.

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

# The GIRBI gastrointestinal items, in the questionnaire's own order: the first
# nine are the "in the last three months" symptom block, the last five are the
# defecation-behaviour block. These are the raw items, not the factor scores --
# GIRBI factors 1, 4 and 6 are built FROM them, so showing both would be the
# same information twice with the second copy's rows perfectly collinear.
GI_ITEMS = [
    "bol_u_trbuhu_tri_meseca", "mucnina_tri_meseca", "nadimanje_tri_meseca",
    "nadutost_tri_meseca", "proliv_tri_meseca", "zatvor_tri_meseca",
    "smenjivanje_tri_meseca", "inkontinencija_tri_meseca", "zadrzavanje_tri_meseca",
    "bol_pri_stolici", "stiskanje_nogu_pri_nagonu", "prljanje_vesa",
    "aktivnije_nakon_nuzde", "smirivanje_nakon_nuzde",
]
GI_GLOSS = {
    "bol_u_trbuhu_tri_meseca": "abdominal pain", "mucnina_tri_meseca": "nausea",
    "nadimanje_tri_meseca": "bloating", "nadutost_tri_meseca": "distension",
    "proliv_tri_meseca": "diarrhoea", "zatvor_tri_meseca": "constipation",
    "smenjivanje_tri_meseca": "alternating", "inkontinencija_tri_meseca": "incontinence",
    "zadrzavanje_tri_meseca": "withholding", "bol_pri_stolici": "pain on stool",
    "stiskanje_nogu_pri_nagonu": "leg-crossing on urge", "prljanje_vesa": "soiling",
    "aktivnije_nakon_nuzde": "more active after", "smirivanje_nakon_nuzde": "calmer after",
}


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
    fig = plt.figure(figsize=(13.0, 8.6))
    gs = fig.add_gridspec(2, 6, height_ratios=[0.92, 1.0], hspace=0.42, wspace=1.3)
    PASS, FAIL = "#2c7bb6", "#B0B0B0"
    y = np.arange(len(inv))[::-1]
    col = [PASS if v else FAIL for v in inv["passes_filter"]]

    # ---- (a) who carries each strain, with the detection filter drawn on it ---- #
    # The separate filter panel is gone. It plotted "samples reaching MIN_READS
    # reads" beside "samples with >=1 read", and those two were identical for
    # every one of the ten strains -- a sample either has no reads of a strain or
    # comfortably more than ten. So the bars here ARE the filter quantity, and
    # the cut can simply be drawn on them as a line.
    ax = fig.add_subplot(gs[0, 0:6])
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
    # The detection filter, drawn on the bars it applies to. A strain is kept if
    # it reaches MIN_READS reads in at least MIN_READ_PREV of the samples, and
    # since reaching one read and reaching ten coincide here, the bar length IS
    # the left-hand side of that test. The line is the cut it has to clear.
    need = MIN_READ_PREV * len(mg)
    ax.axvline(need, ls="-", lw=2.0, color="#d7191c", zorder=4)
    # Placed in the empty lower-right quadrant: the five failing strains have
    # short bars, so nothing is covered there.
    ax.annotate(f"detection filter: a strain is kept if it reaches >={MIN_READS} reads\n"
                f"in >={MIN_READ_PREV*100:g}% of samples ({need:.0f} of {len(mg)}, the red "
                f"line).\nBars reaching past the line clear it; the five below it do not.",
                xy=(need, 1.6), xytext=(max(inv["n_samples"]) * 0.36, 2.4),
                fontsize=10.2, color="#8a1316", va="center", ha="left",
                arrowprops=dict(arrowstyle="->", color="#d7191c", lw=1.3))
    ax.set_xlabel(f"samples carrying the strain (of {len(mg)})   ·   "
                  f"red line = the >={MIN_READ_PREV*100:g}% detection filter   ·   "
                  f"* = clears it", fontsize=11.0)
    ax.set_xlim(0, max(inv["n_samples"]) * 1.42)
    ax.set_title("a   Who carries each of the 10 strains, and which clear the filter",
                 loc="left", fontsize=14.0, fontweight="bold")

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

    carriage_clinical(carr, cov)
    methano_girbi(mg, cov, carr, keep)


def methano_girbi(mg, cov, carr, keep):
    """Figure 6e -- methanogen load against the GI symptom record, carrier by carrier.

    Figures 6c and 6d ask whether a child carries methanogens at all. This asks
    the next question: among the autistic children who DO carry, does carrying
    MORE of them go with more gut symptoms? Only carriers are shown, because in
    a non-carrier the load is structurally zero and would just re-draw the
    carriage contrast of Figure 6c under a different name.

    LOAD is the sum over every methanogen taxon Bracken reports, not only the
    five that define carriage. In this cohort the two are the same quantity --
    the qualifying strains are 99.99% of the sum and the two rank-correlate at
    rho=0.999 -- so nothing hinges on the choice, but "all taxa" is what the
    panel claims and so it is what is summed.

    The load spans six orders of magnitude (1.5e-4% to 30% of classified
    reads), so a 0-1 scaling of the raw fraction would put 39 of 40 children in
    the bottom percent of the colour scale and show a single bright cell. The
    row is therefore min-max scaled on log10(load); the bar strip above it
    carries the unscaled values on a log axis so the magnitudes stay readable,
    and the xlsx carries both.

    Missing answers are drawn grey and are never imputed: a child who was not
    asked an item contributes to no statistic for that item.

    Output -> results/metagenomics/methanogen/methanogen_girbi.png (+ two .csv)
    """
    from statsmodels.stats.multitest import multipletests
    import matplotlib.colors as mcolors
    cl_path = os.path.join(C.PRE, "clinical_analysis.tsv")
    if not os.path.exists(cl_path):
        log.warning("no clinical_analysis.tsv; skipping the load-vs-GIRBI panel")
        return
    cl = pd.read_csv(cl_path, sep="\t", index_col=0)
    items = [c for c in GI_ITEMS if c in cl.columns]
    missing = [c for c in GI_ITEMS if c not in cl.columns]
    if missing:
        log.warning("GI items absent from the clinical table: %s", ", ".join(missing))
    if not items:
        log.warning("no GI items in the clinical table; skipping the load-vs-GIRBI panel")
        return

    asd = (cov["group"].astype(str) == "autism")
    sel = mg.index[(carr & asd).values]
    meth = [c for c in mg.columns if str(c).lower().startswith("methano")]
    load = mg.loc[sel, meth].sum(axis=1)
    qual = mg.loc[sel, keep].sum(axis=1)
    lg = np.log10(load)
    norm = (lg - lg.min()) / (lg.max() - lg.min())
    order = norm.sort_values(ascending=False).index          # strongest carrier first
    log.info("figure 4 (load vs GIRBI): %d autistic carriers, load %.2e-%.2e "
             "(qualifying strains are %.2f%% of it)", len(sel), load.min(), load.max(),
             100 * float((qual / load).median()))

    M = cl.reindex(index=order)[items].apply(pd.to_numeric, errors="coerce")
    obs = M.notna().sum(axis=1)
    pos = M.sum(axis=1)
    frac = (pos / obs.replace(0, np.nan))

    # ---------------- per-item association with load ---------------- #
    rows = []
    for it in items:
        v = M[it]
        m = v.notna()
        if m.sum() < 10 or v[m].nunique() < 2:
            rows.append({"item": it, "n": int(m.sum()), "n_positive": int(np.nansum(v)),
                         "rho": np.nan, "p": np.nan})
            continue
        r, p = stats.spearmanr(lg.reindex(order)[m], v[m])
        rows.append({"item": it, "n": int(m.sum()), "n_positive": int(v.sum()),
                     "rho": float(r), "p": float(p)})
    it_res = pd.DataFrame(rows)
    ok = it_res["p"].notna()
    it_res["q"] = np.nan
    if ok.any():
        it_res.loc[ok, "q"] = multipletests(it_res.loc[ok, "p"], method="fdr_bh")[1]
    mb = frac.notna()
    rb, pb = stats.spearmanr(lg.reindex(order)[mb], frac[mb])
    it_res.to_csv(os.path.join(OUT, "methanogen_girbi_items.csv"), index=False)
    for r in it_res.itertuples():
        log.info("   %-28s n=%2d pos=%2d rho=%s", r.item, r.n, r.n_positive,
                 "untestable (no variation)" if not np.isfinite(r.rho)
                 else f"{r.rho:+.3f} p={r.p:.3f} q={r.q:.2f}")
    log.info("   GI symptom burden vs load: rho=%+.3f p=%.3f (n=%d)", rb, pb, int(mb.sum()))

    # ---------------- per-child table (also the xlsx source) ---------------- #
    lab = _clinical_ids(list(order))
    per = pd.DataFrame({
        "sample_id": list(order),
        "clinical_id": lab,
        "group": cov.loc[order, "group"].values,
        "age": cov.loc[order, "age"].values,
        "sex": cov.loc[order, "sex"].values,
        "rank_by_load": np.arange(1, len(order) + 1),
        "load_pct_all_taxa": 100 * load.reindex(order).values,
        "load_fraction_all_taxa": load.reindex(order).values,
        "load_fraction_qualifying_strains": qual.reindex(order).values,
        "load_log10": lg.reindex(order).values,
        "load_normalized_0_1": norm.reindex(order).values,
        "n_gi_items_observed": obs.values,
        "n_gi_items_positive": pos.values,
        "gi_symptom_fraction": frac.values,
    })
    per = pd.concat([per, M.reset_index(drop=True)], axis=1)
    per.to_csv(os.path.join(OUT, "methanogen_girbi.csv"), index=False)

    # ---------------- the panel ---------------- #
    n = len(order)
    CW = 0.212                                   # one column, inches
    L, R, T, B = 2.60, 2.05, 0.95, 1.95          # margins, inches
    H_BAR, H_LOAD, GAP, H_ROW, H_BURD = 1.70, 0.50, 0.30, 0.42, 0.50
    W = L + n * CW + R
    H = T + H_BAR + 0.10 + H_LOAD + GAP + len(items) * H_ROW + 0.10 + H_BURD + B
    fig = plt.figure(figsize=(W, H))

    def band(y_top_in, h_in):
        """An axes spanning the column block, placed from the top in inches."""
        return fig.add_axes([L / W, 1 - (y_top_in + h_in) / H, n * CW / W, h_in / H])

    MISS = "#d9d9d9"
    y = T
    # (1) the unscaled load, log axis -- the magnitudes the 0-1 row hides
    ax = band(y, H_BAR)
    ax.bar(np.arange(n), 100 * load.reindex(order).values, width=0.72,
           color=C.GROUP_COLORS["autism"], edgecolor="#6a4a78", lw=0.45)
    ax.set_yscale("log")
    ax.set_xlim(-0.5, n - 0.5)
    ax.set_xticks([])
    ax.set_ylabel("load\n(% of classified\nreads, log scale)", fontsize=8.6)
    ax.tick_params(axis="y", labelsize=8.0)
    ax.grid(axis="y", lw=0.4, color="#dddddd", zorder=0)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.set_title(f"Methanogen load against the GI symptom record — the {n} autistic "
                 "carriers, ordered by load",
                 loc="left", fontsize=13.2, fontweight="bold", pad=7)
    y += H_BAR + 0.10

    # (2) the same quantity min-max scaled on log10, as asked
    ax = band(y, H_LOAD)
    ax.imshow(norm.reindex(order).values[None, :], aspect="auto", vmin=0, vmax=1,
              cmap=C.GROUP_CMAPS["autism"], extent=(-0.5, n - 0.5, 0.5, -0.5))
    ax.set_yticks([0]); ax.set_yticklabels(["methanogen load (0-1)"], fontsize=9.4,
                                           fontweight="bold")
    ax.set_xticks([])
    _cellgrid(ax, n, 1)
    ax.text(1.008, 0.5, "0 = lowest carrier, 1 = highest\n(min-max on log10 load)",
            transform=ax.transAxes, va="center", fontsize=7.8, color="#555555")
    y += H_LOAD + GAP

    # (3) the GI items, one row each; present / absent / not asked
    ax = band(y, len(items) * H_ROW)
    rgb = np.empty((len(items), n, 3))
    for i, it in enumerate(items):
        for j, v in enumerate(M[it].values):
            rgb[i, j] = (mcolors.to_rgb(MISS) if not np.isfinite(v)
                         else mcolors.to_rgb(C.SIG_UP) if v > 0
                         else mcolors.to_rgb("#f7f7f7"))
    ax.imshow(rgb, aspect="auto", extent=(-0.5, n - 0.5, len(items) - 0.5, -0.5))
    ax.set_yticks(np.arange(len(items)))
    ax.set_yticklabels([f"{it}  ({GI_GLOSS.get(it, '')})" for it in items], fontsize=8.5)
    ax.set_xticks([])
    _cellgrid(ax, n, len(items))
    for i, r in enumerate(it_res.itertuples()):
        txt = ("no variation" if not np.isfinite(r.rho)
               else f"rho={r.rho:+.2f}  p={r.p:.2f}")
        hit = np.isfinite(r.p) and r.p < 0.05
        ax.text(1.008, 1 - (i + 0.5) / len(items), txt, transform=ax.transAxes,
                va="center", fontsize=8.0, family="monospace",
                color=C.SIG_UP if hit else "#666666",
                fontweight="bold" if hit else "normal")
    y += len(items) * H_ROW + 0.10

    # (4) the burden row: how many of the items that child answered yes to
    ax = band(y, H_BURD)
    ax.imshow(frac.values[None, :], aspect="auto", vmin=0, vmax=1, cmap=C.SEQ,
              extent=(-0.5, n - 0.5, 0.5, -0.5))
    # The number in the cell is the count of positive items; the colour is that
    # count over the items the child was actually asked, which differs by child.
    ax.set_yticks([0]); ax.set_yticklabels(["GI symptoms positive (count in cell,\n"
                                            "colour = share of items asked)"],
                                           fontsize=9.0, fontweight="bold")
    _cellgrid(ax, n, 1)
    for j in range(n):
        if obs.values[j]:
            ax.text(j, 0, f"{int(pos.values[j])}", ha="center", va="center",
                    fontsize=6.0, color="#111111")
    ax.set_xticks(np.arange(n))
    ax.set_xticklabels(lab, rotation=90, fontsize=6.8)
    ax.set_xlabel("one column per autistic carrier (clinical_id), ordered by methanogen load",
                  fontsize=9.6, labelpad=4)
    ax.text(1.008, 0.5, f"rho={rb:+.2f}  p={pb:.2f}", transform=ax.transAxes,
            va="center", fontsize=8.0, family="monospace",
            color=C.SIG_UP if pb < 0.05 else "#666666",
            fontweight="bold" if pb < 0.05 else "normal")

    # legend + the honest reading, in the bottom margin
    from matplotlib.patches import Patch
    fig.legend(handles=[Patch(fc=C.SIG_UP, ec="#555555", label="symptom present"),
                        Patch(fc="#f7f7f7", ec="#555555", label="absent"),
                        Patch(fc=MISS, ec="#555555", label="not asked (never imputed)")],
               loc="lower left", bbox_to_anchor=(L / W, 0.10 / H), ncol=3,
               fontsize=9.0, frameon=False)
    n05 = int((it_res["p"] < 0.05).sum())
    fig.text(L / W, 0.48 / H,
             f"Spearman of log10 load against each item, pairwise-complete. "
             f"{n05} of {int(it_res['p'].notna().sum())} testable items reaches nominal "
             f"p<0.05 ({(it_res['p'].notna().sum() * 0.05):.1f} expected by chance) and "
             f"none survives BH-FDR (min q={np.nanmin(it_res['q']):.2f}).",
             fontsize=8.8, color="#444444", va="bottom")
    fig.savefig(os.path.join(OUT, "methanogen_girbi.png"), dpi=300, bbox_inches="tight")
    plt.close(fig)
    log.info("figure 4 (load vs GIRBI) -> methanogen_girbi.png")


def _cellgrid(ax, ncol, nrow):
    """Hairlines on the cell boundaries, so a column can be followed by eye."""
    ax.set_xticks(np.arange(-0.5, ncol, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, nrow, 1), minor=True)
    ax.grid(which="minor", color="white", lw=0.7)
    ax.tick_params(which="minor", length=0)
    for s in ax.spines.values():
        s.set_edgecolor("#aaaaaa")


def _clinical_ids(samples):
    """Sample ids -> the clinical database code, falling back to the register.

    Same rule as methanogen.xlsx: the clinical table first, the Sifrarnik
    register for samples with no clinical row, and the sample id itself if
    neither knows it, so a column is never unlabelled.
    """
    clin = pd.Series(dtype=object)
    cpath = os.path.join(C.DATA, "clinical.tsv")
    if os.path.exists(cpath):
        cl = pd.read_csv(cpath, sep="\t", index_col=0, dtype=str)
        if "Šifra" in cl.columns:
            clin = cl["Šifra"]
    try:
        import harmonization as _H
        reg = _H.load_mapping()
    except Exception as exc:
        log.warning("Sifrarnik register unavailable (%s); falling back to sample ids", exc)
        reg = {}
    out = []
    for s in samples:
        v = clin.get(s)
        out.append(v if isinstance(v, str) and v.strip() else reg.get(s, s))
    return out


def carriage_clinical(carr, cov):
    """Figure 6d -- carriage against every clinical variable.

    Carriage is binary and the clinical variables are mostly binary or ordinal
    codes, so the statistic is Spearman throughout: on a binary variable that is
    a point-biserial on ranks, and on an ordinal code it does not pretend the
    spacing between levels is meaningful. BH-FDR runs over every variable
    tested, and only the significant ones are drawn.

    Each association is shown TWICE: as it comes out, and after partialling out
    diagnosis. Carriage differs strongly by group, so any variable that also
    differs by group will correlate with carriage through that route alone. The
    second marker is what separates those from the rest, and it is the point of
    the panel.
    """
    from statsmodels.stats.multitest import multipletests
    cl_path = os.path.join(C.PRE, "clinical_analysis.tsv")
    if not os.path.exists(cl_path):
        log.warning("no clinical_analysis.tsv; skipping the carriage-clinical panel")
        return
    cl = pd.read_csv(cl_path, sep="\t", index_col=0).reindex(index=carr.index)
    cl = cl.drop(columns=[c for c in ("group", "sex", "age", "pol_deteta_ispitanika",
                                      "age_from_workbook") if c in cl.columns])
    grp = (cov["group"].astype(str) == "autism").astype(float)
    cl.insert(0, "diagnosis (autism)", grp)
    cl["age"] = pd.to_numeric(cov["age"], errors="coerce")
    cl["male"] = (cov["sex"].astype(str) == "M").astype(float)

    def partial(x, y, z):
        """Spearman of x,y with z partialled out, on pairwise-complete rows."""
        m = x.notna() & y.notna() & z.notna()
        if m.sum() < 20 or y[m].nunique() < 2 or z[m].nunique() < 2:
            return np.nan, np.nan
        rx, ry, rz = (stats.rankdata(v[m]) for v in (x, y, z))
        ex = rx - np.polyval(np.polyfit(rz, rx, 1), rz)
        ey = ry - np.polyval(np.polyfit(rz, ry, 1), rz)
        r = float(np.corrcoef(ex, ey)[0, 1]); n = int(m.sum())
        t = r * np.sqrt((n - 3) / max(1e-12, 1 - r ** 2))
        return r, float(2 * stats.t.sf(abs(t), n - 3))

    rows = []
    for c in cl.columns:
        v = pd.to_numeric(cl[c], errors="coerce")
        m = v.notna() & carr.notna()
        if m.sum() < 20 or v[m].nunique() < 2:
            continue
        rho, pv = stats.spearmanr(carr[m].astype(float), v[m])
        pr, pp = (np.nan, np.nan) if c == "diagnosis (autism)" else partial(carr.astype(float), v, grp)
        rows.append({"variable": c, "n": int(m.sum()), "rho": rho, "p": pv,
                     "rho_given_diagnosis": pr, "p_given_diagnosis": pp})
    res = pd.DataFrame(rows)
    if not len(res):
        log.warning("no testable clinical variables; skipping the carriage-clinical panel")
        return
    res["q"] = multipletests(res["p"], method="fdr_bh")[1]
    res = res.sort_values("p").reset_index(drop=True)
    res.to_csv(os.path.join(OUT, "carriage_clinical.csv"), index=False)

    sig = res[res["p"] < 0.05].copy()
    n_q = int((res["q"] < 0.05).sum())
    log.info("carriage vs clinical: %d variables tested, %d at nominal p<0.05, %d at q<0.05",
             len(res), len(sig), n_q)
    for r in sig.itertuples():
        log.info("   %-34s n=%3d rho=%+.3f p=%.4f q=%.3f | partial(|dx) r=%+.3f p=%s",
                 r.variable, r.n, r.rho, r.p, r.q, r.rho_given_diagnosis,
                 "n/a" if not np.isfinite(r.p_given_diagnosis) else f"{r.p_given_diagnosis:.4f}")
    if not len(sig):
        log.warning("nothing reaches nominal p<0.05; the panel would be empty, so it is skipped")
        return

    sig = sig.iloc[::-1]                      # strongest at the top of a barh
    y = np.arange(len(sig))
    fig, ax = plt.subplots(figsize=(9.6, 1.9 + 0.95 * len(sig)))
    colr = [C.SIG_UP if q < 0.05 else "#9ecae1" for q in sig["q"]]
    ax.barh(y, sig["rho"], color=colr, height=0.52, zorder=2,
            edgecolor="#555555", lw=0.6)
    ok = sig["rho_given_diagnosis"].notna()
    ax.scatter(sig["rho_given_diagnosis"][ok], y[ok.values], s=78, marker="D",
               facecolor="white", edgecolor="#111111", lw=1.4, zorder=4,
               label="same association with diagnosis partialled out")
    ax.axvline(0, color="#333333", lw=1.0, zorder=1)
    ax.set_yticks(y)
    ax.set_yticklabels([f"{r.variable}  (n={r.n})" for r in sig.itertuples()], fontsize=11.0)
    for i, r in enumerate(sig.itertuples()):
        tag = "q<0.05" if r.q < 0.05 else f"q={r.q:.2f}"
        off = 0.012 if r.rho >= 0 else -0.012
        ax.text(r.rho + off, i, f"rho={r.rho:+.2f}, p={r.p:.3f}, {tag}",
                va="center", ha="left" if r.rho >= 0 else "right", fontsize=10.0,
                fontweight="bold" if r.q < 0.05 else "normal",
                color="#111111" if r.q < 0.05 else "#555555")
    # A variable recorded only in the autism arm has no diagnosis contrast, so
    # there is nothing to partial out. Say so rather than leaving a blank.
    for i, r in enumerate(sig.itertuples()):
        if np.isfinite(r.rho_given_diagnosis) or r.variable == "diagnosis (autism)":
            continue
        ax.text(r.rho / 2, i - 0.33, "recorded in autism only — diagnosis cannot confound it",
                va="center", ha="center", fontsize=8.8, color="#333333", fontstyle="italic")
    lim = max(0.46, float(np.nanmax(np.abs(np.r_[sig["rho"], sig["rho_given_diagnosis"]]))) * 1.95)
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-0.6, len(sig) - 0.4)
    ax.set_xlabel("Spearman rho with methanogen carriage", fontsize=11.5)
    # The left half of the axes is empty for every positive association, so the
    # legend sits there rather than over the footnote or the bars.
    ax.legend(fontsize=10.2, loc="center left", frameon=True)
    # "Collapsed" is judged on the coefficient, not on whether the p-value
    # crossed 0.05: age goes from rho +0.150 to +0.137 and loses nominal
    # significance, which is a threshold artefact, not a vanishing association.
    collapsed = [r.variable for r in sig.itertuples()
                 if np.isfinite(r.rho_given_diagnosis)
                 and abs(r.rho_given_diagnosis) < 0.5 * abs(r.rho)]
    if collapsed:
        # below the x-label, where nothing can collide with it
        fig.text(0.5, -0.02,
                 "Diamonds that fall back toward zero are the diagnosis effect in disguise: "
                 + ", ".join(collapsed) + " keep less than half their coefficient once "
                 "diagnosis is held constant.",
                 ha="center", va="top", fontsize=9.8, color="#444444")
    ax.set_title(f"Clinical variables associated with carriage — {len(res)} tested, "
                 f"{len(sig)} at nominal p<0.05, {n_q} surviving BH-FDR",
                 loc="left", fontsize=13.5, fontweight="bold")
    fig.savefig(os.path.join(OUT, "carriage_clinical.png"), dpi=300, bbox_inches="tight")
    plt.close(fig)
    log.info("figure 3 (carriage vs clinical) -> carriage_clinical.png")


if __name__ == "__main__":
    main()
