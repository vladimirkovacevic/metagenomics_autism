"""Supplementary figure: why the taxon filter is ">=10 reads in >=5% of samples".

The filter has two numbers and they come from two different kinds of argument.

  >=10 READS is borrowed, with its literature default intact. It is the
  `min.count` default of edgeR's filterByExpr (Chen, Lun & Smyth 2016,
  F1000Research 5:1438), the standard count-based filter for this shape of
  data. What it buys is a PER-SAMPLE reliability floor: it asks whether a taxon
  was actually measured in a given sample, rather than whether it is abundant
  on average. That distinction is the whole point -- the floor it replaced
  (mean relative abundance >=1e-5 over ALL samples) diluted rare taxa by their
  own zeros and so behaved as a second rarity ban.

  NOTE, and panel a shows it: on THIS dataset the read term is a no-op. The
  smallest non-zero Bracken count in the whole table is exactly 10, because
  Bracken was run at its default -t 10 and never emitted anything smaller. Our
  floor therefore coincides with the upstream threshold rather than adding to
  it, and the >=5% cut is doing all the selecting. The term is kept explicit so
  the filter remains correct if Bracken is re-run at a different -t, and
  because it states the reliability assumption instead of inheriting it
  silently.

  >=5% OF SAMPLES is NOT a literature default and is not claimed to be one.
  ANCOM-BC2 and MaAsLin2 both default to 10%, and edgeR's rule would use the
  smallest group size (99 here), which is far stricter than anything usable on
  sparse microbiome data where group-exclusive taxa are of interest. 5% is
  chosen from this dataset, on the detectability argument in panel b and the
  discovery curve in panel d.

Legitimacy of choosing a threshold this way rests on Bourgon, Gentleman & Huber
(2010, PNAS 107:9546-9551): a filter may be tuned on the data PROVIDED the
filter statistic is independent of the test statistic under the null, and the
admitted features are enriched for real effects. Panel c tests both conditions
directly rather than assuming them. Nearing et al. (2022, Nat Commun 13:342)
make the same independence requirement for microbiome differential abundance
and note the filter must be applied across all samples, not within groups --
prevalence and per-sample read counts here are computed over the whole cohort,
ignoring diagnosis.

Output -> results/metagenomics/filter/filter_justification.png (+ .csv)
"""
from __future__ import annotations

import itertools
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import fisher_exact, t as tdist
from statsmodels.stats.multitest import multipletests

import mm_common as C
from mm_preprocess import MIN_READS, MIN_READ_PREV

log = C.get_logger("filter_justification")
OUT = os.path.join(C.RESULTS, "metagenomics", "filter")
C.set_style()

N_PERM = 50          # label permutations for the independence check (panel c)
SEED = 3


def _design(cov, index):
    d = pd.DataFrame({
        "group01": (cov["group"].astype(str) == "autism").astype(float),
        "age": pd.to_numeric(cov["age"], errors="coerce"),
        "sex01": cov["sex"].map({"M": 1.0, "F": 0.0}),
        "log_depth": pd.to_numeric(cov["log_depth"], errors="coerce"),
    }, index=cov.index).dropna()
    keep = [s for s in index if s in d.index]
    return d.loc[keep], keep


def _ols_p(Y, X):
    """Vectorised OLS over columns of Y; returns the p-value of column 1 of X."""
    XtXi = np.linalg.inv(X.T @ X)
    B = XtXi @ X.T @ Y
    R = Y - X @ B
    dof = X.shape[0] - X.shape[1]
    se = np.sqrt((R ** 2).sum(axis=0) / dof * XtXi[1, 1])
    return 2 * tdist.sf(np.abs(B[1] / se), dof)


def _clr(df):
    X = df.to_numpy(float)
    nz = X[X > 0].min()
    X = np.where(X == 0, nz / 2.0, X)
    X = X / X.sum(axis=1, keepdims=True)
    L = np.log(X)
    return L - L.mean(axis=1, keepdims=True)


def main():
    C.ensure_dirs(OUT)
    # rel_full keeps the reagent genera, because panel c has to quantify exactly
    # what was removed. rel/cnt are the ANALYSIS table: host and reagent taxa are
    # already gone from metagenomics_counts.tsv, so panels a and b describe the
    # set the differential models actually see.
    rel_full = pd.read_csv(os.path.join(C.DATA, "metagenomics.tsv"), sep="\t", index_col=0)
    cnt = pd.read_csv(os.path.join(C.PRE, "metagenomics_counts.tsv"),
                      sep="\t", index_col=0).T.loc[rel_full.index]
    rel = rel_full[[t for t in rel_full.columns if t in cnt.columns]]
    cnt = cnt[rel.columns]
    cov = pd.read_csv(os.path.join(C.PRE, "covariates.tsv"), sep="\t", index_col=0)
    depth = cnt.sum(axis=1)
    prev = (rel > 0).mean(axis=0)
    n = len(rel)

    d, idx = _design(cov, rel.index)
    X = np.column_stack([np.ones(len(d)), d.values])
    A = rel.loc[idx].values
    nzmin = A[A > 0].min()
    Ylog = np.log(np.where(A == 0, nzmin / 2.0, A))

    # per-taxon test computed ONCE on the unfiltered table: the filter then only
    # changes which taxa enter the FDR family, never the statistic itself.
    p_obs = pd.Series(_ols_p(Ylog, X), index=rel.columns)
    rng = np.random.default_rng(SEED)
    p_perm = pd.DataFrame(
        np.array([_ols_p(Ylog, np.column_stack(
            [X[:, 0], rng.permutation(X[:, 1]), X[:, 2], X[:, 3], X[:, 4]]))
            for _ in range(N_PERM)]).T, index=rel.columns)
    log.info("per-taxon test on %d taxa x %d samples; %d label permutations",
             rel.shape[1], len(idx), N_PERM)

    # Panels b and c of the earlier draft (the detectability bound and the
    # permutation test) are still COMPUTED below -- they are the substance of
    # the justification -- but they are reported as numbers in the caption and
    # the CSVs rather than drawn, so the figure carries only the two panels that
    # genuinely need to be seen.
    kept = ((cnt >= MIN_READS).mean(axis=0) >= MIN_READ_PREV)

    # detectability bound: smallest p a taxon in k samples could ever attain
    na = int((cov["group"].astype(str) == "autism").sum())
    nb = len(cov) - na
    ks = np.arange(1, 31)
    minp = [fisher_exact([[min(k, na), na - min(k, na)],
                          [k - min(k, na), nb - (k - min(k, na))]])[1] for k in ks]
    k05 = int(ks[np.argmax(np.array(minp) < 0.05)])

    # Bourgon precondition: observed vs permuted rate of p<0.05 per stratum
    strata = [("kept", kept),
              ("dropped_prev_2.5-5%", (~kept) & (prev >= 0.025) & (prev < 0.05)),
              ("dropped_prev_1-2.5%", (prev >= 0.01) & (prev < 0.025)),
              ("dropped_prev_<1%", prev < 0.01)]
    erows = []
    for lab, m in strata:
        c = m.index[m]
        if len(c) < 20:
            continue
        o = (p_obs[c] < 0.05).mean() * 100
        e = (p_perm.loc[c] < 0.05).values.mean() * 100
        erows.append({"stratum": lab, "n_taxa": len(c), "obs_pct_p05": round(o, 2),
                      "perm_pct_p05": round(e, 2), "enrichment": round(o / max(e, 1e-9), 2)})
    enr = pd.DataFrame(erows)

    # ---- contaminant inventory, for the table in panel c ---- #
    from scipy.stats import mannwhitneyu
    asd = cov["group"].astype(str).reindex(rel_full.index) == "autism"
    crows = []
    for g in sorted({C.taxon_genus(t) for t in rel_full.columns} & C.REAGENT_GENERA):
        cols_g = [t for t in rel_full.columns if C.taxon_genus(t) == g]
        tot = rel_full[cols_g].sum(axis=1)
        if (tot > 0).mean() < 0.05:
            continue
        try:    pv = mannwhitneyu(tot[asd], tot[~asd]).pvalue
        except Exception: pv = float("nan")
        # Fold change is taken on the group MEANS, not the medians shown beside it:
        # several of these genera are absent from more than half of one group, so
        # their median is exactly 0 and a median ratio would be 0/0 or infinite.
        m_a, m_c = float(tot[asd].mean()), float(tot[~asd].mean())
        crows.append({"genus": g.capitalize(), "n_species": len(cols_g),
                      "prevalence_pct": 100 * (tot > 0).mean(),
                      "mean_abundance": tot.mean(),
                      "asd_median": tot[asd].median(), "ctrl_median": tot[~asd].median(),
                      "asd_mean": m_a, "ctrl_mean": m_c,
                      "fold_asd_over_ctrl": (m_a / m_c) if m_c > 0 else float("inf"),
                      "mwu_p": pv,
                      "in_salter": g in C.SALTER_TABLE1_GENERA})
    cdf = pd.DataFrame(crows).sort_values("mean_abundance", ascending=False)
    cdf.to_csv(os.path.join(OUT, "contaminant_genera.csv"), index=False)
    n_removed = sum(1 for t in rel_full.columns if C.taxon_genus(t) in C.REAGENT_GENERA)
    tot_all = rel_full[[t for t in rel_full.columns
                        if C.taxon_genus(t) in C.REAGENT_GENERA]].sum(axis=1)
    log.info("reagent genera: %d genera, %d taxa, %.2f%% of the community (median)",
             len(cdf), n_removed, 100 * tot_all.median())

    # Wide aspect on purpose: figure_page preserves the image aspect ratio, so a
    # tall figure placed in the short, wide band left over above a long caption is
    # height-limited and gets centred, leaving dead margins down both sides. A
    # landscape aspect fills the page width instead.
    fig = plt.figure(figsize=(15.4, 7.3))
    gs = fig.add_gridspec(2, 2, wspace=0.20, hspace=0.46, height_ratios=[1.0, 1.25],
                          left=0.055, right=0.995, top=0.93, bottom=0.055)
    RED, BLU = "#d7191c", "#2c7bb6"

    # ---- (a) where ">=10 reads" sits in the data ---- #
    ax = fig.add_subplot(gs[0, 0])
    nzc = cnt.values[cnt.values > 0]
    ax.hist(nzc, bins=np.logspace(0, np.log10(nzc.max()), 60), color=BLU, edgecolor="none")
    ax.axvline(MIN_READS, color=RED, lw=2.2)
    ax.set_xscale("log"); ax.set_yscale("log")
    obs_min = int(nzc.min())
    ab_eq = MIN_READS / depth.median()
    ax.set_xlabel("Bracken reads per non-zero taxon-sample observation")
    ax.set_ylabel("number of observations")
    ax.set_title(f"a   The read floor (>={MIN_READS} reads)", loc="left",
                 fontsize=13.0, fontweight="bold")

    # ---- (b) discovery curve across the prevalence cut ---- #
    ax = fig.add_subplot(gs[0, 1])
    prev_grid = [0.0, 0.01, 0.025, 0.05, 0.10, 0.20, 0.30]
    ys, nt = [], []
    for p0 in prev_grid:
        k = ((cnt >= MIN_READS).mean(axis=0) >= p0)
        c = k.index[k]
        q = multipletests(_ols_p(_clr(rel.loc[idx, c]), X), method="fdr_bh")[1]
        ys.append(int((q < 0.05).sum())); nt.append(int(k.sum()))
    ax.plot([p * 100 for p in prev_grid], ys, "o-", color=BLU, lw=2, ms=6)
    ax.axvline(MIN_READ_PREV * 100, color=RED, lw=2.2)
    ax.set_ylim(min(ys) - 0.10 * (max(ys) - min(ys)), max(ys) + 0.06 * (max(ys) - min(ys)))
    for p0, yv, tv in zip(prev_grid, ys, nt):
        dx = -16 if abs(p0 - MIN_READ_PREV) < 1e-9 else 0   # clear the red line
        ax.annotate(f"{tv}", (p0 * 100, yv), textcoords="offset points",
                    xytext=(dx, -15), ha="center", fontsize=8.6, color="#555555")
    ax.set_xlabel("prevalence cut (% of samples)\nsmall grey numbers = taxa retained")
    ax.set_ylabel("taxa at BH q<0.05 (CLR linear model)")
    ax.set_title(f"b   The prevalence cut (>={MIN_READ_PREV*100:g}% of samples)", loc="left",
                 fontsize=13.0, fontweight="bold")

    # ---- (c) the contaminant genera that are removed ---- #
    axc = fig.add_subplot(gs[1, :]); axc.axis("off")
    top = cdf.head(13)
    hdr = ["genus", "species", "% samples", "mean abund.",
           "median % ASD", "median % ctrl", "fold ASD/ctrl", "MWU p", "Salter T1"]
    widths = [0.155, 0.065, 0.085, 0.105, 0.115, 0.115, 0.105, 0.095, 0.08]
    xs = np.cumsum([0] + widths[:-1])
    yv = 0.97
    for x, h in zip(xs, hdr):
        axc.text(x, yv, h, transform=axc.transData if False else axc.transAxes,
                 fontsize=9.6, fontweight="bold", va="top")
    axc.plot([0, sum(widths)], [yv - 0.055] * 2, transform=axc.transAxes,
             color="#333333", lw=1.0)
    yv -= 0.105
    for r in top.itertuples():
        fold = r.fold_asd_over_ctrl
        fold_s = "n/a" if not np.isfinite(fold) else f"{fold:.2f}x"
        cells = [r.genus, f"{r.n_species}", f"{r.prevalence_pct:.0f}",
                 f"{r.mean_abundance:.1e}", f"{100*r.asd_median:.4f}",
                 f"{100*r.ctrl_median:.4f}", fold_s,
                 "<1e-4" if r.mwu_p < 1e-4 else f"{r.mwu_p:.3f}",
                 "yes" if r.in_salter else "no"]
        sig = r.mwu_p < 0.05
        for i, (x, c) in enumerate(zip(xs, cells)):
            axc.text(x, yv, c, transform=axc.transAxes, fontsize=9.3, va="top",
                     fontweight="bold" if sig and i in (6, 7) else "normal",
                     color=(RED if sig and i == 6 and np.isfinite(fold) and fold > 1
                            else BLU if sig and i == 6 else "black"),
                     fontstyle="italic" if i == 0 else "normal")
        yv -= 0.067
    rest = len(cdf) - len(top)
    axc.plot([0, sum(widths)], [yv + 0.015] * 2, transform=axc.transAxes,
             color="#999999", lw=0.8)
    yv -= 0.025
    axc.text(0, yv, f"+ {rest} further genera below this abundance; "
                    f"{len(cdf)} genera and {n_removed} taxa removed in total, "
                    f"{100*tot_all.median():.2f}% of the community (median sample).",
             transform=axc.transAxes, fontsize=9.4, va="top", color="#444444")
    axc.set_title("c   Reagent/environmental genera removed before differential analysis "
                  "(red fold = higher in autism)",
                  loc="left", fontsize=13.0, fontweight="bold")

    pd.DataFrame({"prevalence_cut": prev_grid, "n_taxa": nt, "n_sig": ys}).to_csv(
        os.path.join(OUT, "filter_discovery_curve.csv"), index=False)
    enr.to_csv(os.path.join(OUT, "filter_enrichment.csv"), index=False)
    pd.DataFrame([{"n_autism": na, "n_control": nb,
                   "min_k_reaching_p05": k05,
                   "min_prev_reaching_p05_pct": round(100 * k05 / n, 2),
                   "min_nonzero_bracken_count": obs_min,
                   "reads_floor_as_rel_abundance": ab_eq,
                   "median_depth": float(depth.median())}]).to_csv(
        os.path.join(OUT, "filter_facts.csv"), index=False)

    path = os.path.join(OUT, "filter_justification.png")
    fig.savefig(path, dpi=300)
    plt.close(fig)
    log.info("detectability: a taxon needs k>=%d (%.1f%%) to reach nominal p<0.05; "
             "smallest non-zero Bracken count in the table = %d", k05, 100*k05/n, obs_min)
    log.info("enrichment by stratum: %s",
             dict(zip(enr["stratum"], enr["enrichment"])))
    log.info("discoveries across the cut: %s", dict(zip(prev_grid, ys)))
    log.info("filter justification figure -> %s", path)


if __name__ == "__main__":
    main()
