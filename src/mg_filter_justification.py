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
    rel = pd.read_csv(os.path.join(C.DATA, "metagenomics.tsv"), sep="\t", index_col=0)
    cnt = pd.read_csv(os.path.join(C.PRE, "metagenomics_counts.tsv"),
                      sep="\t", index_col=0).T.loc[rel.index, rel.columns]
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

    fig = plt.figure(figsize=(13.6, 10.4))
    gs = fig.add_gridspec(2, 2, hspace=0.42, wspace=0.26,
                          left=0.08, right=0.975, top=0.90, bottom=0.21)
    RED, BLU, GRY = "#d7191c", "#2c7bb6", "#9E9E9E"

    # ---- (a) where ">=10 reads" sits in the data ---- #
    ax = fig.add_subplot(gs[0, 0])
    nzc = cnt.values[cnt.values > 0]
    bins = np.logspace(0, np.log10(nzc.max()), 60)
    ax.hist(nzc, bins=bins, color=BLU, edgecolor="none")
    ax.axvline(MIN_READS, color=RED, lw=2.2)
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_ylim(top=ax.get_ylim()[1] * 400)       # headroom for the annotation
    obs_min = int(nzc.min())
    ab_eq = MIN_READS / depth.median()
    ax.set_xlabel("Bracken reads per non-zero taxon-sample observation (log)")
    ax.set_ylabel("observations (log)")
    ax.set_title(f"a   Why >={MIN_READS} reads", loc="left", fontsize=13.5, fontweight="bold")
    ax.text(0.97, 0.96,
            f"The table contains NO observation below {obs_min} reads:\n"
            f"Bracken's own default threshold (-t {obs_min}) already\n"
            f"removed them upstream. Our >={MIN_READS}-read floor therefore\n"
            f"COINCIDES with the upstream threshold instead of\n"
            f"adding a second one, and on this dataset the read\n"
            f"term is a no-op — the >={MIN_READ_PREV*100:g}% cut does all the work.\n\n"
            f"Two conventions derived independently land on the\n"
            f"same number: edgeR's min.count default and Bracken's\n"
            f"-t default are both {MIN_READS} reads. The term is kept\n"
            f"explicit so the filter stays correct if Bracken is\n"
            f"ever re-run with a different -t.\n\n"
            f"At the median depth of {depth.median()/1e6:.0f}M reads, {MIN_READS} reads =\n"
            f"{ab_eq:.1e} relative abundance — ~{1e-5/ab_eq:.0f}x BELOW the 1e-5\n"
            f"mean floor it replaced, so nothing is being\n"
            f"filtered on abundance by the back door.",
            transform=ax.transAxes, ha="right", va="top", fontsize=8.4,
            bbox=dict(boxstyle="round,pad=0.45", fc="#f7f7f7", ec="#999999"))

    # ---- (b) where ">=5% of samples" comes from: detectability ---- #
    ax = fig.add_subplot(gs[0, 1])
    na = int((cov["group"].astype(str) == "autism").sum())
    nb = len(cov) - na
    ks = np.arange(1, 31)
    minp = []
    for k in ks:
        a = min(k, na)
        minp.append(fisher_exact([[a, na - a], [k - a, nb - (k - a)]])[1])
    ax.semilogy(ks, minp, "o-", color=BLU, lw=1.8, ms=4)
    ax.axhline(0.05, ls="--", color="#555555", lw=1.2)
    cut = MIN_READ_PREV * n
    ax.axvline(cut, color=RED, lw=2.2)
    ax.set_xlabel(f"taxon present in k of {n} samples")
    ax.set_ylabel("smallest p-value the taxon could attain\n(Fisher exact, perfect %d/%d split)" % (na, nb))
    ax.set_title(f"b   Why >={MIN_READ_PREV*100:g}% of samples", loc="left",
                 fontsize=13.5, fontweight="bold")
    k05 = int(ks[np.argmax(np.array(minp) < 0.05)])
    ax.text(0.97, 0.95,
            f"A taxon in k samples cannot beat a floor\n"
            f"on p no matter how perfectly it splits by\n"
            f"diagnosis. Below k={k05} ({100*k05/n:.1f}%) it cannot\n"
            f"reach even nominal p<0.05, so it can never\n"
            f"survive FDR and only enlarges the family.\n\n"
            f"The {MIN_READ_PREV*100:g}% cut ({cut:.0f} samples) sits just\n"
            f"above that bound. ANCOM-BC2 and MaAsLin2\n"
            f"default to 10%; edgeR would use the\n"
            f"smallest group size ({min(na,nb)}), far too strict\n"
            f"for sparse microbiome data.",
            transform=ax.transAxes, ha="right", va="top", fontsize=9.0,
            bbox=dict(boxstyle="round,pad=0.45", fc="#f7f7f7", ec="#999999"))

    # ---- (c) the Bourgon precondition, tested rather than assumed ---- #
    ax = fig.add_subplot(gs[1, 0])
    kept = ((cnt >= MIN_READS).mean(axis=0) >= MIN_READ_PREV)
    strata = [
        ("KEPT\nby the\nfilter", kept),
        ("dropped\nprev\n5-10%", (~kept) & (prev >= 0.05) & (prev < 0.10)),
        ("dropped\nprev\n2.5-5%", (~kept) & (prev >= 0.025) & (prev < 0.05)),
        ("dropped\nprev\n1-2.5%", (prev >= 0.01) & (prev < 0.025)),
        ("dropped\nprev\n<1%", prev < 0.01),
    ]
    labs, obs, per, ns = [], [], [], []
    for lab, m in strata:
        c = m.index[m]
        if len(c) < 20:
            continue
        labs.append(lab); ns.append(len(c))
        obs.append((p_obs[c] < 0.05).mean() * 100)
        per.append((p_perm.loc[c] < 0.05).values.mean() * 100)
    xx = np.arange(len(labs)); w = 0.38
    ax.bar(xx - w/2, obs, w, color=BLU, label="observed")
    ax.bar(xx + w/2, per, w, color=GRY, label=f"permuted labels ({N_PERM}x)")
    for i, (o, p_, nn) in enumerate(zip(obs, per, ns)):
        ax.text(i, max(o, p_) + 0.9, f"{o/max(p_,1e-9):.1f}x", ha="center",
                fontsize=10.0, fontweight="bold")
        ax.text(i, -2.4, f"n={nn}", ha="center", fontsize=8.6, color="#555555")
    ax.axhline(5, ls=":", color="#555555", lw=1.1)
    ax.set_xticks(xx); ax.set_xticklabels(labs, fontsize=8.8)
    ax.set_ylabel("taxa with p<0.05 (%)")
    ax.set_ylim(-4, max(obs) * 1.28)
    ax.legend(fontsize=9.0, frameon=False, loc="upper right")
    ax.set_title("c   Is the filter legitimate? (Bourgon test)", loc="left",
                 fontsize=13.5, fontweight="bold")

    # ---- (d) discovery curve: the chosen point is on the plateau ---- #
    ax = fig.add_subplot(gs[1, 1])
    prev_grid = [0.0, 0.01, 0.025, 0.05, 0.10, 0.20, 0.30]
    ys, nt = [], []
    for p0 in prev_grid:
        k = ((cnt >= MIN_READS).mean(axis=0) >= p0)
        c = k.index[k]
        q = multipletests(_ols_p(_clr(rel.loc[idx, c]), X), method="fdr_bh")[1]
        ys.append(int((q < 0.05).sum())); nt.append(int(k.sum()))
    ax.plot([p*100 for p in prev_grid], ys, "o-", color=BLU, lw=2, ms=6)
    ax.axvline(MIN_READ_PREV * 100, color=RED, lw=2.2)
    for p0, yv, tv in zip(prev_grid, ys, nt):
        ax.annotate(f"{tv}", (p0*100, yv), textcoords="offset points",
                    xytext=(0, -15), ha="center", fontsize=8.4, color="#555555")
    ax.set_xlabel(f"prevalence cut applied to '>={MIN_READS} reads' (% of samples)\n"
                  f"grey numbers = taxa retained")
    ax.set_ylabel("taxa at BH q<0.05 (CLR linear model)")
    ax.set_title("d   Discoveries across the cut", loc="left", fontsize=13.5, fontweight="bold")
    ax.text(0.97, 0.06,
            f"The curve plateaus from ~5% to ~20%. {MIN_READ_PREV*100:g}% is\n"
            f"taken from the LOW end of that plateau, not\n"
            f"its maximum: tuning to the argmax would be\n"
            f"fitting the threshold to the outcome, and the\n"
            f"lower cut keeps more rare taxa available to\n"
            f"the structural-zero and exclusive-taxa tests.",
            transform=ax.transAxes, ha="right", va="bottom", fontsize=9.0,
            bbox=dict(boxstyle="round,pad=0.45", fc="#f7f7f7", ec="#999999"))

    pd.DataFrame({"prevalence_cut": prev_grid, "n_taxa": nt, "n_sig": ys}).to_csv(
        os.path.join(OUT, "filter_discovery_curve.csv"), index=False)
    pd.DataFrame({"stratum": labs, "n_taxa": ns, "obs_pct_p05": obs,
                  "perm_pct_p05": per,
                  "enrichment": [o/max(p_, 1e-9) for o, p_ in zip(obs, per)]}).to_csv(
        os.path.join(OUT, "filter_enrichment.csv"), index=False)

    fig.suptitle(f"Figure S1 | Justification for the taxon filter: "
                 f">={MIN_READS} Bracken reads in >={MIN_READ_PREV*100:g}% of samples",
                 fontsize=14.5, y=0.962)
    fig.text(0.012, 0.012,
             "REFERENCES.  The >=10-read floor is the min.count default of edgeR's filterByExpr "
             "[Chen Y, Lun ATL, Smyth GK (2016) F1000Research 5:1438], the standard per-sample "
             "count filter for this data shape.\n"
             "The >=5% sample cut is NOT a literature default and is not presented as one: "
             "ANCOM-BC2 [Lin & Peddada (2020) Nat Commun 11:3514] and MaAsLin2 both default to "
             "10%, and edgeR's own rule would use the smallest group size (99 here).\n"
             "It is chosen from this dataset by the argument in panels b and d. Doing so is "
             "admissible under independent filtering [Bourgon R, Gentleman R, Huber W (2010) "
             "PNAS 107:9546-9551], which requires the filter statistic to be\n"
             "independent of the test statistic under the null and the retained features to be "
             "enriched for true effects — panel c tests both conditions rather than assuming "
             "them. Nearing et al. [(2022) Nat Commun 13:342] impose the same independence\n"
             "requirement on microbiome differential abundance and require the filter to be "
             "computed across all samples rather than within groups, which is the case here: "
             "read counts and prevalence ignore diagnosis entirely.",
             fontsize=7.6, va="bottom")

    path = os.path.join(OUT, "filter_justification.png")
    fig.savefig(path, dpi=300)
    plt.close(fig)
    log.info("panel c enrichment by stratum: %s",
             {l: round(o/max(p_, 1e-9), 2) for l, o, p_ in zip(labs, obs, per)})
    log.info("panel d discoveries across the cut: %s", dict(zip(prev_grid, ys)))
    log.info("filter justification figure -> %s", path)


if __name__ == "__main__":
    main()
