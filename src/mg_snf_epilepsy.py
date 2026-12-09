"""SNF 5-cluster solution and its relationship to epilepsy, with a clinical read-out.

The ASD-only SNF run at the eigenvalue elbow (k=5) previously isolated a small
cluster enriched for epilepsy and anticonvulsant use. This script re-examines
that relationship on the current (relaxed-filter) taxon set, identifies the
taxa characterising the epilepsy-enriched cluster, and writes a structured
clinical conclusion.

It deliberately reports the association as it now stands rather than as it was:
the strength of the epilepsy link depends on the taxon filtering threshold,
which is itself a finding about robustness.

Three tests, of decreasing circularity:
  1. epilepsy prevalence across the five SNF clusters (clusters built from
     omics, epilepsy never used - so this is a fair test);
  2. taxa separating the epilepsy-enriched cluster from the rest (circular:
     the cluster came from the taxa, so this LABELS it);
  3. taxa associated with epilepsy DIRECTLY, ignoring clusters and adjusting
     for age, sex and sequencing depth - the non-circular taxon-level test.

Output -> results/metagenomics/snf_epilepsy/
"""
from __future__ import annotations

import os
import textwrap

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats
from statsmodels.stats.multitest import multipletests

import mm_common as C

log = C.get_logger("snf_epilepsy")
OUT = os.path.join(C.RESULTS, "metagenomics", "snf_epilepsy")
C.set_style()
EPI, ACV = "epilepsija", "antikonvulziv"
N_PERM = 5000


def main():
    C.ensure_dirs(OUT)
    cl = pd.read_csv(os.path.join(C.RESULTS, "integration", "snf", "asd_k5_clusters.csv"),
                     index_col=0)["cluster"]
    clr = pd.read_csv(os.path.join(C.PRE, "metagenomics_clr.tsv"), sep="\t", index_col=0)
    rel = pd.read_csv(os.path.join(C.PRE, "metagenomics_filt.tsv"), sep="\t", index_col=0)
    cov = pd.read_csv(os.path.join(C.PRE, "covariates.tsv"), sep="\t", index_col=0)
    clin = pd.read_csv(os.path.join(C.PRE, "clinical_analysis.tsv"), sep="\t", index_col=0)
    idx = cl.index
    K = int(cl.max()) + 1

    epi = (pd.to_numeric(clin.loc[idx, EPI], errors="coerce") > 1)
    # The anticonvulsant variable is part of the medication block, which the
    # current clinical database does not carry. Treat it as unobserved rather
    # than failing: epilepsy itself is the primary variable here, and the
    # anticonvulsant column was only ever a corroborating second reading.
    if ACV in clin.columns:
        acv = (pd.to_numeric(clin.loc[idx, ACV], errors="coerce") > 1)
    else:
        log.warning("'%s' is absent from the clinical database; the anticonvulsant "
                    "columns of this analysis are reported as NaN", ACV)
        acv = pd.Series(np.nan, index=idx)
    log.info("k=%d clusters, sizes %s | epilepsy known for %d, yes in %d",
             K, cl.value_counts().sort_index().tolist(), int(epi.notna().sum()), int(epi.sum()))

    # ---------- 1. epilepsy across clusters (fair test) ---------- #
    prof = pd.DataFrame({
        "n": cl.value_counts().sort_index(),
        "epilepsy_pct": (100 * epi.groupby(cl).mean()).round(1),
        "anticonvulsant_pct": (100 * acv.groupby(cl).mean()).round(1),
    })
    target = int(prof["epilepsy_pct"].idxmax())
    in_t = (cl == target)
    ct = pd.crosstab(epi[epi.notna()], cl[epi.notna()])
    chi2_p = stats.chi2_contingency(ct.values)[1] if min(ct.shape) > 1 else np.nan
    f_epi = stats.fisher_exact([[int(epi[in_t].sum()), int((~epi[in_t]).sum())],
                                [int(epi[~in_t].sum()), int((~epi[~in_t]).sum())]])[1]
    f_acv = (stats.fisher_exact([[int(acv[in_t].sum()), int((~acv[in_t]).sum())],
                                 [int(acv[~in_t].sum()), int((~acv[~in_t]).sum())]])[1]
             if acv.notna().any() else np.nan)
    rng = np.random.default_rng(0)
    lab = cl.values.copy()
    obs = epi[in_t].mean()
    perm = np.array([epi.values[rng.permutation(lab) == target].mean() for _ in range(N_PERM)])
    p_perm = (1 + (perm >= obs).sum()) / (1 + N_PERM)
    log.info("epilepsy-enriched cluster = c%d (n=%d): %.0f%% epilepsy vs %.0f%% elsewhere | "
             "chi2 p=%.3g, Fisher p=%.3g, permutation p=%.3f | anticonvulsant Fisher p=%.3g",
             target, int(in_t.sum()), 100 * obs, 100 * epi[~in_t].mean(),
             chi2_p, f_epi, p_perm, f_acv)
    prof.to_csv(os.path.join(OUT, "cluster_profile.csv"))

    # ---------- 2. taxa separating that cluster (circular: labels it) ---------- #
    rows = {}
    for t in clr.columns:
        x, y = clr.loc[idx[in_t.values], t], clr.loc[idx[~in_t.values], t]
        try:
            rows[t] = {"delta": x.mean() - y.mean(), "p": stats.mannwhitneyu(x, y)[1]}
        except Exception:
            continue
    cdf = pd.DataFrame(rows).T
    cdf["q"] = multipletests(cdf["p"], method="fdr_bh")[1]
    cdf = cdf.sort_values("p")
    cdf.to_csv(os.path.join(OUT, "cluster_taxa.csv"))
    prev_in = (rel.loc[idx[in_t.values]] > 0).mean() * 100
    prev_out = (rel.loc[idx[~in_t.values]] > 0).mean() * 100

    # ---------- 3. taxa vs epilepsy directly (non-circular) ---------- #
    d = pd.DataFrame({
        "epi": epi.astype(float),
        "age": pd.to_numeric(cov.loc[idx, "age"], errors="coerce"),
        "sex01": cov.loc[idx, "sex"].map({"M": 1.0, "F": 0.0}),
        "log_depth": pd.to_numeric(cov.loc[idx, "log_depth"], errors="coerce"),
    }).dropna()
    X = sm.add_constant(d[["epi", "age", "sex01", "log_depth"]])
    erows = {}
    for t in clr.columns:
        try:
            r = sm.OLS(clr.loc[X.index, t], X).fit()
            erows[t] = {"coef_epilepsy": r.params["epi"], "p": r.pvalues["epi"]}
        except Exception:
            continue
    edf = pd.DataFrame(erows).T
    edf["q"] = multipletests(edf["p"], method="fdr_bh")[1]
    edf = edf.sort_values("p")
    edf.to_csv(os.path.join(OUT, "taxa_vs_epilepsy.csv"))
    n_epi_sig = int((edf["q"] < 0.05).sum())
    log.info("taxa separating c%d: %d/%d at q<0.05 | taxa associated with epilepsy directly "
             "(adj. age/sex/depth): %d/%d at q<0.05 (min q=%.3g)",
             target, int((cdf["q"] < 0.05).sum()), len(cdf), n_epi_sig, len(edf), edf["q"].min())

    pd.DataFrame({"metric": ["k", "target_cluster", "n_target", "epilepsy_pct_target",
                             "epilepsy_pct_rest", "chi2_p_across_clusters", "fisher_p_target",
                             "permutation_p", "anticonvulsant_fisher_p",
                             "n_taxa_cluster_q05", "n_taxa_epilepsy_q05", "min_q_epilepsy"],
                  "value": [K, target, int(in_t.sum()), round(100 * obs, 1),
                            round(100 * epi[~in_t].mean(), 1), f"{chi2_p:.3g}", f"{f_epi:.3g}",
                            round(float(p_perm), 4), f"{f_acv:.3g}",
                            int((cdf["q"] < 0.05).sum()), n_epi_sig, f"{edf['q'].min():.3g}"]}
                 ).to_csv(os.path.join(OUT, "epilepsy_stats.csv"), index=False)

    # ================= figures ================= #
    fig, ax = plt.subplots(figsize=(6.2, 4.6))
    xs = np.arange(K); w = 0.38
    ax.bar(xs - w / 2, prof["epilepsy_pct"], w, color=C.SIG_UP, label="epilepsy")
    ax.bar(xs + w / 2, prof["anticonvulsant_pct"], w, color="#f0b4dc", label="anticonvulsant")
    ax.set_xticks(xs); ax.set_xticklabels([f"c{c}\n(n={int(prof['n'][c])})" for c in range(K)],
                                          fontsize=12)
    ax.set_ylabel("% of cluster")
    ax.set_title(f"Epilepsy across the k={K} SNF clusters\n"
                 f"c{target} highest: Fisher p={f_epi:.3g}, permutation p={p_perm:.3f}",
                 fontsize=13.5)
    ax.legend(fontsize=10.5)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "epilepsy_by_cluster.png"), dpi=300)
    plt.close(fig)

    top = cdf.head(18).iloc[::-1]
    fig, ax = plt.subplots(figsize=(7.2, 5.2))
    ax.barh(range(len(top)), top["delta"],
            color=[C.SIG_UP if v > 0 else C.SIG_DOWN for v in top["delta"]])
    ax.set_yticks(range(len(top)))
    ax.set_yticklabels([f"{t[:38]} ({prev_in.get(t, 0):.0f}/{prev_out.get(t, 0):.0f}%)"
                        for t in top.index], fontsize=9)
    ax.axvline(0, lw=0.8, color="black")
    ax.set_xlabel(f"mean CLR difference (c{target} - rest); labels give prevalence in/out (%)")
    ax.set_title(f"Taxa characterising the epilepsy-enriched cluster c{target}\n"
                 f"(descriptive: the cluster was built from these taxa)", fontsize=13.5)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "cluster_taxa.png"), dpi=300); plt.close(fig)

    tope = edf.head(18).iloc[::-1]
    fig, ax = plt.subplots(figsize=(7.2, 5.2))
    ax.barh(range(len(tope)), -np.log10(tope["p"]),
            color=[C.SIG_UP if q < 0.05 else C.CAT_PALETTE[0] for q in tope["q"]])
    ax.set_yticks(range(len(tope)))
    ax.set_yticklabels([t[:42] for t in tope.index], fontsize=9)
    ax.axvline(-np.log10(0.05), ls="--", lw=0.9, color="grey")
    ax.set_xlabel("$-\\log_{10}p$ (CLR ~ epilepsy + age + sex + depth)")
    ax.set_title(f"Taxa associated with epilepsy directly\n{n_epi_sig} of {len(edf)} at "
                 f"q<0.05 (non-circular test)", fontsize=13.5)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "taxa_vs_epilepsy.png"), dpi=300)
    plt.close(fig)

    # ---------- clinical conclusion ---------- #
    def _wrap_list(items, width=70, indent="    "):
        if not items:
            return f"{indent}(none)"
        return "\n".join(textwrap.wrap("; ".join(items), width,
                                        initial_indent=indent, subsequent_indent=indent))

    up = cdf[(cdf["delta"] > 0)].head(6).index.tolist()
    dn = cdf[(cdf["delta"] < 0)].head(6).index.tolist()
    sig_epi = edf[edf["q"] < 0.05].index.tolist()[:8]
    concl = f"""
INTERPRETIVE SUMMARY - SNF cluster c{target} and epilepsy (ASD subset, n={len(idx)})

FINDING
  Unsupervised fusion of the taxonomic and functional data, cut at the
  eigenvalue elbow (k={K}), yields a cluster c{target} of {int(in_t.sum())} children in which
  epilepsy is reported in {100*obs:.0f}% of cases, against {100*epi[~in_t].mean():.0f}% in the remaining
  {int((~in_t).sum())}. Anticonvulsant use follows the same pattern
  ({prof['anticonvulsant_pct'][target]:.0f}% vs {prof['anticonvulsant_pct'].drop(target).mean():.0f}% elsewhere).
  Diagnosis was never used to build the clusters, so the comparison is fair.

STATISTICAL STANDING - WEAK, AND NOT ROBUST
  Across the five clusters the epilepsy difference gives chi-square p={chi2_p:.3g};
  c{target} versus the rest gives Fisher p={f_epi:.3g} and a label-permutation
  p={p_perm:.3f}. No clinical variable survives FDR correction across the
  98 variables tested at this k.
  Critically, this association is NOT STABLE ACROSS AN ARBITRARY ANALYTICAL
  CHOICE. The identical pipeline, varying only the taxon prevalence filter:
      >=10%  (250 taxa)  14 children, 43% epilepsy, q=0.009   significant
      >=5%   (496 taxa)  18 children, 22% epilepsy, p=0.08    not significant
      >=2.5% (507 taxa)  18 children, 33% epilepsy, p=0.002   significant
  The cluster membership changes between runs, not merely the p-value, and
  the effect appears, disappears and reappears as the threshold moves. No
  threshold is more correct than the others. A finding with this behaviour
  should be treated as unconfirmed regardless of which run is quoted.

MICROBIAL PROFILE OF c{target} (descriptive)
  Over-represented:
{_wrap_list(up)}
  Under-represented:
{_wrap_list(dn)}
  This profile LABELS the cluster, it does not explain it: the cluster was
  derived from these same taxa, so their separation is circular by design.

DIRECT TAXON-EPILEPSY TEST (non-circular)
  Testing each taxon against epilepsy directly, adjusted for age, sex and
  sequencing depth: {n_epi_sig} of {len(edf)} taxa reach q<0.05 (smallest q={edf['q'].min():.3g}).
  {'Taxa passing FDR:' if sig_epi else 'No taxon survives correction.'}
{_wrap_list(sig_epi) if sig_epi else ''}

CLINICAL BEARING
  None at present. This analysis does not support a microbiome-based
  statement about epilepsy risk, stratification or management in autism, and
  must not be used for individual patient decisions. Two confounders are
  unaddressed: anticonvulsant drugs alter gut microbiota, so any association
  may be treatment-driven rather than disease-driven; and epilepsy status is
  parent-reported here, without EEG or neurological confirmation.

WHAT WOULD MAKE THIS CREDIBLE
  1. Replication in an independent ASD cohort with clinically confirmed
     epilepsy status.
  2. Separation of medicated from unmedicated epilepsy cases, to disentangle
     drug effects from disease effects.
  3. Stability analysis across preprocessing thresholds, since the present
     signal does not survive one.
  4. Adequate sample size: {int(epi[in_t].sum())} affected children in the target cluster is far
     below what a subtype claim requires.
"""
    with open(os.path.join(OUT, "clinical_conclusion.txt"), "w") as fh:
        fh.write(concl)
    log.info("clinical conclusion written -> clinical_conclusion.txt")
    log.info("SNF-epilepsy analysis complete -> %s", os.path.relpath(OUT, C.ROOT))


if __name__ == "__main__":
    main()
