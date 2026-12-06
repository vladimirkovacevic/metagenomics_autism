"""Rare taxa found exclusively in one diagnostic group.

Taxa that appear in ONE group and never in the other, within a prevalence BAND
of 3-10% of that group's samples (3 to 9 of 99 children). These are invisible
to every differential method in the report: the prevalence filter removes them
by construction, and even unfiltered they have little power in a per-taxon test.

Why a band rather than a simple cap: a taxon seen in only 1-2 samples is what
sampling noise produces, since with 99 per arm an organism carried by ~2% of
the population lands entirely in one arm by chance a large fraction of the
time. Requiring at least 3 carriers removes that singleton/doubleton noise and
keeps taxa whose one-sided presence is at least repeatable. The 10% ceiling
keeps the set genuinely rare -- above it, the ordinary differential methods
apply and this analysis is not the right tool.

They remain a descriptive list, not findings. A permutation test asks whether
there are MORE exclusive taxa than label-shuffling alone would give.

Runs on the UNFILTERED Bracken table, since the point is the taxa that
filtering discards.

Output -> results/metagenomics/exclusive/
"""
from __future__ import annotations

import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import mm_common as C

log = C.get_logger("exclusive")
OUT = os.path.join(C.RESULTS, "metagenomics", "exclusive")
C.set_style()
MIN_PREV = 0.03     # >=3% of the group's samples (drops singleton/doubleton noise)
MAX_PREV = 0.10     # <=10% of the group's samples (keeps the set rare)
N_PERM = 1000


def main():
    C.ensure_dirs(OUT)
    mg = pd.read_csv(os.path.join(C.DATA, "metagenomics.tsv"), sep="\t", index_col=0)
    cov = pd.read_csv(os.path.join(C.PRE, "covariates.tsv"), sep="\t", index_col=0)
    mg = mg.loc[[s for s in mg.index if s in cov.index]]
    grp = cov.loc[mg.index, "group"].astype(str)
    a_idx, c_idx = grp.index[grp == "autism"], grp.index[grp == "control"]
    pres = mg > 0
    log.info("unfiltered table: %d samples x %d taxa (%d autism / %d control)",
             *mg.shape, len(a_idx), len(c_idx))

    n_a = pres.loc[a_idx].sum(axis=0)
    n_c = pres.loc[c_idx].sum(axis=0)
    cap_a, cap_c = int(np.floor(MAX_PREV * len(a_idx))), int(np.floor(MAX_PREV * len(c_idx)))
    flo_a, flo_c = int(np.ceil(MIN_PREV * len(a_idx))), int(np.ceil(MIN_PREV * len(c_idx)))
    log.info("prevalence band %.0f-%.0f%%: %d-%d autism samples, %d-%d control samples",
             100 * MIN_PREV, 100 * MAX_PREV, flo_a, cap_a, flo_c, cap_c)

    excl_a = n_a[(n_c == 0) & (n_a >= flo_a) & (n_a <= cap_a)]
    excl_c = n_c[(n_a == 0) & (n_c >= flo_c) & (n_c <= cap_c)]

    rows = []
    for taxa, grp_name, other in [(excl_a, "autism", c_idx), (excl_c, "control", a_idx)]:
        src = a_idx if grp_name == "autism" else c_idx
        for t, n in taxa.sort_values(ascending=False).items():
            v = mg.loc[src, t]
            carriers = list(v.index[v > 0])
            rows.append({
                "taxon": t, "exclusive_to": grp_name, "n_samples": int(n),
                "pct_of_group": round(100 * n / len(src), 1),
                "max_rel_abundance": float(v.max()),
                "median_rel_abundance_when_present": float(v[v > 0].median()),
                "samples": "; ".join(carriers[:6]),
            })
    tab = pd.DataFrame(rows).sort_values(
        ["exclusive_to", "n_samples", "max_rel_abundance"], ascending=[True, False, False])
    tab.to_csv(os.path.join(OUT, "exclusive_taxa.csv"), index=False)
    log.info("exclusive within %.0f-%.0f%%: %d autism-only, %d control-only",
             100 * MIN_PREV, 100 * MAX_PREV, len(excl_a), len(excl_c))

    # ---- how many would label-shuffling alone produce? ---- #
    rng = np.random.default_rng(0)
    # an exclusive taxon has all its carriers in one arm, so its total prevalence
    # is bounded by that arm's ceiling; floors are applied inside the loop
    cand = pres.loc[:, (pres.sum(axis=0) >= min(flo_a, flo_c)) &
                       (pres.sum(axis=0) <= max(cap_a, cap_c))]
    obs = len(excl_a) + len(excl_c)
    perm = np.empty(N_PERM, dtype=int)
    labels = np.array([1] * len(a_idx) + [0] * len(c_idx))
    M = cand.values
    for i in range(N_PERM):
        sh = rng.permutation(labels).astype(bool)
        na = M[sh].sum(axis=0); nc = M[~sh].sum(axis=0)
        perm[i] = int((((nc == 0) & (na >= flo_a) & (na <= cap_a)) |
                       ((na == 0) & (nc >= flo_c) & (nc <= cap_c))).sum())
    p_perm = (1 + (perm >= obs).sum()) / (1 + N_PERM)
    log.info("exclusivity vs chance: observed %d, permutation mean %.1f (sd %.1f), p=%.3f",
             obs, perm.mean(), perm.std(), p_perm)

    # The TOTAL barely exceeds chance; the ASYMMETRY is the informative statistic.
    # With equal arm sizes, chance alone splits exclusives ~50/50.
    from scipy import stats as _st
    p_asym = _st.binomtest(len(excl_a), obs, 0.5).pvalue
    log.info("asymmetry: %d autism-only vs %d control-only (%.0f%% autism), binomial p=%.3g",
             len(excl_a), len(excl_c), 100 * len(excl_a) / obs, p_asym)

    pd.DataFrame({"metric": ["n_autism_only", "n_control_only", "n_total_observed",
                             "permutation_mean", "permutation_sd", "permutation_p",
                             "cap_autism_samples", "cap_control_samples",
                             "min_autism_samples", "min_control_samples",
                             "min_prevalence_pct", "max_prevalence_pct",
                             "pct_autism_only", "asymmetry_binomial_p"],
                  "value": [len(excl_a), len(excl_c), obs, round(float(perm.mean()), 1),
                            round(float(perm.std()), 1), round(float(p_perm), 4),
                            cap_a, cap_c, flo_a, flo_c,
                            100 * MIN_PREV, 100 * MAX_PREV,
                            round(100 * len(excl_a) / obs, 1),
                            f"{p_asym:.3g}"]}
                 ).to_csv(os.path.join(OUT, "exclusive_summary.csv"), index=False)

    # ================= figures ================= #
    # (a) permutation null
    fig, ax = plt.subplots(figsize=(6.4, 5))
    ax.hist(perm, bins=25, color=C.CAT_PALETTE[0], alpha=0.85, edgecolor="white")
    ax.axvline(obs, color=C.SIG_UP, lw=2, label=f"observed = {obs}")
    ax.set_xlabel("group-exclusive rare taxa under label shuffling")
    ax.set_ylabel("permutations")
    ax.set_title(f"Is exclusivity more than chance?\npermutation mean "
                 f"{perm.mean():.0f}, p={p_perm:.3f}", fontsize=14)
    ax.legend(fontsize=11)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "exclusive_null.png"), dpi=300)
    plt.close(fig)

    # (b) the direction, which is the informative statistic
    fig, ax = plt.subplots(figsize=(6.4, 5))
    cnt = [len(excl_a), len(excl_c)]
    bars = ax.bar(["autism-only", "control-only"], cnt,
                  color=[C.GROUP_COLORS["autism"], C.GROUP_COLORS["control"]], width=0.55)
    for b, v in zip(bars, cnt):
        ax.text(b.get_x() + b.get_width() / 2, v, str(v), ha="center", va="bottom", fontsize=13)
    ax.set_ylabel("exclusive rare taxa")
    ax.set_title(f"Group-exclusive rare taxa\n{100*len(excl_a)/obs:.0f}% autism, "
                 f"binomial p={p_asym:.2g}", fontsize=14)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "exclusive_counts.png"), dpi=300)
    plt.close(fig)


    # table figure: the most abundant exclusive taxa in each direction
    fig, ax = plt.subplots(figsize=(9, 7))
    ax.axis("off")
    show = pd.concat([tab[tab.exclusive_to == "autism"].nlargest(14, "max_rel_abundance"),
                      tab[tab.exclusive_to == "control"].nlargest(14, "max_rel_abundance")])
    cells = [[r.taxon[:44], r.exclusive_to, f"{r.n_samples} ({r.pct_of_group}%)",
              f"{r.max_rel_abundance:.1e}"] for r in show.itertuples()]
    # bbox keeps the table below the title instead of letting it run under it
    tb = ax.table(cellText=cells,
                  colLabels=["taxon", "exclusive to", "samples", "max rel. abund."],
                  cellLoc="left", bbox=[0.0, 0.0, 1.0, 0.93],
                  colWidths=[0.52, 0.16, 0.14, 0.18])   # wide taxon column: no name overflow
    tb.auto_set_font_size(False); tb.set_fontsize(9.5)
    for (r, c), cell in tb.get_celld().items():
        if r == 0:
            cell.set_text_props(fontweight="bold")
        elif c == 1:
            cell.set_facecolor(C.GROUP_COLORS.get(cells[r - 1][1], "#ffffff"))
            cell.set_alpha(0.25)
    ax.set_title(f"Most abundant group-exclusive taxa at {100*MIN_PREV:.0f}-{100*MAX_PREV:.0f}% "
                 f"prevalence\n(top 14 per direction; {flo_a}-{cap_a} of 99 children)",
                 fontsize=13.5, y=1.015)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "exclusive_table.png"), dpi=300)
    plt.close(fig)

    log.info("exclusive-taxa analysis complete -> %s", os.path.relpath(OUT, C.ROOT))


if __name__ == "__main__":
    main()
