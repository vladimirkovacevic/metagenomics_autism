# RETIRED 2026-12 -- no longer part of run_mm.sh. Replaced by src/mg_aldex2.R.
# Kept for provenance, as mm_maaslin2.R was before it.
#
# Reason: a permutation check showed ANCOM-BC2's FDR is not controlled on this
# data. With the diagnosis labels randomly permuted it still called 238, 157 and
# 422 taxa at q<0.05 (mean 272) against 459 observed -- an empirical false
# discovery rate near 59%, not the nominal 5%. Raising prv_cut to 0.20 reduced
# but did not remove the problem (43 and 30 permuted against 178 observed,
# ~21%). Its calls concentrated in taxa that are median 85% zeros, where the
# log-ratio estimate depends on the pseudocount; its own passed_ss check flagged
# this, rejecting 458 of the 459.
#
#!/usr/bin/env Rscript
# ANCOM-BC2 differential abundance on the shared filtered taxon set.
#
# Why a third method, and why this one: the CLR linear model and MaAsLin2 are
# both log-ratio models and agreed at r=0.994 on their coefficients, so they
# were effectively one method counted twice. MaAsLin2 has been retired and
# ANCOM-BC2 replaces it, because it differs structurally rather than cosmetically:
#   * it estimates and corrects the per-sample SAMPLING FRACTION (compositional
#     bias) explicitly, rather than assuming a log-ratio reference;
#   * it handles STRUCTURAL ZEROS — taxa absent from an entire group — which is
#     exactly the presence/absence pattern that defines Methanobrevibacter here
#     and which log-ratio models handle badly via pseudocounts;
#   * it controls the mdFDR across the group comparison.
#
# NOTE on sequencing depth: it is deliberately NOT in fix_formula. ANCOM-BC2's
# sampling-fraction estimation IS the depth correction; adding log_depth as well
# would double-correct. The CLR linear model, which has no such mechanism, does
# adjust for it.
#
# Output -> results/metagenomics/ancombc/
suppressPackageStartupMessages(library(ANCOMBC))
options(stringsAsFactors = FALSE)

ROOT <- normalizePath(file.path(dirname(sub("--file=", "",
        grep("--file=", commandArgs(FALSE), value = TRUE)[1])), ".."))
PRE <- file.path(ROOT, "results", "preprocessed")
OUT <- file.path(ROOT, "results", "metagenomics", "ancombc")
dir.create(OUT, recursive = TRUE, showWarnings = FALSE)
logf <- file.path(ROOT, "results", "logs", "ancombc.log"); cat("", file = logf)
log <- function(...) { m <- sprintf(...); ts <- format(Sys.time(), "%H:%M:%S")
  cat(ts, "| ancombc |", m, "\n"); cat(ts, "| ancombc |", m, "\n", file = logf, append = TRUE) }

counts <- as.matrix(read.delim(file.path(PRE, "metagenomics_counts.tsv"),
                               row.names = 1, check.names = FALSE))
filt <- read.delim(file.path(PRE, "metagenomics_filt.tsv"), row.names = 1, check.names = FALSE)
cov <- read.delim(file.path(PRE, "covariates.tsv"), row.names = 1, check.names = FALSE)

# ANCOM-BC2 gets the FULL count table, not the pre-filtered set.
#
# Why: ancombc2 estimates each sample's SAMPLING FRACTION from the features it
# is handed. Passing a few hundred of 3205 taxa biases that offset, and -- worse -- the
# prevalence filter removes by construction exactly the taxa that are absent
# from an entire group, i.e. the STRUCTURAL ZEROS this method was chosen to
# handle. Pre-filtering explains why the earlier run detected 0 of them while
# the exclusive-taxa analysis found hundreds.
#
# Filtering now happens INSIDE the model via prv_cut, approximating the floor
# used by the CLR linear model and DESeq2 (see PRV_CUT below). Results are
# still reported on the shared filtered set for the three-method comparison,
# but the sampling fraction is estimated on the whole community.
# Matches mm_preprocess's detection filter (>=10 reads in >=5% of samples) as
# closely as ancombc2 allows: prv_cut is a plain non-zero prevalence cut, so it
# applies the 5% side of that filter and not the 10-read side. The shared set
# used for the three-method comparison below is read from metagenomics_filt.tsv,
# so it carries the exact filter regardless.
PRV_CUT <- 0.05    # keep in sync with mm_preprocess.MIN_READ_PREV
shared <- intersect(colnames(filt), rownames(counts))
cov <- cov[colnames(counts), ]
cov$age <- as.numeric(cov$age)
cov$group <- factor(cov$group, levels = c("control", "autism"))  # +LFC = up in autism
cov$sex <- factor(cov$sex)
keep <- !is.na(cov$age) & !is.na(cov$sex) & !is.na(cov$group)
counts <- counts[, keep]; cov <- cov[keep, ]
log("ANCOM-BC2 input: %d taxa x %d samples (FULL table; prv_cut=%.3f inside the model)",
    nrow(counts), ncol(counts), PRV_CUT)

# A plain counts matrix + meta_data is enough for ancombc2, so neither phyloseq
# nor TreeSummarizedExperiment has to be installed.

set.seed(1)
res <- ancombc2(data = counts, taxa_are_rows = TRUE, meta_data = cov,
                fix_formula = "age + sex + group", rand_formula = NULL,
                p_adj_method = "BH", prv_cut = PRV_CUT, lib_cut = 0,
                group = "group", struc_zero = TRUE, neg_lb = FALSE,
                alpha = 0.05, n_cl = 1, verbose = FALSE,
                global = FALSE, pairwise = FALSE, dunnet = FALSE, trend = FALSE)

r <- res$res
cn <- function(pat) grep(pat, colnames(r), value = TRUE)[1]
out <- data.frame(
  taxon = r[[cn("^taxon$")]],
  lfc   = r[[cn("^lfc_groupautism$")]],
  se    = r[[cn("^se_groupautism$")]],
  W     = r[[cn("^W_groupautism$")]],
  pval  = r[[cn("^p_groupautism$")]],
  qval  = r[[cn("^q_groupautism$")]],
  diff  = r[[cn("^diff_groupautism$")]],
  passed_ss = if (length(cn("^passed_ss_groupautism$")))
                r[[cn("^passed_ss_groupautism$")]] else NA)
out <- out[order(out$qval), ]

# Everything the model tested on the full community (sampling fraction and
# structural zeros are estimated here).
write.csv(out, file.path(OUT, "ancombc2_results_full.csv"), row.names = FALSE)
nz <- if (!is.null(res$zero_ind)) sum(rowSums(res$zero_ind[, -1, drop = FALSE]) > 0) else 0
log("ANCOM-BC2 (full community): %d taxa tested, %d significant at q<0.05, %d structural zeros",
    nrow(out), sum(!is.na(out$qval) & out$qval < 0.05), nz)

# For the three-method comparison, restrict to the shared filtered taxon set and
# recompute BH on that subset, so CLR-LM / DESeq2 / ANCOM-BC2 share an FDR family.
out <- out[out$taxon %in% shared, ]
out$qval <- p.adjust(out$pval, method = "BH")

# Significance is q<0.05. ancombc2's pseudocount sensitivity check (passed_ss)
# is carried alongside as an ANNOTATION, not as a gate.
#
# Why not gate on it: on this dataset passed_ss and significance are very nearly
# mutually exclusive. passed_ss is TRUE for 697 of 1158 taxa overall, but those
# have median |LFC| 0.14, whereas the q<0.05 set has median |LFC| 0.46 and
# median 85% zero cells against 61% across all tested taxa. The check therefore
# rejects precisely the sparse taxa that carry any effect, because their
# estimates move with the pseudocount, and gating on it left 1 taxon -- which is
# a statement about zero-handling, not about the biology. Both columns are
# written so either rule can be applied downstream, and `robust` marks the
# subset that satisfies both.
out$robust <- !is.na(out$qval) & out$qval < 0.05 & out$passed_ss %in% TRUE
out$significant <- !is.na(out$qval) & out$qval < 0.05
out <- out[order(out$qval), ]
write.csv(out, file.path(OUT, "ancombc2_results.csv"), row.names = FALSE)

sig  <- out[out$significant, ]
nrob <- sum(out$robust)
log("ANCOM-BC2 (shared set, BH re-applied): %d of %d taxa significant at q<0.05",
    nrow(sig), nrow(out))
log("  of those, %d also pass the pseudocount sensitivity check (passed_ss);", nrob)
log("  passed_ss is reported per taxon but does NOT gate significance (see header).")
if (nrow(sig)) log("top: %s", paste(head(sprintf("%s (LFC=%+.2f, q=%.3g)",
    sig$taxon, sig$lfc, sig$qval), 6), collapse = "; "))
write.csv(data.frame(n_taxa = nrow(out), n_sig = nrow(sig), n_q05 = nrow(sig),
                     n_passed_ss = nrob, n_struct_zero = nz),
          file.path(OUT, "ancombc2_summary.csv"), row.names = FALSE)

# ---- volcano ---- #
png(file.path(OUT, "ancombc2_volcano.png"), width = 1.765*(1200), height = 1.765*(1000), res = 300)
par(mar = c(4.2, 4.2, 3, 1))
vcol <- ifelse(!out$significant, "#B0B0B0",
               ifelse(out$lfc > 0, "#d7191c", "#2c7bb6"))
plot(out$lfc, -log10(out$pval), pch = 16, cex = 1.01, col = vcol,
     xlab = "ANCOM-BC2 log fold change (autism vs control)", ylab = expression(-log[10](p)),
     main = sprintf("ANCOM-BC2 volcano (%d taxa; %d at q<0.05, %d also passed_ss)",
          nrow(out), nrow(sig), nrob))
abline(v = 0, col = "grey70", lwd = 0.6)
if (nrow(sig)) abline(h = -log10(max(sig$pval, na.rm = TRUE)), lty = 2, col = "grey50")
dev.off()

# ---- top taxa ---- #
png(file.path(OUT, "ancombc2_top.png"), width = 1.765*(1300), height = 1.765*(1000), res = 300)
par(mar = c(4.2, 14, 3, 1))
if (nrow(sig) > 0) {
  tt <- sig[order(abs(sig$lfc), decreasing = TRUE), ]
  tt <- tt[seq_len(min(20, nrow(tt))), ]
  tt <- tt[order(tt$lfc), ]
  barplot(tt$lfc, horiz = TRUE, names.arg = substr(tt$taxon, 1, 34), las = 1,
          col = ifelse(tt$lfc > 0, "#d7191c", "#2c7bb6"), cex.names = 1.01,
          xlab = "ANCOM-BC2 log fold change (autism vs control)",
          main = sprintf("Top ANCOM-BC2 taxa by |LFC| (q<0.05, n=%d)", nrow(sig)))
  abline(v = 0, lwd = 0.6)
} else {
  plot.new(); text(0.5, 0.5, "no taxa at q<0.05")
}
dev.off()
log("ANCOM-BC2 complete -> %s", OUT)
