#!/usr/bin/env Rscript
# ALDEx2 differential abundance on the shared filtered taxon set.
#
# WHY ALDEx2 REPLACED ANCOM-BC2 (2026-12)
# ANCOM-BC2 was removed after a permutation check showed its FDR is not
# controlled on this data. Running it with the diagnosis labels randomly
# permuted -- where there is no group effect by construction -- it still called
# 238, 157 and 422 taxa at q<0.05 (mean 272) against 459 observed, an empirical
# false-discovery rate near 59% rather than the nominal 5%. Restricting it to
# denser taxa helped but did not fix it: at prv_cut=0.20 the same check gave 43
# and 30 permuted against 178 observed, still ~21%.
# The cause is sparsity. ANCOM-BC2's calls concentrated in taxa that are median
# 85% zeros (against 61% across all tested taxa), where its log-ratio estimates
# depend on the pseudocount; that is exactly what its own passed_ss check
# detects, and passed_ss rejected 458 of the 459.
#
# ALDEx2 attacks that failure mode directly rather than papering over it: it
# draws mc.samples Monte Carlo instances from a Dirichlet posterior over each
# sample's counts, so the uncertainty of a near-zero count is propagated into
# the inference instead of being replaced by a fixed pseudocount. It is also
# the most conservative and most reproducible method in the largest published
# benchmark (Nearing et al. 2022, Nat Commun 13:342, 14 methods x 38 datasets).
#
# Refs: Fernandes et al. (2013) PLoS One 8:e67019; Fernandes et al. (2014)
#       Microbiome 2:15; Gloor et al. (2017) Front Microbiol 8:2224.
#
# NOTE on design: ALDEx2 runs on the SAME filtered taxon set as the CLR linear
# model and DESeq2, so the three-method comparison is on identical input.
# Sequencing depth is deliberately NOT in the model: the CLR transform inside
# ALDEx2 is the compositional normalisation, and adding log_depth would
# double-correct, exactly as for ANCOM-BC2 before it.
#
# Output -> results/metagenomics/aldex2/
suppressPackageStartupMessages(library(ALDEx2))
options(stringsAsFactors = FALSE)

MC_SAMPLES <- 128   # Dirichlet instances; ALDEx2's default

ROOT <- normalizePath(file.path(dirname(sub("--file=", "",
        grep("--file=", commandArgs(FALSE), value = TRUE)[1])), ".."))
PRE <- file.path(ROOT, "results", "preprocessed")
OUT <- file.path(ROOT, "results", "metagenomics", "aldex2")
dir.create(OUT, recursive = TRUE, showWarnings = FALSE)
logf <- file.path(ROOT, "results", "logs", "aldex2.log"); cat("", file = logf)
log <- function(...) { m <- sprintf(...); ts <- format(Sys.time(), "%H:%M:%S")
  cat(ts, "| aldex2 |", m, "\n"); cat(ts, "| aldex2 |", m, "\n", file = logf, append = TRUE) }

counts <- as.matrix(read.delim(file.path(PRE, "metagenomics_counts.tsv"),
                               row.names = 1, check.names = FALSE))
filt <- read.delim(file.path(PRE, "metagenomics_filt.tsv"), row.names = 1, check.names = FALSE)
cov  <- read.delim(file.path(PRE, "covariates.tsv"), row.names = 1, check.names = FALSE)

counts <- counts[intersect(colnames(filt), rownames(counts)), , drop = FALSE]
cov <- cov[colnames(counts), ]
cov$age <- as.numeric(cov$age)
cov$sex <- factor(cov$sex)
cov$group <- factor(cov$group, levels = c("control", "autism"))   # +Est = up in autism
keep <- !is.na(cov$age) & !is.na(cov$sex) & !is.na(cov$group)
counts <- counts[, keep]; cov <- cov[keep, ]
log("ALDEx2 input: %d taxa x %d samples (%s); mc.samples=%d",
    nrow(counts), ncol(counts), paste(levels(cov$group), collapse = "/"), MC_SAMPLES)

mm <- model.matrix(~ age + sex + group, data = cov)
set.seed(1)
clr <- aldex.clr(counts, mm, mc.samples = MC_SAMPLES, denom = "all", verbose = FALSE)
gl  <- aldex.glm(clr, mm)

cn <- function(pat) grep(pat, colnames(gl), value = TRUE, fixed = TRUE)[1]
est <- cn("groupautism:Est"); if (is.na(est)) est <- grep("groupautism.*Est", colnames(gl), value = TRUE)[1]
se  <- grep("groupautism.*SE$", colnames(gl), value = TRUE)[1]
pv  <- grep("groupautism.*pval$", colnames(gl), value = TRUE)[1]
qv  <- grep("groupautism.*pval\\.holm$|groupautism.*BH$", colnames(gl), value = TRUE)[1]
if (is.na(pv)) stop("could not locate the groupautism p-value column: ",
                    paste(colnames(gl), collapse = ", "))

out <- data.frame(taxon = rownames(gl),
                  lfc = gl[[est]], se = gl[[se]],
                  pval = gl[[pv]],
                  qval = if (!is.na(qv)) gl[[qv]] else p.adjust(gl[[pv]], method = "BH"))
# Re-apply BH ourselves so the FDR family is explicit and matches the other two.
out$qval <- p.adjust(out$pval, method = "BH")
out$significant <- !is.na(out$qval) & out$qval < 0.05
out <- out[order(out$qval), ]
write.csv(out, file.path(OUT, "aldex2_results.csv"), row.names = FALSE)

sig <- out[out$significant, ]
log("ALDEx2: %d of %d taxa significant at BH q<0.05", nrow(sig), nrow(out))
if (nrow(sig)) log("top: %s", paste(head(sprintf("%s (Est=%+.2f, q=%.3g)",
    sig$taxon, sig$lfc, sig$qval), 6), collapse = "; "))
write.csv(data.frame(n_taxa = nrow(out), n_sig = nrow(sig), mc_samples = MC_SAMPLES),
          file.path(OUT, "aldex2_summary.csv"), row.names = FALSE)

# ---- volcano ---- #
png(file.path(OUT, "aldex2_volcano.png"), width = 1.765*(1200), height = 1.765*(1000), res = 300)
par(mar = c(4.2, 4.2, 3, 1))
vcol <- ifelse(!out$significant, "#B0B0B0", ifelse(out$lfc > 0, "#d7191c", "#2c7bb6"))
plot(out$lfc, -log10(out$pval), pch = 16, cex = 1.01, col = vcol,
     xlab = "ALDEx2 CLR model estimate (autism vs control)", ylab = expression(-log[10](p)),
     main = sprintf("ALDEx2 volcano (%d taxa, %d at q<0.05)", nrow(out), nrow(sig)))
abline(v = 0, col = "grey70", lwd = 0.6)
if (nrow(sig)) abline(h = -log10(max(sig$pval, na.rm = TRUE)), lty = 2, col = "grey50")
dev.off()

# ---- top taxa ---- #
png(file.path(OUT, "aldex2_top.png"), width = 1.765*(1300), height = 1.765*(1000), res = 300)
par(mar = c(4.2, 14, 3, 1))
if (nrow(sig) > 0) {
  tt <- sig[order(abs(sig$lfc), decreasing = TRUE), ]
  tt <- tt[seq_len(min(20, nrow(tt))), ]
  tt <- tt[order(tt$lfc), ]
  barplot(tt$lfc, horiz = TRUE, names.arg = substr(tt$taxon, 1, 34), las = 1,
          col = ifelse(tt$lfc > 0, "#d7191c", "#2c7bb6"), cex.names = 1.01,
          xlab = "ALDEx2 CLR model estimate (autism vs control)",
          main = sprintf("Top ALDEx2 taxa by |estimate| (q<0.05, n=%d)", nrow(sig)))
  abline(v = 0, lwd = 0.6)
} else {
  plot.new(); text(0.5, 0.5, "no taxa at q<0.05")
}
dev.off()
log("ALDEx2 complete -> %s", OUT)
