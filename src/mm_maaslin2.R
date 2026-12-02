#!/usr/bin/env Rscript
# MaAsLin2 species differential abundance (PLAN_MM.md; Chen et al. used MaAsLin2).
# Method parity with Chen et al.: general linear model on relative abundances,
# TSS+LOG normalisation, adjusted for age + sex, reference group = control.
# Output -> results/metagenomics/maaslin2/ (+ a copy of significant results & a
# concordance summary vs the CLR-LM and DESeq2 results).

suppressMessages(library(Maaslin2))
set.seed(1)

args <- commandArgs(trailingOnly = FALSE)
fa <- sub("^--file=", "", args[grep("^--file=", args)])
ROOT <- normalizePath(file.path(if (length(fa)) dirname(fa) else getwd(), ".."))
PRE <- file.path(ROOT, "results", "preprocessed")
OUT <- file.path(ROOT, "results", "metagenomics", "maaslin2")
dir.create(OUT, recursive = TRUE, showWarnings = FALSE)
logf <- file.path(ROOT, "results", "logs", "maaslin2.log"); cat("", file = logf)
log <- function(...) { m <- sprintf(...); ts <- format(Sys.time(), "%H:%M:%S")
  cat(ts, "| maaslin2 |", m, "\n"); cat(ts, "| maaslin2 |", m, "\n", file = logf, append = TRUE) }

# filtered relative-abundance species matrix (samples x taxa) + covariates
feat <- read.delim(file.path(PRE, "metagenomics_filt.tsv"), row.names = 1, check.names = FALSE)
cov  <- read.delim(file.path(PRE, "covariates.tsv"), row.names = 1, check.names = FALSE)
cov  <- cov[rownames(feat), ]
cov$age <- as.numeric(cov$age)
cov$sex[!(cov$sex %in% c("M", "F"))] <- NA           # blank sex (K85) -> NA (2 levels)
cov$sex <- droplevels(factor(cov$sex))
cov$group <- factor(cov$group, levels = c("control", "autism"))  # control = reference
log("MaAsLin2 input: %d samples x %d taxa", nrow(feat), ncol(feat))

fit <- Maaslin2(
  input_data = feat, input_metadata = cov, output = OUT,
  fixed_effects = c("group", "age", "sex"),
  reference = c("group,control"),
  normalization = "TSS", transform = "LOG", analysis_method = "LM",
  min_prevalence = 0.0,               # already prevalence-filtered upstream
  max_significance = 0.05, plot_heatmap = FALSE, plot_scatter = FALSE)

res <- fit$results
grp <- res[res$metadata == "group", ]
grp <- grp[order(grp$qval), ]
write.csv(grp, file.path(OUT, "maaslin2_group_results.csv"), row.names = FALSE)
sig <- grp[!is.na(grp$qval) & grp$qval < 0.05, ]
log("MaAsLin2: %d taxa significant for group at q<0.05", nrow(sig))

# concordance with CLR-LM and DESeq2 (this study's other two methods)
norm_name <- function(x) tolower(gsub("[._]+", " ", gsub("[][]", "", x)))
clr <- read.csv(file.path(ROOT, "results", "metagenomics", "differential_abundance.csv"), row.names = 1)
clr_sig <- norm_name(rownames(clr)[!is.na(clr$qval) & clr$qval < 0.05])
de <- read.csv(file.path(ROOT, "results", "metagenomics", "deseq2_results.csv"))
de_sig <- norm_name(de$taxon[!is.na(de$padj) & de$padj < 0.05])
ma_sig <- norm_name(sig$feature)
conc <- data.frame(
  method = c("MaAsLin2", "MaAsLin2 & CLR-LM", "MaAsLin2 & DESeq2", "all three"),
  n = c(length(ma_sig),
        length(intersect(ma_sig, clr_sig)),
        length(intersect(ma_sig, de_sig)),
        length(Reduce(intersect, list(ma_sig, clr_sig, de_sig)))))
write.csv(conc, file.path(OUT, "maaslin2_concordance.csv"), row.names = FALSE)
log("concordance: MaAsLin2=%d; ∩CLR-LM=%d; ∩DESeq2=%d; all three=%d",
    conc$n[1], conc$n[2], conc$n[3], conc$n[4])

# figure: (a) MaAsLin2 significant-taxa coefficients; (b) method concordance
png(file.path(OUT, "maaslin2_fig.png"), width = 1.765*(2000), height = 1.765*(1000), res = 300)
par(mfrow = c(1, 2), mar = c(4, 14, 3, 1))
s2 <- sig[order(sig$coef), ]
if (nrow(s2) > 0) {
  cols <- ifelse(s2$coef > 0, "#d7191c", "#2c7bb6")   # + = autism, - = control
  barplot(s2$coef, horiz = TRUE, names.arg = substr(s2$feature, 1, 34), las = 1,
          col = cols, cex.names = 1.01, xlab = "MaAsLin2 coefficient (autism vs control)",
          main = sprintf("MaAsLin2 significant taxa (n=%d, q<0.05)", nrow(s2)))
  abline(v = 0, lwd = 0.6)
}
par(mar = c(8, 4, 3, 1))
barplot(conc$n, names.arg = conc$method, las = 2, col = "#3287be", cex.names = 1.01,
        ylab = "n taxa", main = "Method concordance (significant taxa)")
dev.off()
log("wrote maaslin2_fig.png")

# separate volcano + top-taxa panels, so Figure 3 of the metagenomics report can
# show all three differential methods side by side in the same two-panel form.
png(file.path(OUT, "maaslin2_volcano.png"), width = 1.765*(1200), height = 1.765*(1000), res = 300)
par(mar = c(4.2, 4.2, 3, 1))
gp <- grp[!is.na(grp$pval) & !is.na(grp$coef), ]
vcol <- ifelse(is.na(gp$qval) | gp$qval >= 0.05, "#B0B0B0",
               ifelse(gp$coef > 0, "#d7191c", "#2c7bb6"))
plot(gp$coef, -log10(gp$pval), pch = 16, cex = 1.01, col = vcol,
     xlab = "MaAsLin2 coefficient (autism vs control)", ylab = expression(-log[10](p)),
     main = sprintf("MaAsLin2 volcano (%d taxa, %d at q<0.05)", nrow(gp), nrow(sig)))
abline(v = 0, col = "grey70", lwd = 0.6)
if (nrow(sig) > 0) abline(h = -log10(max(sig$pval, na.rm = TRUE)), lty = 2, col = "grey50")
dev.off()

png(file.path(OUT, "maaslin2_top.png"), width = 1.765*(1300), height = 1.765*(1000), res = 300)
par(mar = c(4.2, 14, 3, 1))
if (nrow(sig) > 0) {
  tt <- sig[order(abs(sig$coef), decreasing = TRUE), ]
  tt <- tt[seq_len(min(20, nrow(tt))), ]
  tt <- tt[order(tt$coef), ]
  barplot(tt$coef, horiz = TRUE, names.arg = substr(tt$feature, 1, 34), las = 1,
          col = ifelse(tt$coef > 0, "#d7191c", "#2c7bb6"), cex.names = 1.01,
          xlab = "MaAsLin2 coefficient (autism vs control)",
          main = sprintf("Top MaAsLin2 taxa by |coef| (q<0.05, n=%d)", nrow(sig)))
  abline(v = 0, lwd = 0.6)
} else {
  plot.new(); text(0.5, 0.5, "no taxa at q<0.05")
}
dev.off()
log("wrote maaslin2_volcano.png + maaslin2_top.png")
log("MaAsLin2 complete -> results/metagenomics/maaslin2")
