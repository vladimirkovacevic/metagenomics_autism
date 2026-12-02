#!/usr/bin/env Rscript
# DESeq2 differential abundance for metagenomic taxon counts (PLAN_MM.md §4.1).
# Negative-binomial model on Bracken read counts, adjusted for age + sex.
# Output -> results/metagenomics/deseq2_results.csv (+ volcano PNG).

suppressMessages({library(DESeq2)})
set.seed(1)

args <- commandArgs(trailingOnly = FALSE)
fa <- sub("^--file=", "", args[grep("^--file=", args)])
ROOT <- normalizePath(file.path(if (length(fa)) dirname(fa) else getwd(), ".."))
PRE <- file.path(ROOT, "results", "preprocessed")
OUT <- file.path(ROOT, "results", "metagenomics")
logf <- file.path(ROOT, "results", "logs", "deseq2.log"); cat("", file = logf)
log <- function(...) { m <- sprintf(...); ts <- format(Sys.time(), "%H:%M:%S")
  cat(ts, "| deseq2 |", m, "\n"); cat(ts, "| deseq2 |", m, "\n", file = logf, append = TRUE) }

counts <- as.matrix(read.delim(file.path(PRE, "metagenomics_counts.tsv"),
                               row.names = 1, check.names = FALSE))
cov <- read.delim(file.path(PRE, "covariates.tsv"), row.names = 1, check.names = FALSE)
cov <- cov[colnames(counts), ]
cov$age <- as.numeric(cov$age)

# complete cases for the design (drop the 2 samples missing age/sex)
keep_s <- !is.na(cov$age) & !is.na(cov$sex) & !is.na(cov$group)
counts <- counts[, keep_s]; cov <- cov[keep_s, ]
cov$group <- relevel(factor(cov$group), ref = "control")   # +log2FC = up in autism
cov$sex <- factor(cov$sex)

# Use the SAME filtered taxon set as the CLR linear model and MaAsLin2
# (prevalence >=10% and mean relative abundance >=1e-4, from mm_preprocess.py),
# so the three differential methods are compared on identical features.
filt <- read.delim(file.path(PRE, "metagenomics_filt.tsv"),
                   row.names = 1, check.names = FALSE)
keep_t <- colnames(filt)
missing <- setdiff(keep_t, rownames(counts))
if (length(missing)) log("WARNING: %d filtered taxa absent from counts: %s",
                         length(missing), paste(head(missing, 5), collapse = ", "))
counts <- counts[intersect(keep_t, rownames(counts)), , drop = FALSE]
log("DESeq2 input: %d taxa x %d samples (%s) -- shared filtered set",
    nrow(counts), ncol(counts), paste(levels(cov$group), collapse = "/"))

dds <- DESeqDataSetFromMatrix(countData = counts, colData = cov,
                              design = ~ age + sex + group)
dds <- DESeq(dds, quiet = TRUE)
res <- results(dds, name = "group_autism_vs_control")
res <- as.data.frame(res[order(res$padj), ])
res$taxon <- rownames(res)
res <- res[, c("taxon", "baseMean", "log2FoldChange", "lfcSE", "pvalue", "padj")]
write.csv(res, file.path(OUT, "deseq2_results.csv"), row.names = FALSE)
nsig <- sum(res$padj < 0.05, na.rm = TRUE)
log("DESeq2 complete: %d taxa significant at padj<0.05", nsig)

# volcano
png(file.path(OUT, "deseq2_volcano.png"), width = 1.5*(1500), height = 1.5*(1200), res = 300)
sigcol <- ifelse(is.na(res$padj) | res$padj >= 0.05, "#B0B0B0",
                 ifelse(res$log2FoldChange > 0, "#d7191c", "#2c7bb6"))
plot(res$log2FoldChange, -log10(res$padj), pch = 19, cex = 0.87, col = sigcol,
     xlab = "log2 fold change (autism vs control)", ylab = "-log10(padj)",
     main = sprintf("DESeq2 differential taxa (%d sig at padj<0.05)", nsig))
abline(h = -log10(0.05), lty = 2)
dev.off()
log("wrote deseq2_volcano.png")
