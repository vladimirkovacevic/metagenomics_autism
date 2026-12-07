#!/usr/bin/env Rscript
# Covariate-adjusted PERMANOVA (adonis2) + beta-dispersion (betadisper/PERMDISP).
#
# Why this exists: skbio's permanova takes a single grouping factor, so the
# original PERMANOVA could not adjust for age, sex or sequencing depth. More
# importantly, a significant PERMANOVA can reflect unequal WITHIN-group
# dispersion rather than a shift in group centroids, so PERMANOVA alone cannot
# distinguish "the groups sit in different places" from "one group is more
# variable". betadisper tests that directly and must be read alongside it.
#
# Output -> results/metagenomics/betadiv/
suppressPackageStartupMessages(library(vegan))
options(stringsAsFactors = FALSE)

ROOT <- normalizePath(file.path(dirname(sub("--file=", "",
        grep("--file=", commandArgs(FALSE), value = TRUE)[1])), ".."))
PRE <- file.path(ROOT, "results", "preprocessed")
OUT <- file.path(ROOT, "results", "metagenomics", "betadiv")
dir.create(OUT, recursive = TRUE, showWarnings = FALSE)
logf <- file.path(ROOT, "results", "logs", "betadiv.log"); cat("", file = logf)
log <- function(...) { m <- sprintf(...); ts <- format(Sys.time(), "%H:%M:%S")
  cat(ts, "| betadiv |", m, "\n"); cat(ts, "| betadiv |", m, "\n", file = logf, append = TRUE) }

rel <- as.matrix(read.delim(file.path(PRE, "metagenomics_filt.tsv"),
                            row.names = 1, check.names = FALSE))
clr <- as.matrix(read.delim(file.path(PRE, "metagenomics_clr.tsv"),
                            row.names = 1, check.names = FALSE))
cov <- read.delim(file.path(PRE, "covariates.tsv"), row.names = 1, check.names = FALSE)
cov <- cov[rownames(rel), ]
cov$age <- as.numeric(cov$age); cov$log_depth <- as.numeric(cov$log_depth)
cov$group <- factor(cov$group, levels = c("control", "autism"))
cov$sex <- factor(cov$sex)

keep <- !is.na(cov$age) & !is.na(cov$sex) & !is.na(cov$group) & !is.na(cov$log_depth)
log("complete cases for the adjusted model: %d of %d samples", sum(keep), nrow(cov))
rel <- rel[keep, ]; clr <- clr[keep, ]; cov <- cov[keep, ]

set.seed(1)
PERM <- 999
rows <- list(); disp <- list()

for (nm in c("BrayCurtis", "Aitchison")) {
  D <- if (nm == "BrayCurtis") vegdist(rel, method = "bray") else dist(clr, method = "euclidean")

  # ---- adjusted PERMANOVA. by="margin" gives each term's unique contribution,
  # so the group effect is what survives after age, sex and depth. ----
  ad <- adonis2(D ~ age + sex + log_depth + group, data = cov,
                permutations = PERM, by = "margin")
  for (tm in setdiff(rownames(ad), c("Residual", "Total"))) {
    rows[[length(rows) + 1]] <- data.frame(
      metric = nm, term = tm, Df = ad[tm, "Df"], R2 = round(ad[tm, "R2"], 4),
      F = round(ad[tm, "F"], 3), p = ad[tm, "Pr(>F)"])
  }
  # unadjusted group-only model, for comparison with the original figure
  ad0 <- adonis2(D ~ group, data = cov, permutations = PERM)
  r0 <- if ("group" %in% rownames(ad0)) "group" else rownames(ad0)[1]
  rows[[length(rows) + 1]] <- data.frame(
    metric = nm, term = "group (unadjusted)", Df = ad0[r0, "Df"],
    R2 = round(ad0[r0, "R2"], 4), F = round(ad0[r0, "F"], 3),
    p = ad0[r0, "Pr(>F)"])

  # ---- beta dispersion: is within-group spread equal? ----
  bd <- betadisper(D, cov$group, type = "centroid")
  pt <- permutest(bd, permutations = PERM)
  dmean <- tapply(bd$distances, cov$group, mean)
  disp[[nm]] <- list(bd = bd, p = pt$tab[1, "Pr(>F)"], F = pt$tab[1, "F"], means = dmean)
  log(paste("%s: group adj R2=%.4f p=%.3f | unadj R2=%.4f p=%.3f |",
            "betadisper F=%.2f p=%.3f (mean dist-to-centroid control=%.3f autism=%.3f)"),
      nm, ad["group", "R2"], ad["group", "Pr(>F)"], ad0[r0, "R2"], ad0[r0, "Pr(>F)"],
      pt$tab[1, "F"], pt$tab[1, "Pr(>F)"], dmean[["control"]], dmean[["autism"]])
}

res <- do.call(rbind, rows)
write.csv(res, file.path(OUT, "adonis2_terms.csv"), row.names = FALSE)
write.csv(data.frame(metric = names(disp),
                     betadisper_F = sapply(disp, function(x) round(x$F, 3)),
                     betadisper_p = sapply(disp, function(x) x$p),
                     mean_dist_control = sapply(disp, function(x) round(x$means[["control"]], 4)),
                     mean_dist_autism = sapply(disp, function(x) round(x$means[["autism"]], 4))),
          file.path(OUT, "betadisper.csv"), row.names = FALSE)

# ---- figure: variance explained per term, and dispersion per group ---- #
png(file.path(OUT, "betadiv.png"), width = 1.818*(2000), height = 1.818*(900), res = 300)
par(mfrow = c(1, 3), mar = c(7, 4.5, 3.4, 1))

adj <- res[res$term != "group (unadjusted)", ]
for (nm in c("BrayCurtis", "Aitchison")) {
  sub <- adj[adj$metric == nm, ]
  bp <- barplot(100 * sub$R2, names.arg = sub$term, las = 2, cex.names = 1.16,
                col = ifelse(sub$term == "group", "#d7191c", "#2c7bb6"),
                ylab = "variance explained (%)",
                main = sprintf("%s: adonis2 (by margin)\ngroup R2=%.1f%%, p=%.3f", nm,
                               100 * sub$R2[sub$term == "group"],
                               sub$p[sub$term == "group"]))
  text(bp, 100 * sub$R2, labels = sprintf("p=%.3f", sub$p), pos = 3, cex = 1.09, xpd = NA)
}

par(mar = c(5, 4.5, 3.4, 1))
bdA <- disp[["Aitchison"]]
boxplot(bdA$bd$distances ~ cov$group, col = c("#a6dba0", "#c2a5cf"),
        xlab = "", ylab = "distance to group centroid (Aitchison)",
        main = sprintf("Beta dispersion (PERMDISP)\nF=%.2f, p=%.3f", bdA$F, bdA$p))
points(jitter(as.numeric(cov$group), 0.7), bdA$bd$distances, pch = 16, cex = 0.8, col = "grey25")
dev.off()
log("beta-diversity figure written -> %s", file.path(OUT, "betadiv.png"))
