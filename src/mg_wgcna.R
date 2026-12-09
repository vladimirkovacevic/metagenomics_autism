#!/usr/bin/env Rscript
# Adapted WGCNA on the metagenomic taxon matrix (PLAN_MM.md addendum).
#
# Adaptations for microbiome data (vs the transcriptomic default):
#   * input is CLR-transformed relative abundance, not log-expression, so the
#     compositional constraint is already handled upstream;
#   * biweight midcorrelation (bicor) instead of Pearson, because taxon
#     abundances carry heavy-tailed outliers;
#   * "signed hybrid" network: negative correlations are set to zero rather
#     than folded in, so modules are co-abundance groups, not anti-correlated
#     mixtures;
#   * small minClusterSize (8) because there are ~250 taxa, not ~20k genes.
#
# Run twice: all samples (trait = group/age/sex) and the ASD subset
# (traits = age/sex + SSDS/SDQ/GIRBI symptom scores).
# Outputs -> results/metagenomics/wgcna/
suppressPackageStartupMessages({ library(WGCNA); library(dynamicTreeCut) })
options(stringsAsFactors = FALSE)
# Threading is deliberately OFF: WGCNA's forked backend deadlocks on the second
# pickSoftThreshold call, and with ~250 taxa there is nothing to parallelise.
disableWGCNAThreads()

ROOT <- normalizePath(file.path(dirname(sub("--file=", "",
        grep("--file=", commandArgs(FALSE), value = TRUE)[1])), ".."))
PRE <- file.path(ROOT, "results", "preprocessed")
OUT <- file.path(ROOT, "results", "metagenomics", "wgcna")
dir.create(OUT, recursive = TRUE, showWarnings = FALSE)
logf <- file.path(ROOT, "results", "logs", "wgcna.log"); cat("", file = logf)
log <- function(...) { m <- sprintf(...); ts <- format(Sys.time(), "%H:%M:%S")
  cat(ts, "| wgcna |", m, "\n"); cat(ts, "| wgcna |", m, "\n", file = logf, append = TRUE) }

# Strict taxon filter (prevalence >=10%, mean rel. abund. >=1e-4), the same set
# SNF uses: co-abundance correlations between taxa that are zero in >90% of
# samples are dominated by the shared zeros, not by co-variation.
clr <- as.matrix(read.delim(file.path(PRE, "metagenomics_clr_snf.tsv"),
                            row.names = 1, check.names = FALSE))      # samples x taxa
cov <- read.delim(file.path(PRE, "covariates.tsv"), row.names = 1, check.names = FALSE)
cov <- cov[rownames(clr), ]
scores <- read.delim(file.path(PRE, "clinical_scores.tsv"), row.names = 1, check.names = FALSE)
log("input: %d samples x %d taxa", nrow(clr), ncol(clr))

POWERS <- 1:20
MIN_MOD <- 8
MERGE_H <- 0.25

run_wgcna <- function(datExpr, traits, tag, title, cor_method = "pearson") {
  gg <- goodSamplesGenes(datExpr, verbose = 0)
  if (!gg$allOK) {
    datExpr <- datExpr[gg$goodSamples, gg$goodGenes, drop = FALSE]
    traits <- traits[gg$goodSamples, , drop = FALSE]
    log("[%s] dropped %d taxa / %d samples failing goodSamplesGenes", tag,
        sum(!gg$goodGenes), sum(!gg$goodSamples))
  }

  # ---- soft threshold: lowest power reaching scale-free topology ---- #
  sft <- pickSoftThreshold(datExpr, powerVector = POWERS,
                           networkType = "signed hybrid", verbose = 0)
  beta <- sft$powerEstimate
  if (is.na(beta)) {                       # no power hits R^2=0.9: take the best fit
    beta <- sft$fitIndices$Power[which.max(-sign(sft$fitIndices$slope) *
                                           sft$fitIndices$SFT.R.sq)]
    log("[%s] no power reached the R^2 cut; using best-fit beta=%d", tag, beta)
  }
  r2 <- -sign(sft$fitIndices$slope) * sft$fitIndices$SFT.R.sq
  write.csv(data.frame(power = sft$fitIndices$Power, scale_free_R2 = r2,
                       mean_connectivity = sft$fitIndices$mean.k.),
            file.path(OUT, sprintf("%s_softthreshold.csv", tag)), row.names = FALSE)

  png(file.path(OUT, sprintf("%s_softthreshold.png", tag)), width = 1.875*(1500), height = 1.875*(650), res = 300)
  par(mfrow = c(1, 2), mar = c(4.2, 4.2, 3, 1))
  plot(sft$fitIndices$Power, r2, type = "n", xlab = "soft-threshold power",
       ylab = expression(paste("scale-free topology fit  ", R^2)),
       main = sprintf("%s\nchosen beta = %d", title, beta))
  text(sft$fitIndices$Power, r2, labels = POWERS, col = ifelse(POWERS == beta, "#d7191c", "#2c7bb6"))
  abline(h = 0.80, col = "grey50", lty = 2)
  plot(sft$fitIndices$Power, sft$fitIndices$mean.k., type = "n",
       xlab = "soft-threshold power", ylab = "mean connectivity", main = "Mean connectivity")
  text(sft$fitIndices$Power, sft$fitIndices$mean.k., labels = POWERS,
       col = ifelse(POWERS == beta, "#d7191c", "#2c7bb6"))
  dev.off()

  # ---- network, TOM, modules ---- #
  adj <- adjacency(datExpr, power = beta, type = "signed hybrid",
                   corFnc = "bicor", corOptions = list(maxPOutliers = 0.1))
  TOM <- TOMsimilarity(adj, TOMType = "signed", verbose = 0)
  dissTOM <- 1 - TOM
  taxaTree <- hclust(as.dist(dissTOM), method = "average")
  dyn <- cutreeDynamic(dendro = taxaTree, distM = dissTOM, deepSplit = 2,
                       pamRespectsDendro = FALSE, minClusterSize = MIN_MOD)
  dynColors <- labels2colors(dyn)
  merge <- mergeCloseModules(datExpr, dynColors, cutHeight = MERGE_H, verbose = 0)
  modColors <- merge$colors
  MEs <- orderMEs(merge$newMEs)
  nmod <- length(unique(modColors[modColors != "grey"]))
  log("[%s] beta=%d -> %d modules (+grey), sizes: %s", tag, beta, nmod,
      paste(sprintf("%s=%d", names(table(modColors)), table(modColors)), collapse = ", "))

  png(file.path(OUT, sprintf("%s_dendrogram.png", tag)), width = 1.875*(1600), height = 1.875*(900), res = 300)
  plotDendroAndColors(taxaTree, cbind(dynColors, modColors),
                      c("dynamic", sprintf("merged (%d)", nmod)),
                      dendroLabels = FALSE, hang = 0.03, addGuide = TRUE, guideHang = 0.05,
                      main = sprintf("%s: taxon clustering on TOM dissimilarity", title))
  dev.off()

  # ---- module-trait relationships ---- #
  # MEgrey is excluded. Grey is not a module: it is the bin of taxa that joined
  # none, so "correlates with MEgrey" means "correlates with the unassigned
  # remainder", which is not a finding anyone can act on. Dropping it also
  # shrinks the BH-FDR family by one column, which can only help the real ones.
  ME_t <- MEs[, colnames(MEs) != "MEgrey", drop = FALSE]
  if (ncol(ME_t) < ncol(MEs))
    log("[%s] MEgrey excluded from the module-trait grid (%d real modules remain)",
        tag, ncol(ME_t))
  mtc <- cor(ME_t, traits, use = "pairwise.complete.obs", method = cor_method)
  # The p-value must use the number of samples that actually entered each
  # correlation, not the cohort size: the symptom scores run from 57% to 100%
  # observed, so a single n would overstate significance for the sparse ones by
  # pretending 99 children answered when 56 did.
  n_obs <- matrix(rep(colSums(!is.na(traits)), each = nrow(mtc)),
                  nrow = nrow(mtc), dimnames = dimnames(mtc))
  mtp <- corPvalueStudent(mtc, n_obs)
  write.csv(n_obs[1, , drop = FALSE], file.path(OUT, sprintf("%s_trait_n.csv", tag)),
            row.names = FALSE)
  # BH-FDR across the whole module x trait grid: with many modules and many
  # symptom scores the grid is large, so raw cell p-values are not enough.
  mtq <- matrix(p.adjust(as.vector(mtp), method = "BH"), nrow = nrow(mtp),
                dimnames = dimnames(mtp))
  write.csv(mtc, file.path(OUT, sprintf("%s_module_trait_cor.csv", tag)))
  write.csv(mtp, file.path(OUT, sprintf("%s_module_trait_p.csv", tag)))
  write.csv(mtq, file.path(OUT, sprintf("%s_module_trait_q.csv", tag)))
  write.csv(MEs, file.path(OUT, sprintf("%s_eigentaxa.csv", tag)))

  # Traits ranked by their best module, so the reader does not have to scan the
  # grid by eye for the strongest associations. raw_p and q_BH are both given:
  # the heatmap cells print the RAW p, and only q judges significance.
  best_i <- apply(mtp, 2, which.min)
  rank_df <- data.frame(
    clinical_variable = colnames(mtp),
    n = as.integer(n_obs[1, ]),
    best_module = rownames(mtp)[best_i],
    rho = round(mtc[cbind(best_i, seq_len(ncol(mtc)))], 3),
    raw_p = signif(mtp[cbind(best_i, seq_len(ncol(mtp)))], 4),
    q_BH = round(mtq[cbind(best_i, seq_len(ncol(mtq)))], 3),
    row.names = NULL)
  rank_df <- rank_df[order(rank_df$raw_p), ]
  rank_df$rank <- seq_len(nrow(rank_df))
  rank_df <- rank_df[, c("rank", setdiff(colnames(rank_df), "rank"))]
  write.csv(rank_df, file.path(OUT, sprintf("%s_trait_ranking.csv", tag)), row.names = FALSE)
  log("[%s] traits with raw p<0.05 for some module: %d of %d; with q<0.05: %d",
      tag, sum(rank_df$raw_p < 0.05), nrow(rank_df), sum(rank_df$q_BH < 0.05))

  # With many traits a modules-by-traits heatmap becomes extremely wide and is
  # unreadable once embedded as a report panel, so transpose it: traits down the
  # rows, modules across the columns.
  # Traits are displayed in ascending order of their BEST p across the modules,
  # so the panel reads top-down from the strongest association to the weakest
  # and matches the ranking table. Display order only: r, p and q are computed
  # over the whole grid and the CSVs keep the input order.
  trait_ord <- order(apply(mtp, 2, min))
  mtc_d <- mtc[, trait_ord, drop = FALSE]
  mtp_d <- mtp[, trait_ord, drop = FALSE]
  mtq_d <- mtq[, trait_ord, drop = FALSE]

  flip <- ncol(mtc_d) > 6
  M <- if (flip) t(mtc_d) else mtc_d
  # Carry each trait's n into its label: the scores are unequally observed and
  # a reader comparing two rows needs to see that.
  lab_n <- sprintf("%s (n=%d)", colnames(mtc_d), n_obs[1, trait_ord])
  P <- if (flip) t(mtp_d) else mtp_d
  Q <- if (flip) t(mtq_d) else mtq_d
  txt <- paste0(signif(M, 2), "\n(", signif(P, 1), ")")
  dim(txt) <- dim(M)
  # With many traits one tall strip renders as a sliver on the report page, so
  # split it into side-by-side blocks of at most MAXROW rows each. The split is
  # presentational only: r, p and q are computed over the whole grid.
  MAXROW <- 34
  nblk <- if (flip) max(1, ceiling(nrow(M) / MAXROW)) else 1
  rows_per <- ceiling(nrow(M) / nblk)
  ww <- max(1300, nblk * (205 * ncol(M) + 760))
  hh <- max(900, (if (flip) 82 else 115) * min(nrow(M), rows_per) + 440)
  png(file.path(OUT, sprintf("%s_module_trait.png", tag)), width = 1.875*(ww), height = 1.875*(hh), res = 300)
  par(mfrow = c(1, nblk))
  ylabs_all <- if (flip) lab_n else rownames(M)
  for (b in seq_len(nblk)) {
    rr <- seq((b - 1) * rows_per + 1, min(b * rows_per, nrow(M)))
    Mb <- M[rr, , drop = FALSE]; tb <- txt[rr, , drop = FALSE]
    par(mar = c(if (flip) 7 else 11, 15, 3.4, 1.2))
    labeledHeatmap(Matrix = Mb, xLabels = colnames(Mb), yLabels = ylabs_all[rr],
                   ySymbols = ylabs_all[rr], colorLabels = FALSE,
                   colors = colorRampPalette(c("#2c7bb6", "#f7f7f7", "#d7191c"))(50),
                   textMatrix = tb, setStdMargins = FALSE,
                   cex.text = if (flip) 0.70 else 0.88, cex.lab = if (flip) 0.82 else 1.0,
                   zlim = c(-1, 1),
                   main = if (b == 1)
                     sprintf("%s: module eigentaxa vs traits (%s)\nrho (RAW p, NOT corrected); smallest BH-FDR q = %.3g over all %d cells",
                             title, cor_method, min(mtq), length(mtq)) else "")
  }
  dev.off()

  # ---- strongest module-trait pair: eigentaxon by trait ---- #
  best <- which(mtp == min(mtp), arr.ind = TRUE)[1, ]
  bmod <- rownames(mtc)[best[1]]; btrait <- colnames(traits)[best[2]]
  png(file.path(OUT, sprintf("%s_top_module.png", tag)), width = 1.875*(1450), height = 1.875*(700), res = 300)
  par(mfrow = c(1, 2), mar = c(4.5, 4.5, 3.2, 1))
  tv <- traits[, btrait]
  if (length(unique(na.omit(tv))) <= 3) {
    boxplot(MEs[, bmod] ~ tv, col = c("#c2a5cf", "#a6dba0"), xlab = btrait,
            ylab = sprintf("%s eigentaxon", bmod),
            main = sprintf("%s vs %s\nr=%.2f, p=%.2g", bmod, btrait,
                           mtc[best[1], best[2]], mtp[best[1], best[2]]))
    points(jitter(as.numeric(factor(tv)), 0.6), MEs[, bmod], pch = 16, cex = 0.87, col = "grey25")
  } else {
    plot(tv, MEs[, bmod], pch = 16, col = "#2c7bb6", xlab = btrait,
         ylab = sprintf("%s eigentaxon", bmod),
         main = sprintf("%s vs %s\nr=%.2f, p=%.2g", bmod, btrait,
                        mtc[best[1], best[2]], mtp[best[1], best[2]]))
    abline(lm(MEs[, bmod] ~ tv), col = "#d7191c", lwd = 2)
  }
  # module membership vs trait significance inside that module
  inmod <- modColors == sub("^ME", "", bmod)
  MM <- as.numeric(cor(datExpr[, inmod, drop = FALSE], MEs[, bmod], use = "p"))
  GS <- as.numeric(cor(datExpr[, inmod, drop = FALSE], tv, use = "p"))
  plot(MM, GS, pch = 16, col = sub("^ME", "", bmod), xlab = "module membership (kME)",
       ylab = sprintf("taxon significance for %s", btrait),
       main = sprintf("%s module: %d taxa\ncor=%.2f", bmod, sum(inmod),
                      suppressWarnings(cor(MM, GS, use = "p"))))
  abline(h = 0, col = "grey70", lty = 2)
  dev.off()

  # hub taxa (highest kME) per module, for the report table
  kME <- signedKME(datExpr, MEs, outputColumnName = "kME")
  # each taxon's membership (kME) in its OWN module, so module lists can be ranked
  own <- kME[cbind(seq_along(modColors), match(paste0("kME", modColors), colnames(kME)))]
  write.csv(data.frame(taxon = colnames(datExpr), module = modColors, kME = round(own, 3)),
            file.path(OUT, sprintf("%s_modules.csv", tag)), row.names = FALSE)
  hubs <- do.call(rbind, lapply(setdiff(unique(modColors), "grey"), function(m) {
    idx <- which(modColors == m)
    k <- kME[idx, paste0("kME", m)]
    o <- order(k, decreasing = TRUE)[1:min(6, length(idx))]
    data.frame(module = m, taxon = colnames(datExpr)[idx][o], kME = round(k[o], 3))
  }))
  write.csv(hubs, file.path(OUT, sprintf("%s_hub_taxa.csv", tag)), row.names = FALSE)

  data.frame(tag = tag, n_samples = nrow(datExpr), n_taxa = ncol(datExpr), beta = beta,
             n_modules = nmod, n_grey = sum(modColors == "grey"),
             top_module = bmod, top_trait = btrait,
             top_r = round(mtc[best[1], best[2]], 3), top_p = signif(mtp[best[1], best[2]], 3),
             top_q = signif(mtq[best[1], best[2]], 3),
             n_pairs = length(mtp), n_trait_pairs_p05 = sum(mtp < 0.05),
             expected_p05 = round(0.05 * length(mtp), 1),
             n_trait_pairs_q05 = sum(mtq < 0.05), min_q = signif(min(mtq), 3),
             top_hubs = paste(head(hubs$taxon[hubs$module == sub("^ME", "", bmod)], 3),
                              collapse = "; "))
}

# ---------------- all samples: group / age / sex ---------------- #
tr_all <- data.frame(autism = as.numeric(cov$group == "autism"),
                     age = as.numeric(cov$age),
                     male = as.numeric(cov$sex == "M"))
rownames(tr_all) <- rownames(clr)
s_all <- run_wgcna(clr, as.matrix(tr_all), "all", "All samples")

# ---------------- ASD only: age / sex + EVERY clinical variable ---------------- #
# Traits are no longer just the symptom-score block. The whole analysis-ready
# clinical table enters: diagnoses, history, medication, GI symptoms and the
# derived scores alike. Two consequences are stated in the caption rather than
# hidden. First, the correlation is SPEARMAN, not Pearson: most of these are
# binary or ordinal codes, and a rank correlation is the honest statistic for
# them (on a binary variable it is a point-biserial on ranks). Second, the
# BH-FDR family grows with the grid, so individual cells need a smaller raw p
# to survive -- that is the price of asking every question at once, not a
# defect of the correction.
a_idx <- rownames(cov)[cov$group == "autism"]
clin_all <- read.delim(file.path(PRE, "clinical_analysis.tsv"), row.names = 1,
                       check.names = FALSE)
clin_all <- clin_all[a_idx, , drop = FALSE]
# `group` is constant inside the autism arm, `sex`/`pol_deteta_ispitanika` are
# added explicitly below, and age_from_workbook is a provenance flag, not data.
drop_cols <- c("group", "sex", "age", "pol_deteta_ispitanika", "age_from_workbook")
clin_all <- clin_all[, !(colnames(clin_all) %in% drop_cols), drop = FALSE]
sc <- as.data.frame(lapply(clin_all, function(x) suppressWarnings(as.numeric(as.character(x)))))
colnames(sc) <- colnames(clin_all); rownames(sc) <- a_idx
n_before <- ncol(sc)
sc <- sc[, colSums(!is.na(sc)) >= 0.5 * length(a_idx), drop = FALSE]   # >=50% observed
sc <- sc[, vapply(sc, function(x) length(unique(x[!is.na(x)])) > 1, logical(1)), drop = FALSE]
log("[asd] traits: %d clinical variables -> %d after >=50%% observed and non-constant",
    n_before, ncol(sc))
# Missing scores are NOT filled in. They used to be replaced by the column
# median, which for the sparsest score meant inventing 43 of 99 values; that
# shrinks the variance and pulls every correlation involving it toward zero.
# cor() below uses pairwise complete observations instead, and the p-value uses
# the per-trait n, so a missing answer simply removes that child from that
# trait's correlation.
tr_asd <- cbind(data.frame(age = as.numeric(cov[a_idx, "age"]),
                           male = as.numeric(cov[a_idx, "sex"] == "M")),
                sc)
s_asd <- run_wgcna(clr[a_idx, ], as.matrix(tr_asd), "asd", "ASD only",
                   cor_method = "spearman")

write.csv(rbind(s_all, s_asd), file.path(OUT, "wgcna_summary.csv"), row.names = FALSE)
log("WGCNA complete -> %s", OUT)
