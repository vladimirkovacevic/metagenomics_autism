#!/usr/bin/env Rscript
# R dependencies for the pipeline. Run once:  Rscript src/install_r_deps.R
#   mixOmics  -> DIABLO supervised integration (mm_integration_diablo.R)
#   DESeq2    -> count-based differential abundance (mm_deseq2.R)
#   ANCOMBC   -> ANCOM-BC2 differential abundance (mg_ancombc.R)
#   vegan     -> adonis2 + betadisper (mg_betadiv.R)
#   WGCNA     -> taxon co-abundance modules (mg_wgcna.R); pulls impute,
#                preprocessCore, GO.db, AnnotationDbi, Hmisc, dynamicTreeCut
#
# NOTE for Homebrew R on macOS: impute/preprocessCore compile Fortran and fail
# with "ld: library 'emutls_w' not found" because R's default FLIBS point at a
# gcc runtime layout Homebrew does not use. Work around it WITHOUT editing
# ~/.R/Makevars by pointing R_MAKEVARS_USER at a throwaway file:
#
#   printf 'FLIBS = -L/opt/homebrew/opt/gcc/lib/gcc/current -lgfortran -lquadmath\n' > /tmp/Makevars
#   R_MAKEVARS_USER=/tmp/Makevars Rscript src/install_r_deps.R
#
# Homebrew R also cannot install binary packages, so everything builds from
# source and the first WGCNA install takes several minutes.
options(repos = c(CRAN = "https://cloud.r-project.org"))
if (!requireNamespace("BiocManager", quietly = TRUE)) install.packages("BiocManager")
for (pkg in c("mixOmics", "DESeq2", "impute", "preprocessCore")) {
  if (!requireNamespace(pkg, quietly = TRUE))
    BiocManager::install(pkg, update = FALSE, ask = FALSE)
  cat(pkg, "installed:", requireNamespace(pkg, quietly = TRUE), "\n")
}
for (pkg in c("dynamicTreeCut", "Hmisc", "WGCNA")) {
  if (!requireNamespace(pkg, quietly = TRUE)) install.packages(pkg)
  cat(pkg, "installed:", requireNamespace(pkg, quietly = TRUE), "\n")
}

# ANCOM-BC2 needs CVXR, but ANCOMBC 2.12 calls CVXR::solve, which CVXR >= 1.1
# no longer exports ("object 'solve' is not exported by 'namespace:CVXR'"), so
# CVXR is pinned to the last compatible release. Its own deps ECOSolveR and
# Rmpfr must be present first (Rmpfr needs the mpfr/gmp system libraries;
# `brew install mpfr gmp` on macOS).
if (!requireNamespace("CVXR", quietly = TRUE) ||
    packageVersion("CVXR") > "1.0.15") {
  install.packages(c("ECOSolveR", "Rmpfr"))
  install.packages(
    "https://cran.r-project.org/src/contrib/Archive/CVXR/CVXR_1.0-15.tar.gz",
    repos = NULL, type = "source")
}
for (pkg in c("vegan", "ANCOMBC")) {
  if (!requireNamespace(pkg, quietly = TRUE))
    BiocManager::install(pkg, update = FALSE, ask = FALSE)
  cat(pkg, "installed:", requireNamespace(pkg, quietly = TRUE), "\n")
}
