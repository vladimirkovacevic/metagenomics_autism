#!/usr/bin/env bash
# End-to-end multi-omics analysis pipeline (PLAN_MM.md).
# Runs preprocessing -> per-modality analyses -> integration -> final PDF report.
# Prereqs: .venv with requirements_mm.txt; R with mixOmics + DESeq2 (src/install_r_deps.R).
set -euo pipefail
cd "$(dirname "$0")/.."
PY=.venv/bin/python

echo "[1/13]  preprocess";                   $PY src/mm_preprocess.py
echo "[2/13]  metagenomics";                 $PY src/mm_modality_metagenomics.py
echo "[3/13]  DESeq2 (R)";                    Rscript src/mm_deseq2.R
echo "[4/13]  pathogen annotation";          $PY src/mm_pathogens.py
echo "[5/13]  PATRIC validation (online)";   $PY src/mm_pathogen_validate.py || echo "  (PATRIC step needs internet; uses cache if present)"
echo "[6/13]  metabolomics (functional)";    $PY src/mm_modality_metabolomics.py
echo "[7/13]  clinical";                      $PY src/mm_modality_clinical.py
echo "[8/13]  MOFA2 + XGBoost";               $PY src/mm_integration_mofa.py
echo "[9/13]  DIABLO (R)";                    Rscript src/mm_integration_diablo.R
echo "[10/13] SNF + concordance + netdiff";  $PY src/mm_integration_snf_concordance.py
echo "[11/14] MOFA per age group";           $PY src/mm_integration_mofa_agegroups.py
echo "[12/14] MOFA autism-only";             $PY src/mm_integration_mofa_autism.py
echo "[12b/14] MOFA autism 3-block";         $PY src/mm_integration_mofa_autism3.py
echo "[13/14] DIABLO per age group (R)";     Rscript src/mm_integration_diablo_agegroups.R
echo "[13b/14] taxa overlap vs literature";  $PY src/mm_taxa_overlap.py
echo "[13c/14] gene-family differential";    $PY src/mm_genefamilies.py
echo "[13d/14] pathway species contribs";    $PY src/mm_pathway_contributions.py
echo "[13e/14] MaAsLin2 (R)";                Rscript src/mm_maaslin2.R
echo "[14/14] final PDF report";             $PY src/mm_report.py
echo "Done -> data/multiomics_report.pdf"
