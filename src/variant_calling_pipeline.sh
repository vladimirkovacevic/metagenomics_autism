#!/bin/bash
# =====================================================================
# Microbial genomic variant calling pipeline
# Replicates: Chen et al. 2026, Cell Reports Medicine 7, 102516
# "Integrative multi-omics reveals microbial genomic variants driving
#  altered host-microbe interactions in autism spectrum disorder"
#
# Pipeline (per paper "Microbial genomic variants detection and annotation"):
#   1. BWA-MEM align reads to 42 microbial reference strains
#   2. SAMtools sort alignments
#   3. Picard MarkDuplicates (remove PCR/optical duplicates)
#   4. GATK HaplotypeCaller (ploidy=1) call SNVs/InDels
#
# Required inputs (not provided):
#   - Reference genome FASTA for 42 strains (from paper's Data S4)
#   - Species list meeting: mean rel abundance >0.5%, prevalence >50%
#
# Output: per-sample VCF files, ready for prevalence filtering
#   InDels: prevalence >20%   SNVs: prevalence >40%
# =====================================================================
set -euo pipefail

# ----- Paths -----
REPO="/Users/vladimirk/repositories/meta_imgge"
TOOLS="$REPO/tools"
DATA="$REPO/chen/data"
OUT="$REPO/results/variant_calling"

# Tool binaries
BWA="$TOOLS/bwa/bwa"
SAMTOOLS="$TOOLS/samtools/samtools"
JAVA="$TOOLS/jdk-17.0.13+11/Contents/Home/bin/java"
PICARD="$TOOLS/picard.jar"
GATK="$TOOLS/gatk/gatk-4.4.0.0/gatk-package-4.4.0.0-local.jar"

# Threads
THREADS=4

# ----- Reference genome (REQUIRED - not provided) -----
# REF="$REPO/chen/refs/combined_42_strains.fa"
# If you have the 42 reference strain FASTAs, combine them into one file
# and set REF above, then uncomment the REF check below.

if [ -z "${REF:-}" ] || [ ! -f "$REF" ]; then
    echo "ERROR: Reference genome FASTA not set or not found."
    echo "Set REF to the combined 42-strain reference FASTA (from Data S4)."
    echo "Example: REF=/path/to/combined_42_strains.fa"
    exit 1
fi

mkdir -p "$OUT"

# ----- Step 0: Index reference (once) -----
echo "[Step 0] Indexing reference with BWA-MEM..."
if [ ! -f "$REF.bwt" ]; then
    "$BWA" index "$REF"
else
    echo "  Reference index already exists, skipping."
fi

# ----- Samples -----
declare -A SAMPLES
# Format: SAMPLE_NAME="R1.fq.gz R2.fq.gz"
SAMPLES[A1]="$DATA/A1_1.fq.gz $DATA/A1_2.fq.gz"

# ----- Per-sample pipeline -----
for SAMPLE in "${!SAMPLES[@]}"; do
    R1_R2="${SAMPLES[$SAMPLE]}"
    set -- $R1_R2
    R1="$1"
    R2="$2"

    echo ""
    echo "=========================================="
    echo "Processing sample: $SAMPLE"
    echo "  R1: $R1"
    echo "  R2: $R2"
    echo "=========================================="

    # Step 1: BWA-MEM align -> SAMtools sort -> BAM
    echo "[Step 1] BWA-MEM align + SAMtools sort..."
    BAM="$OUT/${SAMPLE}.bam"
    if [ ! -f "$BAM" ]; then
        "$BWA" mem -t "$THREADS" "$REF" "$R1" "$R2" 2>"$OUT/${SAMPLE}.bwa_mem.log" \
            | "$SAMTOOLS" sort -@ "$THREADS" -o "$BAM" -
        "$SAMTOOLS" index "$BAM"
    else
        echo "  BAM already exists, skipping alignment."
    fi

    # Step 2: Picard MarkDuplicates
    echo "[Step 2] Picard MarkDuplicates..."
    DEDUP_BAM="$OUT/${SAMPLE}.dedup.bam"
    METRICS="$OUT/${SAMPLE}.dup_metrics.txt"
    if [ ! -f "$DEDUP_BAM" ]; then
        "$JAVA" -jar "$PICARD" MarkDuplicates \
            I="$BAM" \
            O="$DEDUP_BAM" \
            M="$METRICS" \
            CREATE_INDEX=true \
            VALIDATION_STRINGENCY=SILENT
    else
        echo "  Dedup BAM already exists, skipping."
    fi

    # Step 3: GATK HaplotypeCaller (ploidy=1)
    echo "[Step 3] GATK HaplotypeCaller variant calling..."
    VCF="$OUT/${SAMPLE}.raw.vcf.gz"
    if [ ! -f "$VCF" ]; then
        "$JAVA" -jar "$GATK" HaplotypeCaller \
            -R "$REF" \
            -I "$DEDUP_BAM" \
            -O "$VCF" \
            -ploidy 1 \
            --min-base-quality-score 20
    else
        echo "  VCF already exists, skipping calling."
    fi

    echo "[Done] $Sample -> $VCF"
done

echo ""
echo "=========================================="
echo "Pipeline complete. Outputs in: $OUT"
echo "Next step: merge VCFs across samples and apply"
echo "  prevalence filters (InDels >20%, SNVs >40%)"
echo "=========================================="