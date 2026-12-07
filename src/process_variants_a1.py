#!/usr/bin/env python3
"""
Process A1 raw VCF following Chen et al. 2026 variant analysis workflow.
Steps:
  1. Quality-filter VCF (QUAL >= 20, DP >= 1)  -- Chen's GATK error prob < 1%
  2. Separate SNVs vs InDels                    -- from VCF REF/ALT lengths
  3. Annotate by strain/species                 -- contig: species|strain|GCF|header
  4. Count variants per strain                  -- group by contig prefix
Outputs:
  - results/variant_calling/A1.filtered.vcf.gz   (quality-filtered VCF)
  - results/variant_calling/A1.variant_summary.tsv  (per-strain SNV/InDel counts)
"""
import gzip
import subprocess
import sys
from collections import Counter, defaultdict
from pathlib import Path

REPO = Path("/Users/vladimirk/repositories/meta_imgge")
VCF = REPO / "results" / "variant_calling" / "A1.raw.vcf.gz"
OUT = REPO / "results" / "variant_calling"
OUT.mkdir(parents=True, exist_ok=True)

QUAL_THRESHOLD = 20   # Chen: GATK variant-calling error probability < 1% (Phred ~20)
DP_MIN = 1            # minimum read depth


def parse_info(info_str):
    d = {}
    for item in info_str.split(";"):
        if "=" in item:
            k, v = item.split("=", 1)
            d[k] = v
        else:
            d[item] = True
    return d


def parse_sample(fmt_str, sample_str):
    fmt_keys = fmt_str.split(":")
    sample_vals = sample_str.split(":")
    return dict(zip(fmt_keys, sample_vals))


def parse_contig(contig):
    """species|strain|GCF|original_header"""
    parts = contig.split("|", 3)
    if len(parts) >= 3:
        return {
            "species": parts[0].replace("_", " "),
            "strain": parts[1].replace("_", " "),
            "gcf": parts[2],
            "contig": contig,
        }
    return {"species": contig, "strain": "unknown", "gcf": "unknown", "contig": contig}


def is_snv(ref, alt):
    return len(ref) == 1 and len(alt) == 1


def is_indel(ref, alt):
    return len(ref) != len(alt)


# ------------------------------------------------------------------
# Step 1: Read VCF and quality-filter
# ------------------------------------------------------------------
print("=" * 60)
print("STEP 1: Quality-filter VCF")
print("=" * 60)

header_lines = []
raw_records = []
snv_records = []
indel_records = []

# Use bgzip -dc to handle multi-member BGZF properly
# (VCF may lack final EOF block; ignore non-zero exit if data was read)
proc = subprocess.run(
    ["bash", "-c", f"bgzip -dc {VCF} 2>/dev/null"],
    capture_output=True, text=True,
)
if not proc.stdout:
    print(f"ERROR: no data read from VCF: {proc.stderr}")
    sys.exit(1)

for line in proc.stdout.splitlines():
    if not line.strip():
        continue
    if line.startswith("##"):
        header_lines.append(line)
        continue
    if line.startswith("#CHROM"):
        header_lines.append(line)
        continue

    fields = line.split("\t")
    if len(fields) < 10:
        continue
    chrom, pos, ref, alt = fields[0], fields[1], fields[3], fields[4]
    qual = fields[5]
    info = parse_info(fields[7])

    fmt = fields[8]
    sample = parse_sample(fmt, fields[9])

    try:
        q = float(qual) if qual != "." else 0.0
    except ValueError:
        q = 0.0
    try:
        dp = int(sample.get("DP", 0))
    except (ValueError, TypeError):
        dp = 0

    # Quality filter
    if q < QUAL_THRESHOLD or dp < DP_MIN:
        continue

    annot = parse_contig(chrom)
    record = {
        "line": line,
        "chrom": chrom,
        "pos": pos,
        "ref": ref,
        "alt": alt,
        "qual": q,
        "dp": dp,
        "gq": sample.get("GQ", "."),
        "species": annot["species"],
        "strain": annot["strain"],
        "gcf": annot["gcf"],
        "info": info,
    }
    raw_records.append(record)

    if is_snv(ref, alt):
        snv_records.append(record)
    elif is_indel(ref, alt):
        indel_records.append(record)

print(f"Total raw variant records: {len(raw_records)}")
print(f"Passing QUAL>={QUAL_THRESHOLD}, DP>={DP_MIN}: {len(raw_records)}")
print(f"  SNVs: {len(snv_records)}")
print(f"  InDels: {len(indel_records)}")

# ------------------------------------------------------------------
# Write filtered VCF
# ------------------------------------------------------------------
filtered_vcf = OUT / "A1.filtered.vcf.gz"
with gzip.open(filtered_vcf, "wt") as f:
    for h in header_lines:
        f.write(h + "\n")
    for r in raw_records:
        f.write(r["line"] + "\n")
print(f"\nFiltered VCF written: {filtered_vcf}")

# ------------------------------------------------------------------
# Step 2-4: Separate SNVs/InDels, annotate, count per strain
# ------------------------------------------------------------------
print("\n" + "=" * 60)
print("STEP 2-4: Separate SNVs/InDels, annotate, count per strain")
print("=" * 60)

summary_tsv = OUT / "A1.variant_summary.tsv"
with open(summary_tsv, "w") as out:
    out.write("variant_type\tspecies\tstrain\tgcf\tcount\n")

    for vtype, records in [("SNV", snv_records), ("InDel", indel_records)]:
        by_strain = Counter(
            (r["species"], r["strain"], r["gcf"]) for r in records
        )
        for (species, strain, gcf), count in sorted(
            by_strain.items(), key=lambda x: -x[1]
        ):
            out.write(f"{vtype}\t{species}\t{strain}\t{gcf}\t{count}\n")

print(f"Per-strain summary written: {summary_tsv}")

# Print top strains
all_strain_counts = Counter(
    (r["species"], r["strain"], r["gcf"]) for r in raw_records
)
print(f"\nTop 15 strains by total variant count:")
for (species, strain, gcf), count in all_strain_counts.most_common(15):
    snv_c = sum(1 for r in snv_records
                if r["species"] == species and r["strain"] == strain and r["gcf"] == gcf)
    indel_c = sum(1 for r in indel_records
                  if r["species"] == species and r["strain"] == strain and r["gcf"] == gcf)
    print(f"  {species} ({strain}) [{gcf}]: {count} total ({snv_c} SNV, {indel_c} InDel)")

print(f"\nDistinct strains with variants: {len(all_strain_counts)}")
print(f"Distinct species with variants: {len(set(r['species'] for r in raw_records))}")

print("\nDone.")