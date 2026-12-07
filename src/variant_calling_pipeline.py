#!/usr/bin/env python3
"""
===============================================================================
Microbial Genomic Variant Calling Pipeline
Replicates: Chen et al. 2026, Cell Reports Medicine 7, 102516
"Integrative multi-omics reveals microbial genomic variants driving
 altered host-microbe interactions in autism spectrum disorder"

Cluster-ready: single script, all paths are arguments, resumes on re-run.

Pipeline (per paper "Microbial genomic variants detection and annotation"):
  1. Download 42 reference strain genomes from NCBI RefSeq (GCF accessions
     from Data S4 / mmc5.xlsx)
  2. Combine into one multi-strain FASTA
  3. Index with BWA-MEM + SAMtools faidx + Picard CreateSequenceDictionary
  4. BWA-MEM align (paired-end) -> SAMtools sort -> BAM
  5. Picard MarkDuplicates -> dedup BAM
  6. Picard AddOrReplaceReadGroups -> RG BAM  (GATK requires read groups)
  7. GATK HaplotypeCaller (ploidy=1) -> raw VCF
  8. Quality-filter VCF (QUAL>=20, DP>=1) -> filtered VCF
  9. Separate SNVs vs InDels (from REF/ALT lengths)
 10. Annotate by strain/species (contig: species|strain|GCF|header)
 11. Count variants per strain -> summary TSV

Usage (cluster):
  python variant_calling_pipeline.py \\
    --sample A1 \\
    --r1 data/A1_1.fq.gz --r2 data/A1_2.fq.gz \\
    --out results/variant_calling \\
    --refs chen/refs \\
    --mmc5 chen/mmc5.xlsx \\
    --threads 4

Required tools (see INSTALL.md):
  bwa, samtools, picard.jar, gatk-package-*.jar, java (17+), python3 (3.8+)
===============================================================================
"""
import argparse
import datetime
import os
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def run(cmd, check=True):
    """Run a shell command, logging it. Returns CompletedProcess."""
    cmd_str = " ".join(str(c) for c in cmd)
    log(f"RUN: {cmd_str}")
    result = subprocess.run(cmd, capture_output=True, text=True)
    if check and result.returncode != 0:
        log("STDERR:\n" + (result.stderr or "")[-3000:])
        log("STDOUT:\n" + (result.stdout or "")[-1000:])
        sys.exit(1)
    return result


# ---------------------------------------------------------------------------
# Step 0: Parse args
# ---------------------------------------------------------------------------
def parse_args():
    p = argparse.ArgumentParser(
        description="Microbial variant calling pipeline (Chen et al. 2026)"
    )
    p.add_argument("--sample", required=True, help="Sample name (e.g. A1)")
    p.add_argument("--r1", required=True, help="Read 1 FASTQ (.fq.gz/.fastq.gz)")
    p.add_argument("--r2", required=True, help="Read 2 FASTQ (.fq.gz/.fastq.gz)")
    p.add_argument("--out", default="results/variant_calling",
                   help="Output directory (default: results/variant_calling)")
    p.add_argument("--refs", default="chen/refs",
                   help="Reference genome directory (default: chen/refs)")
    p.add_argument("--mmc5", default="chen/mmc5.xlsx",
                   help="Data S4 xlsx with 42 strains + GCF accessions")
    p.add_argument("--threads", type=int, default=4, help="CPU threads")
    p.add_argument("--qual", type=int, default=20,
                   help="Min QUAL (GATK error prob less than 1 percent, approx Phred 20)")
    p.add_argument("--dp", type=int, default=1, help="Min read depth")
    p.add_argument("--ploidy", type=int, default=1, help="GATK ploidy")
    p.add_argument("--skip-download", action="store_true",
                   help="Skip reference download if combined FASTA exists")
    return p.parse_args()


# ---------------------------------------------------------------------------
# Step 1: Get reference strains from mmc5.xlsx
# ---------------------------------------------------------------------------
def get_reference_strains(mmc5):
    import openpyxl
    log(f"Reading reference strains from {mmc5} ...")
    wb = openpyxl.load_workbook(mmc5, data_only=True)
    ws = wb["TableS4"]
    strains = []
    for row in ws.iter_rows(min_row=3, values_only=True):
        taxa_id, species, strain, asm_id, asm_name = row[:5]
        if asm_id is None:
            continue
        # Normalise strain (handle datetime from xlsx)
        if isinstance(strain, datetime.datetime):
            strain = strain.strftime("%Y%m%d")
        strains.append({
            "taxa_id": taxa_id,
            "species": str(species or "unknown"),
            "strain": str(strain or "unknown"),
            "asm_id": asm_id,
            "asm_name": asm_name,
        })
    log(f"Found {len(strains)} reference strains")
    return strains


# ---------------------------------------------------------------------------
# Step 2: NCBI RefSeq URL helpers
# ---------------------------------------------------------------------------
from urllib.parse import quote

def ncbi_fna_url(asm_id, asm_name):
    gcf_base = asm_id.split(".")[0]
    gcf_num = gcf_base.split("_")[1]
    path_parts = [gcf_num[i:i+3] for i in range(0, len(gcf_num), 3)]
    path = "GCF/" + "/".join(path_parts)
    encoded = quote(str(asm_name), safe="")
    return (f"https://ftp.ncbi.nlm.nih.gov/genomes/all/{path}/"
            f"{asm_id}_{encoded}/{asm_id}_{encoded}_genomic.fna.gz")


def ncbi_fna_url_alt(asm_id, asm_name):
    gcf_base = asm_id.split(".")[0]
    gcf_num = gcf_base.split("_")[1]
    path_parts = [gcf_num[i:i+3] for i in range(0, len(gcf_num), 3)]
    path = "GCF/" + "/".join(path_parts)
    encoded = quote(str(asm_name), safe="")
    return (f"https://ftp.ncbi.nlm.nih.gov/genomes/all/{path}/"
            f"{asm_id}_{encoded}_genomic.fna.gz")


# ---------------------------------------------------------------------------
# Step 3: Download genomes
# ---------------------------------------------------------------------------
def download_genomes(strains, refs_dir):
    refs_dir = Path(refs_dir)
    refs_dir.mkdir(parents=True, exist_ok=True)

    log(f"Downloading {len(strains)} reference genomes from NCBI RefSeq ...")
    downloaded = []
    failed = []

    for i, s in enumerate(strains, 1):
        asm_id = s["asm_id"]
        asm_name = s["asm_name"]
        species = s["species"]
        strain = s["strain"]

        out_gz = refs_dir / f"{asm_id}.fna.gz"
        out_fna = refs_dir / f"{asm_id}.fna"
        out_fa = refs_dir / f"{asm_id}.fa"

        if out_fa.exists():
            log(f"  [{i:2d}/{len(strains)}] {species} ({asm_id}): already downloaded")
            downloaded.append(out_fa)
            continue

        urls = [ncbi_fna_url(asm_id, asm_name), ncbi_fna_url_alt(asm_id, asm_name)]
        success = False
        for url in urls:
            try:
                run(["curl", "-sL", "--max-time", "120", "-o", str(out_gz), url],
                    check=False)

                # Validate gzip magic bytes (reject HTML error pages)
                with open(out_gz, "rb") as f:
                    magic = f.read(2)
                if magic != b"\x1f\x8b":
                    out_gz.unlink(missing_ok=True)
                    continue

                run(["gunzip", "-f", str(out_gz)], check=False)

                tmp_fa = refs_dir / f"{asm_id}.tmp.fa"
                with open(out_fna, "r") as fin, open(tmp_fa, "w") as fout:
                    for line in fin:
                        if line.startswith(">"):
                            header = line.strip()[1:]
                            fout.write(
                                f">{species.replace(' ', '_')}|"
                                f"{strain.replace(' ', '_') if strain else 'unknown'}|"
                                f"{asm_id}|{header}\n"
                            )
                        else:
                            fout.write(line)
                os.replace(tmp_fa, out_fa)
                out_fna.unlink(missing_ok=True)
                downloaded.append(out_fa)
                log(f"  [{i:2d}/{len(strains)}] {species} ({asm_id}): OK")
                success = True
                break
            except SystemExit:
                out_gz.unlink(missing_ok=True)
                continue

        if not success:
            log(f"  [{i:2d}/{len(strains)}] {species} ({asm_id}): FAILED")
            failed.append(s)

    log(f"Downloaded {len(downloaded)}/{len(strains)} genomes")
    if failed:
        log(f"Failed: {[f['asm_id'] for f in failed]}")
    return downloaded


# ---------------------------------------------------------------------------
# Step 4: Combine FASTAs
# ---------------------------------------------------------------------------
def combine_fastas(refs_dir, combined_path):
    refs_dir = Path(refs_dir)
    fa_files = sorted(refs_dir.glob("GCF_*.fa"))
    log(f"Combining {len(fa_files)} genomes into {combined_path} ...")
    with open(combined_path, "w") as out:
        for fa in fa_files:
            with open(fa, "r") as fin:
                out.write(fin.read())
    return combined_path


# ---------------------------------------------------------------------------
# Step 5: BWA index + faidx + dict
# ---------------------------------------------------------------------------
def prepare_reference(bwa, samtools, java, picard, combined_fasta):
    combined_fasta = Path(combined_fasta)
    fai = combined_fasta.with_suffix(combined_fasta.suffix + ".fai")
    dict_file = combined_fasta.with_suffix(".dict")

    if not combined_fasta.with_suffix(".bwt").exists():
        log("Indexing reference with BWA-MEM ...")
        run([str(bwa), "index", str(combined_fasta)])
    else:
        log("BWA index exists, skipping.")

    if not fai.exists():
        log("Creating SAMtools faidx ...")
        run([str(samtools), "faidx", str(combined_fasta)])
    else:
        log("FAI exists, skipping.")

    if not dict_file.exists():
        log("Creating Picard sequence dictionary ...")
        run([str(java), "-jar", str(picard), "CreateSequenceDictionary",
             f"R={combined_fasta}", f"O={dict_file}"])
    else:
        log("Sequence dictionary exists, skipping.")


# ---------------------------------------------------------------------------
# Step 6: Per-sample alignment + variant calling
# ---------------------------------------------------------------------------
def process_sample(args, bwa, samtools, java, picard, gatk, combined_fasta):
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    sample = args.sample
    r1 = Path(args.r1).resolve()
    r2 = Path(args.r2).resolve()
    threads = str(args.threads)

    bam = out / f"{sample}.bam"
    dedup_bam = out / f"{sample}.dedup.bam"
    rg_bam = out / f"{sample}.dedup.rg.bam"
    vcf = out / f"{sample}.raw.vcf.gz"
    bwa_log = out / f"{sample}.bwa_mem.log"

    # ---- 6a. BWA-MEM align + SAMtools view+sort ----
    if not bam.exists():
        log(f"[{sample}] BWA-MEM align + SAMtools sort ...")
        unsorted = out / f"{sample}.unsorted.bam"
        p1 = subprocess.Popen(
            [str(bwa), "mem", "-t", threads, str(combined_fasta), str(r1), str(r2)],
            stdout=subprocess.PIPE, stderr=open(bwa_log, "w"))
        p2 = subprocess.Popen(
            [str(samtools), "view", "-b", "-F", "4", "-@", threads,
             "-o", str(unsorted), "-"],
            stdin=p1.stdout, stderr=subprocess.PIPE)
        p1.stdout.close()
        _, p2_err = p2.communicate()
        p1_wait = p1.wait()
        if p2.returncode != 0:
            log(f"samtools view failed: {p2_err.decode()[-1000:]}")
            sys.exit(1)
        if p1_wait not in (0, 141):
            log(f"BWA-MEM failed (exit {p1_wait}); see {bwa_log}")
            sys.exit(1)
        run([str(samtools), "sort", "-@", threads, "-o", str(bam), str(unsorted)])
        unsorted.unlink(missing_ok=True)
        run([str(samtools), "index", str(bam)])
    else:
        log(f"[{sample}] BAM exists, skipping alignment.")

    # ---- 6b. Picard MarkDuplicates ----
    if not dedup_bam.exists():
        log(f"[{sample}] Picard MarkDuplicates ...")
        run([str(java), "-jar", str(picard), "MarkDuplicates",
             f"I={bam}", f"O={dedup_bam}",
             f"M={out / f'{sample}.dup_metrics.txt'}",
             "CREATE_INDEX=true", "VALIDATION_STRINGENCY=SILENT"])
    else:
        log(f"[{sample}] Dedup BAM exists, skipping.")

    # ---- 6c. Picard AddOrReplaceReadGroups ----
    if not rg_bam.exists():
        log(f"[{sample}] Picard AddOrReplaceReadGroups ...")
        run([str(java), "-jar", str(picard), "AddOrReplaceReadGroups",
             f"I={dedup_bam}", f"O={rg_bam}",
             f"RGID={sample}", "RGLB=lib1", "RGPL=illumina",
             f"RGPU=unit1", f"RGSM={sample}",
             "CREATE_INDEX=true", "VALIDATION_STRINGENCY=SILENT"])
    else:
        log(f"[{sample}] RG BAM exists, skipping.")

    # ---- 6d. GATK HaplotypeCaller (ploidy=1) ----
    if not vcf.exists():
        log(f"[{sample}] GATK HaplotypeCaller (ploidy={args.ploidy}) ...")
        run([str(java), "-jar", str(gatk), "HaplotypeCaller",
             "-R", str(combined_fasta),
             "-I", str(rg_bam),
             "-O", str(vcf),
             "-ploidy", str(args.ploidy),
             "--min-base-quality-score", str(args.qual)])
    else:
        log(f"[{sample}] VCF exists, skipping calling.")

    return vcf


# ---------------------------------------------------------------------------
# Step 7: Quality-filter VCF
# ---------------------------------------------------------------------------
def filter_vcf(vcf, out, sample, qual_thresh, dp_min):
    log("Quality-filtering VCF ...")
    proc = subprocess.run(
        ["bash", "-c", f"bgzip -dc {vcf} 2>/dev/null"],
        capture_output=True, text=True)
    if not proc.stdout:
        log("ERROR: no data read from VCF")
        sys.exit(1)

    header_lines = []
    records = []

    for line in proc.stdout.splitlines():
        if not line.strip():
            continue
        if line.startswith("#"):
            header_lines.append(line)
            continue
        fields = line.split("\t")
        if len(fields) < 10:
            continue
        chrom, pos, ref, alt = fields[0], fields[1], fields[3], fields[4]
        qual = fields[5]
        fmt = fields[8]
        sample_vals = fields[9].split(":")
        sample_dict = dict(zip(fmt.split(":"), sample_vals))

        try:
            q = float(qual) if qual != "." else 0.0
        except ValueError:
            q = 0.0
        try:
            dp = int(sample_dict.get("DP", 0))
        except (ValueError, TypeError):
            dp = 0

        if q < qual_thresh or dp < dp_min:
            continue
        records.append(line)

    filtered_vcf = out / f"{sample}.filtered.vcf.gz"
    import gzip
    with gzip.open(filtered_vcf, "wt") as f:
        for h in header_lines:
            f.write(h + "\n")
        for r in records:
            f.write(r + "\n")

    log(f"Filtered VCF: {len(records)} variants -> {filtered_vcf}")
    return filtered_vcf, header_lines, records


# ---------------------------------------------------------------------------
# Step 8: Separate SNV/InDel, annotate, count per strain
# ---------------------------------------------------------------------------
def summarise_variants(header_lines, records, out, sample):
    log("Separating SNVs/InDels and counting per strain ...")

    def parse_info(info_str):
        d = {}
        for item in info_str.split(";"):
            if "=" in item:
                k, v = item.split("=", 1)
                d[k] = v
            else:
                d[item] = True
        return d

    def parse_contig(contig):
        parts = contig.split("|", 3)
        if len(parts) >= 3:
            return {
                "species": parts[0].replace("_", " "),
                "strain": parts[1].replace("_", " "),
                "gcf": parts[2],
            }
        return {"species": contig, "strain": "unknown", "gcf": "unknown"}

    snvs = []
    indels = []

    for line in records:
        fields = line.split("\t")
        ref, alt = fields[3], fields[4]
        annot = parse_contig(fields[0])
        if len(ref) == 1 and len(alt) == 1:
            snvs.append((annot["species"], annot["strain"], annot["gcf"]))
        elif len(ref) != len(alt):
            indels.append((annot["species"], annot["strain"], annot["gcf"]))

    summary_tsv = out / f"{sample}.variant_summary.tsv"
    with open(summary_tsv, "w") as fh:
        fh.write("variant_type\tspecies\tstrain\tgcf\tcount\n")
        for vtype, items in [("SNV", snvs), ("InDel", indels)]:
            by_strain = Counter(items)
            for (species, strain, gcf), count in sorted(
                by_strain.items(), key=lambda x: -x[1]
            ):
                fh.write(f"{vtype}\t{species}\t{strain}\t{gcf}\t{count}\n")

    all_counts = Counter(
        (parse_contig(r.split("\t")[0])["species"],
         parse_contig(r.split("\t")[0])["strain"],
         parse_contig(r.split("\t")[0])["gcf"]) for r in records
    )
    log(f"SNVs: {len(snvs)} | InDels: {len(indels)} | Total: {len(records)}")
    log(f"Distinct strains with variants: {len(all_counts)}")
    log(f"Summary TSV: {summary_tsv}")
    return summary_tsv


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    args = parse_args()
    out = Path(args.out)
    refs = Path(args.refs)
    combined_fasta = refs / "combined_42_strains.fa"
    out.mkdir(parents=True, exist_ok=True)
    refs.mkdir(parents=True, exist_ok=True)

    # Tool paths (adjust if installed elsewhere on your cluster)
    bwa = Path("tools/bwa/bwa")
    samtools = Path("tools/samtools/samtools")
    java = Path("tools/jdk-17.0.13+11/Contents/Home/bin/java")
    picard = Path("tools/picard.jar")
    gatk = Path("tools/gatk/gatk-4.4.0.0/gatk-package-4.4.0.0-local.jar")

    for t in [bwa, samtools, java, picard, gatk]:
        if not t.exists():
            log(f"ERROR: tool not found: {t}")
            sys.exit(1)

    log(f"Pipeline starting for sample: {args.sample}")
    log(f"Reads: {args.r1} + {args.r2}")
    log(f"Output: {out}")
    log(f"Threads: {args.threads}")

    # Step 1-4: References
    if combined_fasta.exists() and args.skip_download:
        log(f"Combined reference exists: {combined_fasta}")
    else:
        if not Path(args.mmc5).exists():
            log(f"ERROR: mmc5.xlsx not found: {args.mmc5}")
            sys.exit(1)
        strains = get_reference_strains(args.mmc5)
        fasta_files = download_genomes(strains, refs)
        combine_fastas(refs, combined_fasta)

    # Step 5: Prepare reference (index, fai, dict)
    prepare_reference(bwa, samtools, java, picard, combined_fasta)

    # Step 6: Align + variant call
    vcf = process_sample(args, bwa, samtools, java, picard, gatk, combined_fasta)

    # Step 7-8: Filter + summarise
    filtered_vcf, header_lines, records = filter_vcf(
        vcf, out, args.sample, args.qual, args.dp)
    summarise_variants(header_lines, records, out, args.sample)

    log("")
    log("=" * 60)
    log(f"PIPELINE COMPLETE for sample: {args.sample}")
    log("=" * 60)
    log(f"Reference FASTA: {combined_fasta}")
    log(f"Filtered VCF: {filtered_vcf}")
    log(f"Variant summary: {out / f'{args.sample}.variant_summary.tsv'}")
    log(f"All outputs in: {out}")


if __name__ == "__main__":
    main()