#!/usr/bin/env python3
"""Multi-omics harmonization pipeline (autism vs. matched controls).

Builds three sample-aligned matrices from heterogeneous inputs in ``data/``:

    * data/metagenomics.tsv   samples x taxa        (Bracken relative abundance)
    * data/metabolomics.tsv   samples x pathways    (HUMAnN pathabundance)
    * data/clinical.tsv       samples x variables   (SPSS clinical records)

The canonical sample identifier is the *Novogen* ID (e.g. ``A1`` autism,
``K1`` control) used in the metagenomic and metabolomic files. Clinical records
are keyed by a separate "Šifra" code and are linked to Novogen IDs through the
mapping workbook ``Sifrarnik_kakice.xlsx``.

All three deliverables share the *same* set of sample IDs in the *same* order
(the order in which samples appear in ``merged_bracken.tsv``), as required for
downstream multi-omics analysis.

Design decisions (see CLAUDE.md / PLAN.md and the interactive choices made
during development):

  * Metabolomics matrix  -> HUMAnN ``pathabundance`` files, community-level
    (unstratified) features only. The folder is named "metabolomics_raw_data"
    but in fact contains HUMAnN functional profiles; pathabundance is the most
    metabolism-relevant, manageably sized representation.
  * Clinical duplicates  -> 6 clinical codes occur twice with conflicting
    values. We KEEP THE FIRST occurrence of each and report every dropped row
    in detail (logs + PDF report).

A full PDF report with visualizations is written to ``data/harmonization_report.pdf``.
"""

from __future__ import annotations

import logging
import os
import re
import sys
from dataclasses import dataclass, field

import matplotlib

matplotlib.use("Agg")  # headless / file output only
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyreadstat
from matplotlib.backends.backend_pdf import PdfPages

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import mm_common as C   # constants only; no import-time side effects

# --------------------------------------------------------------------------- #
# Paths & configuration
# --------------------------------------------------------------------------- #
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
DATA = os.path.join(ROOT, "data")

BRACKEN_TSV = os.path.join(DATA, "merged_bracken.tsv")
CLINICAL_FILE = os.path.join(DATA, "Baza pacijenata i kontrola - IMZ 06.12.2026.tsv")
MAPPING_XLSX = os.path.join(DATA, "Sifrarnik_kakice.xlsx")
METAB_DIR = os.path.join(DATA, "metabolomics_raw_data")

OUT_METAGENOMICS = os.path.join(DATA, "metagenomics.tsv")
OUT_METABOLOMICS = os.path.join(DATA, "metabolomics.tsv")
OUT_CLINICAL = os.path.join(DATA, "clinical.tsv")
OUT_CLINICAL_FULL = os.path.join(DATA, "clinical_full.tsv")  # raw SPSS -> TSV
OUT_REPORT_PDF = os.path.join(DATA, "harmonization_report.pdf")

BRACKEN_NUM_SUFFIX = ".bracken_num"     # integer read counts — the abundance source
                                        # (.bracken_frac is rounded to 5 dp upstream; unused)
CLINICAL_ID_COL = "Šifra"   # clinical code column in the IMZ database export
CLINICAL_NA = ["#NULL!"]    # the export writes SPSS system-missing as this literal
METAB_FILE_KIND = "pathabundance"  # which HUMAnN file type feeds metabolomics

# --------------------------------------------------------------------------- #
# Logging
# --------------------------------------------------------------------------- #
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-7s | %(message)s",
    datefmt="%H:%M:%S",
    stream=sys.stdout,
)
log = logging.getLogger("harmonization")


# --------------------------------------------------------------------------- #
# Provenance: a record of every harmonization decision, for logs + PDF report
# --------------------------------------------------------------------------- #
@dataclass
class Provenance:
    """Accumulates counts and notes so the PDF report can be fully data-driven."""

    n_bracken: int = 0
    n_metabolomics: int = 0
    n_clinical_rows: int = 0
    n_clinical_unique: int = 0
    n_mapping_rows: int = 0
    n_novogen_with_clinical: int = 0
    n_final: int = 0

    n_taxa: int = 0
    n_pathways: int = 0
    n_clinical_vars: int = 0

    n_autism: int = 0
    n_control: int = 0

    # samples present in omics but lacking usable clinical data
    dropped_no_clinical: list = field(default_factory=list)
    # conflicting duplicate clinical codes (kept first, dropped the rest)
    clinical_dup_notes: list = field(default_factory=list)
    # clinical codes that could not be linked to any Novogen ID
    unmapped_clinical_codes: list = field(default_factory=list)


PROV = Provenance()

# Novogen ID -> workbook covariate fallback {uzrast (age), pol (sex)}; filled by load_mapping().
MAP_AUX: dict[str, dict] = {}


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def normalize_code(value) -> str | None:
    """Normalize a clinical sample code to a canonical ``ka<n>`` / ``kk<n>`` form.

    Handles the inconsistencies observed between ``clinical.sav`` and the mapping
    workbook: a ``2024-`` year prefix, inconsistent zero-padding (``ka2`` vs
    ``ka02``), stray whitespace/case, and trailing free-text notes such as
    ``"2024-kk203 - zamena za kk93"`` (only the leading code is used).

    Returns ``None`` when no ``ka``/``kk`` code can be extracted.
    """
    if value is None:
        return None
    text = str(value).strip().lower()
    # allow an optional separator (space/hyphen) between the ka/kk prefix and the
    # number, e.g. "2024-KK-231" == "2024-kk231"
    m = re.search(r"(ka|kk)[\s\-]*0*(\d+)", text)
    if not m:
        return None
    return f"{m.group(1)}{int(m.group(2))}"


def novogen_group(novogen_id: str) -> str:
    """Autism ('A...') vs control ('K...') from the Novogen ID prefix."""
    return "autism" if novogen_id.upper().startswith("A") else "control"


# --------------------------------------------------------------------------- #
# Step 1 — Metagenomics (Bracken)
# --------------------------------------------------------------------------- #
def load_metagenomics() -> pd.DataFrame:
    """Parse ``merged_bracken.tsv`` into a samples x taxa relative-abundance matrix.

    Relative abundance is computed from the ``*.bracken_num`` READ COUNTS
    (count / sample total), NOT from the ``*.bracken_frac`` columns.

    Why: Bracken writes ``bracken_frac`` rounded to 5 decimal places. At the
    ~2e7 classified reads per sample seen here, 1e-05 is about 200 reads, so
    every taxon below ~100 reads is written as 0.0 — 268 taxa in sample A1
    alone have a non-zero count but a frac of exactly zero. Those false zeros
    propagated into the prevalence filter, observed richness, the CLR
    pseudocount, methanogen carriage, and the group-exclusive-taxa analysis,
    where "absent from this group" really meant "under the rounding floor".
    The counts have no such floor (min non-zero = 10 reads).

    The ``.bracken_num`` suffix is stripped to recover the Novogen sample ID.
    The original column order is preserved and later used as the canonical
    sample order for all deliverables.
    """
    log.info("[metagenomics] reading %s", os.path.relpath(BRACKEN_TSV, ROOT))
    df = pd.read_csv(BRACKEN_TSV, sep="\t", low_memory=False)

    num_cols = [c for c in df.columns if c.endswith(BRACKEN_NUM_SUFFIX)]
    sample_ids = [c[: -len(BRACKEN_NUM_SUFFIX)] for c in num_cols]
    log.info("[metagenomics] %d taxa x %d samples", len(df), len(num_cols))

    # taxa names index -> select count columns -> transpose to samples x taxa
    mat = df.set_index("name")[num_cols].T
    mat.index = sample_ids
    mat.index.name = "sample_id"
    mat = mat.astype(float)

    # Drop host / non-microbial reference entries BEFORE closing to relative
    # abundance, so they are absent from the composition, the depth covariate and
    # every downstream model (see mm_common.NON_MICROBIAL_TAXA).
    mat, dropped = C.drop_non_microbial(mat)
    if dropped:
        log.info("[metagenomics] dropped %d non-microbial taxa: %s", len(dropped), dropped)

    # counts -> relative abundance, at full float precision
    depth = mat.sum(axis=1)
    mat = mat.div(depth, axis=0)
    log.info("[metagenomics] relative abundance from bracken_num; depth median "
             "%.3g reads (min %.3g, max %.3g); min non-zero abundance %.3e",
             depth.median(), depth.min(), depth.max(),
             mat.to_numpy()[mat.to_numpy() > 0].min())

    PROV.n_bracken = mat.shape[0]
    PROV.n_taxa = mat.shape[1]
    return mat


# --------------------------------------------------------------------------- #
# Step 2 — Clinical (SPSS .sav -> TSV) + mapping to Novogen IDs
# --------------------------------------------------------------------------- #
# --------------------------------------------------------------------------- #
# Questionnaire scoring
# --------------------------------------------------------------------------- #
# The IMZ database ships RAW ITEMS; the previous export shipped only the derived
# subscale scores. Neither ships both, so the key below was recovered from the
# subjects present in both exports and then VERIFIED against them: every score
# here reproduces the previously distributed value EXACTLY on every subject with
# complete items (SSDS 74/74, SDQ 83-92 of 83-92, GIRBI 56-84 of 56-84). Each
# score is a plain unweighted sum; the SDQ items are stored already reversed, so
# no item is reverse-coded here.
#
# GIRBI_Total is deliberately absent: it is NOT the sum of the seven factors
# (r=0.97 but never exactly equal), so it cannot be reproduced from items.
SCORE_KEY: dict[str, list[str]] = {
    "SSDS_Social_Motivation":
        [f"ssds_{i}" for i in (2, 3, 5, 6, 8, 10, 12, 14, 17, 18, 19, 21, 37, 46)],
    "SSDS_Social_Affiliation":
        [f"ssds_{i}" for i in (1, 4, 7, 9, 11, 13, 15, 52)],
    "SSDS_Expressive_Social_Communication":
        [f"ssds_{i}" for i in (24, 25, 38, 40, 41, 42, 57)],
    "SSDS_Social_Recognition":
        [f"ssds_{i}" for i in (16, 27, 28, 29, 30, 31, 51)],
    "SSDS_Unusual_Approach":
        [f"ssds_{i}" for i in (22, 26, 39, 48)],

    "SDQ_Emotional_Difficulties": [f"sdq_{i}" for i in (3, 8, 13, 16, 24)],
    "SDQ_Conduct_Difficulties":   [f"sdq_{i}" for i in (5, 7, 12, 18, 22)],
    "SDQ_Hyperactivity":          [f"sdq_{i}" for i in (2, 10, 15, 21, 25)],
    "SDQ_Peer_Difficulties":      [f"sdq_{i}" for i in (6, 11, 14, 19, 23)],
    "SDQ_Prosocial_Scale":        [f"sdq_{i}" for i in (1, 4, 9, 17, 20)],
    "SDQ_Parent_reported_impact": [f"sdq_{i}" for i in (28, 29, 30, 31, 32)],

    "GIRBI_Bowel_Movement_Pain_Factor_1": [
        "smirivanje_nakon_nuzde", "aktivnije_nakon_nuzde", "zatvor_tri_meseca",
        "bol_pri_stolici"],
    "GIRBI_Aggressive_Disruptive_At_Mealtimes_Factor_2": [
        "proliv_tri_meseca", "ponasanja_8", "obroci_6", "obroci_9", "obroci_7", "obroci_8"],
    "GIRBI_Particular_With_Food_Factor_3": [
        "obroci_11", "obroci_12", "obroci_13", "obroci_14", "obroci_15", "obroci_16"],
    "GIRBI_Abdominal_Pain_Upset_Stomach_Factor_4": [
        "bol_u_trbuhu_tri_meseca", "mucnina_tri_meseca", "nadimanje_tri_meseca",
        "nadutost_tri_meseca", "proliv_tri_meseca", "smenjivanje_tri_meseca",
        "ponasanja_11", "ponasanja_12"],
    "GIRBI_Refuses_Food_Factor_5": [
        "obroci_1", "obroci_2", "obroci_3", "obroci_4", "obroci_6"],
    "GIRBI_Constipation_Encopresis_Factor_6": [
        "zatvor_tri_meseca", "smenjivanje_tri_meseca", "inkontinencija_tri_meseca",
        "zadrzavanje_tri_meseca", "stiskanje_nogu_pri_nagonu", "prljanje_vesa"],
    "GIRBI_Motor_Other_Behaviors_Factor_7": [
        "ponasanja_2", "ponasanja_3", "ponasanja_5", "ponasanja_6", "ponasanja_7"],
}
# Composites of the SDQ subscales, scored after the subscales themselves.
SDQ_COMPOSITES: dict[str, list[str]] = {
    "SDQ_Total_Difficulties": ["SDQ_Emotional_Difficulties", "SDQ_Conduct_Difficulties",
                               "SDQ_Hyperactivity", "SDQ_Peer_Difficulties"],
    "SDQ_Internalising_Difficulties": ["SDQ_Emotional_Difficulties", "SDQ_Peer_Difficulties"],
    "SDQ_Externalising_Difficulties": ["SDQ_Conduct_Difficulties", "SDQ_Hyperactivity"],
}
# Headers in the export carry their own coding legend; strip it to a usable name.
# `dojenje_*` and the two parental-age columns are GROUP CODES in this database,
# not months/years as the earlier export had them, so the names say so.
CLINICAL_RENAME = {
    "dete_probiotik; ne-1, 2 - da": "dete_probiotik",
    "NADIR_NONVERBALTOTALB": "ADIR_NONVERBALTOTALB",   # typo in the export
}
# Codes that mean "I don't know", not a value. From the SPSS codebook of
# clinical.sav, which labels these variables {1: Ne, 2: Da, 3: "Nisam siguran/na"};
# the questionnaire items that share the codebook were already recoded to 0/1 in
# this export, which is why only the diagnosis block is listed. Treating 3 as an
# ordered third level would rank "not sure" above "yes", and the long-standing
# ">1 means yes" convention counted it AS yes: 12 of the 36 ADHD "cases" in the
# autism arm were parents who said they were not sure.
UNSURE_AS_MISSING = [
    "gi_poremecaj", "epilepsija", "intel_ometenost", "adhd", "poremecaj_senz_obrade",
    "anksiozni_poremecaji", "okp", "tikovi_turet", "depresija", "bap",
    "poremecaj_spavanja", "autoimunski_poremecaj", "alergije_astma", "drugo",
]
UNSURE_CODE = "3"
# "da, ali ne zna koliko" in the breastfeeding-duration question: a yes with an
# unknown duration, so it cannot sit at the top of a 1-6 duration scale.
UNKNOWN_DURATION = ("dojenje_trajanje_grupa", "7")

CLINICAL_RENAME_PREFIX = {
    "dojenje_koliko_dugo_meseci;": "dojenje_trajanje_grupa",
    "majka_starost_porodjaj": "majka_starost_porodjaj_grupa",
    "otac_starost_rodjenje": "otac_starost_rodjenje_grupa",
}


def score_questionnaires(df: pd.DataFrame) -> pd.DataFrame:
    """Add the derived SSDS/SDQ/GIRBI scores, computed from the raw items.

    A score is NaN unless every one of its items is present: a partial sum is
    not the same quantity and would silently understate the score.
    """
    added = []
    for name, items in SCORE_KEY.items():
        have = [c for c in items if c in df.columns]
        if len(have) < len(items):
            log.warning("[clinical] %s: %d of %d items missing, score not computed",
                        name, len(items) - len(have), len(items))
            continue
        df[name] = df[have].apply(pd.to_numeric, errors="coerce").sum(axis=1, min_count=len(have))
        added.append(name)
    for name, parts in SDQ_COMPOSITES.items():
        if all(p in df.columns for p in parts):
            df[name] = df[parts].sum(axis=1, min_count=len(parts))
            added.append(name)
    log.info("[clinical] scored %d questionnaire scales from raw items", len(added))
    for name in added:
        log.info("[clinical]   %-52s n=%d", name, int(df[name].notna().sum()))
    return df


def convert_clinical() -> pd.DataFrame:
    """Read the IMZ clinical database, write it to TSV, and attach a join key.

    The database is a tab-separated export with SPSS system-missing written as
    the literal ``#NULL!``. It carries RAW questionnaire items rather than the
    derived subscale scores, so the scores are recomputed here (see SCORE_KEY).

    Returns the full clinical table with an extra ``_code_norm`` column.
    """
    log.info("[clinical] reading clinical file %s", os.path.relpath(CLINICAL_FILE, ROOT))
    df = pd.read_csv(CLINICAL_FILE, sep="\t", dtype=str, na_values=CLINICAL_NA)
    df = df.drop(columns=[c for c in ("v2", "v3") if c in df.columns])  # empty spare columns

    ren = dict(CLINICAL_RENAME)
    for col in df.columns:
        for pref, clean in CLINICAL_RENAME_PREFIX.items():
            if col.startswith(pref):
                ren[col] = clean
    df = df.rename(columns=ren)
    # Section-header columns ("SSDS", "SDQ", "ASD_GIRBI", "Klinicke_procene") are
    # empty in every row; they label a block rather than hold a value.
    empty = [c for c in df.columns if c != CLINICAL_ID_COL and df[c].notna().sum() == 0]
    if empty:
        log.info("[clinical] dropping %d all-empty columns: %s", len(empty), empty)
        df = df.drop(columns=empty)

    # "Not sure" is a missing answer, not a value. Only applied where the column
    # still uses the 1/2/3 coding, so a future export that recodes to 0/1 is left
    # alone rather than silently losing its highest level.
    for col in UNSURE_AS_MISSING:
        if col not in df.columns:
            continue
        obs = set(df[col].dropna().unique())
        if not obs <= {"1", "2", "3", "1.0", "2.0", "3.0"}:
            log.warning("[clinical] %s has values %s, not the 1/2/3 coding; "
                        "'not sure' recoding skipped", col, sorted(obs)[:6])
            continue
        n = int((df[col] == UNSURE_CODE).sum())
        if n:
            df.loc[df[col] == UNSURE_CODE, col] = pd.NA
            log.info("[clinical] %s: %d 'Nisam siguran/na' answer(s) set to missing", col, n)
    dcol, dcode = UNKNOWN_DURATION
    if dcol in df.columns:
        n = int((df[dcol] == dcode).sum())
        if n:
            df.loc[df[dcol] == dcode, dcol] = pd.NA
            log.info("[clinical] %s: %d 'breastfed, duration unknown' answer(s) set to missing",
                     dcol, n)

    df = score_questionnaires(df)
    df["_code_norm"] = df[CLINICAL_ID_COL].map(normalize_code)
    bad = df.loc[df["_code_norm"].isna(), CLINICAL_ID_COL].tolist()
    if bad:
        log.warning("[clinical] %d code(s) could not be parsed to a ka/kk form and are "
                    "UNMAPPED: %s", len(bad), bad)
        PROV.unmapped_clinical_codes.extend(bad)

    df.to_csv(OUT_CLINICAL_FULL, sep="\t", index=False)
    log.info(
        "[clinical] %d rows x %d variables -> %s",
        df.shape[0],
        df.shape[1] - 1,  # exclude the helper column from the variable count
        os.path.relpath(OUT_CLINICAL_FULL, ROOT),
    )

    PROV.n_clinical_rows = df.shape[0]
    PROV.n_clinical_unique = df["_code_norm"].nunique(dropna=True)
    return df


def dedup_clinical(df: pd.DataFrame) -> pd.DataFrame:
    """Resolve duplicate clinical codes by keeping the FIRST occurrence.

    The duplicates conflict substantially (some differ in hundreds of columns),
    so they cannot be safely merged. Every dropped row is reported in detail.
    """
    dup_mask = df["_code_norm"].duplicated(keep=False) & df["_code_norm"].notna()
    if dup_mask.any():
        log.warning(
            "[clinical] %d rows share a duplicated code; keeping first of each:",
            int(dup_mask.sum()),
        )
        for code, grp in df[dup_mask].groupby("_code_norm"):
            # number of columns that actually differ across the duplicate rows
            differing = int((grp.drop(columns=["_code_norm"]).nunique(dropna=False) > 1).sum())
            note = (
                f"{code}: {len(grp)} rows (orig Šifra={list(grp[CLINICAL_ID_COL])}), "
                f"{differing} columns differ -> kept first, dropped {len(grp) - 1}"
            )
            log.warning("[clinical]   %s", note)
            PROV.clinical_dup_notes.append(note)

    deduped = df.drop_duplicates(subset="_code_norm", keep="first")
    return deduped


def load_mapping() -> dict[str, str]:
    """Build a Novogen-ID -> normalized-clinical-code dictionary from the workbook.

    The workbook has two sheets (``ASD`` and ``Kontrole``). We keep only rows with
    a valid Novogen ID (``A``/``K`` followed by digits) and a parseable clinical
    code.
    """
    log.info("[mapping] reading %s", os.path.relpath(MAPPING_XLSX, ROOT))
    sheets = pd.read_excel(MAPPING_XLSX, sheet_name=None)

    mapping: dict[str, str] = {}
    n_rows = 0
    pol_col = "Pol (1 - muški. 2 - ženski)"
    for sheet_name, sheet in sheets.items():
        for _, row in sheet.iterrows():
            n_rows += 1
            novogen = str(row["Novogen"]).strip()
            if not re.fullmatch(r"[AK]\d+", novogen, flags=re.IGNORECASE):
                continue  # skip blank / malformed Novogen IDs
            nov = novogen.upper()
            # workbook Uzrast (age) + Pol (sex) — fallback covariate source.
            # Uzrast may carry a note (e.g. "7 umesto 8" = "7 instead of 8"); take
            # the first integer.
            uz_m = re.search(r"\d+", str(row.get("Uzrast")))
            MAP_AUX[nov] = {
                "uzrast": float(uz_m.group()) if uz_m else float("nan"),
                "pol": pd.to_numeric(row.get(pol_col), errors="coerce"),
            }
            code = normalize_code(row["Sifra uzorka (klinicki podaci)"])
            if code is None:
                continue
            mapping[nov] = code

    PROV.n_mapping_rows = n_rows
    log.info("[mapping] %d usable Novogen->clinical links (+%d with workbook Uzrast/Pol)",
             len(mapping), len(MAP_AUX))
    return mapping


# --------------------------------------------------------------------------- #
# Step 3 — Metabolomics (HUMAnN pathabundance)
# --------------------------------------------------------------------------- #
def _read_pathabundance(path: str) -> pd.Series:
    """Read one HUMAnN pathabundance file -> community-level pathway Series.

    Keeps only *unstratified* features (those without a ``|g__...`` species
    suffix), i.e. the per-pathway community totals.
    """
    s = pd.read_csv(path, sep="\t", header=0, names=["feature", "abundance"])
    s = s[~s["feature"].str.contains(r"\|", regex=True)]  # drop stratified rows
    return pd.Series(s["abundance"].values, index=s["feature"].values, dtype=float)


def load_metabolomics() -> pd.DataFrame:
    """Assemble a samples x pathways matrix from all pathabundance files.

    Features absent in a given sample are filled with 0 (HUMAnN omits zero rows).
    """
    files = sorted(
        f for f in os.listdir(METAB_DIR) if f.endswith(f"_{METAB_FILE_KIND}.tsv")
    )
    log.info("[metabolomics] reading %d %s files", len(files), METAB_FILE_KIND)

    per_sample: dict[str, pd.Series] = {}
    for fname in files:
        sample_id = fname.split("_kneaddata")[0]
        per_sample[sample_id] = _read_pathabundance(os.path.join(METAB_DIR, fname))

    # outer-join all samples on the feature axis, then orient samples x pathways
    mat = pd.DataFrame(per_sample).T
    mat = mat.fillna(0.0)
    mat.index.name = "sample_id"
    mat = mat.sort_index(axis=1)

    PROV.n_metabolomics = mat.shape[0]
    PROV.n_pathways = mat.shape[1]
    log.info("[metabolomics] %d samples x %d pathways", *mat.shape)
    return mat


# --------------------------------------------------------------------------- #
# Step 4 — Harmonization
# --------------------------------------------------------------------------- #
def harmonize(
    meta_g: pd.DataFrame,
    meta_b: pd.DataFrame,
    clinical: pd.DataFrame,
    mapping: dict[str, str],
):
    """Build the harmonized cohort as the full metagenomics∩metabolomics sample
    set (these share identical IDs), with clinical data left-joined as an overlay.

    The canonical order is the Bracken column order (``meta_g.index``), filtered
    to samples also present in metabolomics — i.e. the complete omics cohort.
    Clinical records are attached where a Novogen→Šifra→clinical link exists;
    samples without a clinical record are KEPT (group is known from the ID) with
    clinical fields left as NaN. This maximises the omics cohort so group-level
    analyses (diversity, PERMANOVA, MOFA, DIABLO, SNF) use all samples;
    covariate-adjusted models naturally use only complete-covariate cases.
    """
    clinical_by_code = clinical.drop_duplicates("_code_norm").set_index("_code_norm")
    available_codes = set(clinical_by_code.index)
    novogen_with_clinical = {nov for nov, code in mapping.items() if code in available_codes}
    PROV.n_novogen_with_clinical = len(novogen_with_clinical)

    metab_set = set(meta_b.index)
    common = [nov for nov in meta_g.index if nov in metab_set]  # full omics cohort
    no_clin = [nov for nov in common if nov not in novogen_with_clinical]
    PROV.dropped_no_clinical = no_clin
    PROV.n_final = len(common)
    log.info("[harmonize] omics cohort: %d samples (metagenomics∩metabolomics); "
             "%d have clinical data, %d lack it (kept, clinical=NaN)",
             len(common), len(common) - len(no_clin), len(no_clin))

    # ----- align the three matrices to `common`, in identical order -----
    mg = meta_g.loc[common]
    mb = meta_b.loc[common]

    # clinical overlay: one row per omics sample; NaN when no clinical record
    clin_cols = [c for c in clinical.columns if c != "_code_norm"]
    rows = []
    for nov in common:
        code = mapping.get(nov)
        if code is not None and code in available_codes:
            rows.append(clinical_by_code.loc[code, clin_cols])
        else:
            rows.append(pd.Series(index=clin_cols, dtype=object))
    clin_rows = pd.DataFrame(rows)
    clin_rows.index = common
    clin_rows.insert(0, "group", [novogen_group(n) for n in common])
    clin_rows.index.name = "sample_id"

    # ----- backfill age and sex from the Sifrarnik workbook -----
    # Uzrast (age at collection) and Pol (sex) are recorded in the mapping
    # workbook, which is an independent source, and are used ONLY where the
    # clinical record leaves them blank. This is not imputation: the value is
    # read from a register, not estimated from other subjects. Both are model
    # covariates everywhere, so a sample without them drops out of every
    # adjusted analysis.
    age_col = "Godine" if "Godine" in clin_rows else "godina_rodjenja_deteta"
    direct_age = age_col == "Godine"
    ag = pd.to_numeric(clin_rows[age_col], errors="coerce") \
        if age_col in clin_rows else pd.Series(index=common, dtype=float)
    sx = pd.to_numeric(clin_rows["pol_deteta_ispitanika"], errors="coerce") \
        if "pol_deteta_ispitanika" in clin_rows else pd.Series(index=common, dtype=float)
    n_age_bf = n_sex_bf = 0
    for nov in common:
        aux = MAP_AUX.get(nov, {})
        if pd.isna(ag.get(nov)) and pd.notna(aux.get("uzrast")):
            # The clinical table is held as strings end to end (every consumer
            # calls pd.to_numeric), so backfilled values are written as strings.
            val = float(aux["uzrast"]) if direct_age else 2024 - float(aux["uzrast"])
            clin_rows.loc[nov, age_col] = f"{val:g}"
            n_age_bf += 1
        if pd.isna(sx.get(nov)) and pd.notna(aux.get("pol")):
            clin_rows.loc[nov, "pol_deteta_ispitanika"] = f"{float(aux['pol']):g}"
            log.info("[harmonize] %s: sex missing in the clinical record, taken from the "
                     "workbook Pol (=%g)", nov, float(aux["pol"]))
            n_sex_bf += 1
    clin_rows["age_from_workbook"] = [pd.isna(ag.get(n)) and pd.notna(MAP_AUX.get(n, {}).get("uzrast"))
                                      for n in common]
    log.info("[harmonize] backfilled age from workbook Uzrast for %d samples, sex from Pol for %d",
             n_age_bf, n_sex_bf)

    PROV.n_clinical_vars = clin_rows.shape[1]
    PROV.n_autism = sum(1 for n in common if novogen_group(n) == "autism")
    PROV.n_control = len(common) - PROV.n_autism

    return common, mg, mb, clin_rows


def validate(common, mg, mb, clin):
    """Hard guarantees: identical sample sets AND identical ordering everywhere."""
    log.info("[validate] checking sample alignment across all three matrices")
    assert list(mg.index) == common, "metagenomics order mismatch"
    assert list(mb.index) == common, "metabolomics order mismatch"
    assert list(clin.index) == common, "clinical order mismatch"
    assert len(set(common)) == len(common), "duplicate sample IDs in final set"
    log.info("[validate] OK — %d samples, identically ordered", len(common))


# --------------------------------------------------------------------------- #
# Step 5 — PDF report
# --------------------------------------------------------------------------- #
def _text_page(pdf: PdfPages, title: str, lines: list[str]):
    """Render a plain text page into the PDF."""
    fig = plt.figure(figsize=(8.27, 11.69))  # A4 portrait
    fig.text(0.07, 0.95, title, fontsize=24, fontweight="bold", va="top")
    body = "\n".join(lines)
    fig.text(0.07, 0.89, body, fontsize=13.5, va="top", family="monospace", wrap=True)
    pdf.savefig(fig)
    plt.close(fig)


def build_report(common, mg, mb, clin):
    """Write a multi-page PDF documenting every harmonization step + visuals."""
    log.info("[report] writing %s", os.path.relpath(OUT_REPORT_PDF, ROOT))
    with PdfPages(OUT_REPORT_PDF) as pdf:
        # ---- Page 1: title + provenance summary --------------------------- #
        _text_page(
            pdf,
            "Multi-omics Harmonization Report",
            [
                "Autism vs. matched controls — sample-aligned multi-omics datasets",
                "=" * 64,
                "",
                "INPUT INVENTORY",
                f"  Metagenomic samples (Bracken)      : {PROV.n_bracken}",
                f"  Metabolomic samples (HUMAnN path.) : {PROV.n_metabolomics}",
                f"  Clinical rows (SPSS .sav)          : {PROV.n_clinical_rows}",
                f"    unique clinical codes            : {PROV.n_clinical_unique}",
                f"  Mapping workbook rows              : {PROV.n_mapping_rows}",
                "",
                "HARMONIZATION FUNNEL",
                f"  Novogen IDs linkable to clinical   : {PROV.n_novogen_with_clinical}",
                f"  FINAL common, aligned samples      : {PROV.n_final}",
                f"    autism                           : {PROV.n_autism}",
                f"    control                          : {PROV.n_control}",
                "",
                "DELIVERABLE DIMENSIONS (samples x features)",
                f"  metagenomics.tsv : {mg.shape[0]} x {mg.shape[1]} taxa (rel. abundance)",
                f"  metabolomics.tsv : {mb.shape[0]} x {mb.shape[1]} pathways (HUMAnN pathabundance, unstratified)",
                f"  clinical.tsv     : {clin.shape[0]} x {clin.shape[1]} variables",
                "",
                "KEY DECISIONS",
                "  * Metabolomics = HUMAnN pathabundance, community-level features.",
                "  * Clinical duplicates: kept FIRST occurrence (see dedicated page).",
                "  * Sample order = order of appearance in merged_bracken.tsv.",
                "  * Join key: clinical Šifra -> normalized ka/kk code -> Novogen ID.",
            ],
        )

        # ---- Page 2: harmonization funnel + group composition ------------- #
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.69, 6))
        stages = ["Bracken", "Metabolomics", "Linkable\nclinical", "Final\naligned"]
        vals = [
            PROV.n_bracken,
            PROV.n_metabolomics,
            PROV.n_novogen_with_clinical,
            PROV.n_final,
        ]
        ax1.bar(stages, vals, color="#4C72B0")
        for i, v in enumerate(vals):
            ax1.text(i, v + 1, str(v), ha="center", fontsize=15)
        ax1.set_title("Sample counts through harmonization")
        ax1.set_ylabel("samples")

        ax2.bar(
            ["autism", "control"],
            [PROV.n_autism, PROV.n_control],
            color=["#C44E52", "#55A868"],
        )
        for i, v in enumerate([PROV.n_autism, PROV.n_control]):
            ax2.text(i, v + 0.5, str(v), ha="center", fontsize=15)
        ax2.set_title("Final cohort composition")
        ax2.set_ylabel("samples")
        fig.tight_layout()
        pdf.savefig(fig)
        plt.close(fig)

        # ---- Page 3: metagenomics overview -------------------------------- #
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.69, 6))
        # mean relative abundance of top 15 taxa
        top = mg.mean(axis=0).sort_values(ascending=False).head(15)[::-1]
        ax1.barh(range(len(top)), top.values, color="#4C72B0")
        ax1.set_yticks(range(len(top)))
        ax1.set_yticklabels([t[:40] for t in top.index], fontsize=10.5)
        ax1.set_title("Top 15 taxa by mean relative abundance")
        ax1.set_xlabel("mean relative abundance (from bracken_num)")

        # richness: number of detected taxa per sample
        richness = (mg > 0).sum(axis=1)
        ax2.hist(richness, bins=25, color="#8172B3")
        ax2.set_title("Taxa richness per sample")
        ax2.set_xlabel("number of detected taxa")
        ax2.set_ylabel("samples")
        fig.tight_layout()
        pdf.savefig(fig)
        plt.close(fig)

        # ---- Page 4: metabolomics overview -------------------------------- #
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.69, 6))
        pw_present = (mb > 0).sum(axis=1)
        ax1.hist(pw_present, bins=25, color="#CCB974")
        ax1.set_title("Pathways detected per sample")
        ax1.set_xlabel("number of non-zero pathways")
        ax1.set_ylabel("samples")

        # overall sparsity
        sparsity = float((mb == 0).mean().mean())
        prevalence = (mb > 0).mean(axis=0).sort_values(ascending=False)
        ax2.plot(range(len(prevalence)), prevalence.values, color="#CCB974")
        ax2.set_title(f"Pathway prevalence (matrix sparsity={sparsity:.1%})")
        ax2.set_xlabel("pathway rank")
        ax2.set_ylabel("fraction of samples with pathway")
        fig.tight_layout()
        pdf.savefig(fig)
        plt.close(fig)

        # ---- Page 5: clinical duplicate handling + missingness ------------ #
        miss = clin.isna().mean(axis=0).sort_values(ascending=False)
        fig, ax = plt.subplots(figsize=(11.69, 6))
        ax.hist(miss.values, bins=30, color="#C44E52")
        ax.set_title("Clinical variable missingness distribution")
        ax.set_xlabel("fraction missing")
        ax.set_ylabel("number of variables")
        fig.tight_layout()
        pdf.savefig(fig)
        plt.close(fig)

        dup_lines = ["Duplicate clinical codes (kept FIRST, dropped the rest):", ""]
        dup_lines += PROV.clinical_dup_notes or ["  (none)"]
        dup_lines += [
            "",
            "Samples in omics but WITHOUT usable clinical data (excluded):",
            "  " + (", ".join(PROV.dropped_no_clinical) or "(none)"),
        ]
        _text_page(pdf, "Clinical data quality & decisions", dup_lines)

    log.info("[report] done")


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main():
    log.info("=== multi-omics harmonization pipeline ===")

    # Load / convert each modality
    meta_g = load_metagenomics()
    clinical_full = convert_clinical()
    clinical = dedup_clinical(clinical_full)
    mapping = load_mapping()
    meta_b = load_metabolomics()

    # Harmonize to a common, identically-ordered sample set
    common, mg, mb, clin = harmonize(meta_g, meta_b, clinical, mapping)
    validate(common, mg, mb, clin)

    # Write deliverables
    mg.to_csv(OUT_METAGENOMICS, sep="\t")
    mb.to_csv(OUT_METABOLOMICS, sep="\t")
    clin.to_csv(OUT_CLINICAL, sep="\t")
    log.info("[write] %s", os.path.relpath(OUT_METAGENOMICS, ROOT))
    log.info("[write] %s", os.path.relpath(OUT_METABOLOMICS, ROOT))
    log.info("[write] %s", os.path.relpath(OUT_CLINICAL, ROOT))

    # Report
    build_report(common, mg, mb, clin)

    log.info(
        "=== done: %d harmonized samples (%d autism / %d control) ===",
        PROV.n_final,
        PROV.n_autism,
        PROV.n_control,
    )


if __name__ == "__main__":
    main()
