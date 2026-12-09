"""Shared utilities for the multi-omics analysis pipeline (PLAN_MM.md).

Centralizes paths, file logging, data loading, clinical variable selection,
and the CLR transform so every stage uses identical conventions.
"""
from __future__ import annotations

import logging
import os
import re

import numpy as np
import pandas as pd

# --------------------------------------------------------------------------- #
# Visual identity (PLAN_MM.md §6 color scheme) + Nature-style figure defaults
# --------------------------------------------------------------------------- #
# Four colours carry meaning across BOTH reports, and nothing else may use them:
#   red    = up / enriched in autism          blue  = down / enriched in control
#   lavender = autism sample                  green = control sample
# Direction and group are deliberately different hues: a figure that encodes a
# group must not be mistaken for one that encodes a direction, which is what the
# old blue/orange group palette did against the blue/red significance palette.
GROUP_COLORS = {"autism": "#c2a5cf", "control": "#a6dba0"}      # lavender / light green
CAT_PALETTE = ["#3287be", "#f0b4dc", "#b9e187", "#ff7d55"]       # categorical palette
SIG_UP = "#d7191c"     # upregulated / enriched in autism
SIG_DOWN = "#2c7bb6"   # downregulated / enriched in control
SIG_NS = "#B0B0B0"     # not significant


def _ramp(name, colors):
    from matplotlib.colors import LinearSegmentedColormap
    return LinearSegmentedColormap.from_list(name, colors)


def _shade(hexc, f):
    """Scale a hex colour toward black (f<1) for the dark end of a ramp."""
    import matplotlib.colors as mcolors
    return tuple(c * f for c in mcolors.to_rgb(hexc))


# Heatmaps are built from the same four colours, so a shade means the same thing
# everywhere: DIVERGING for anything signed (z-scores, correlations, model
# coefficients), SEQ for unsigned magnitude, and GROUP_CMAPS where a cell belongs
# to one diagnostic group and its intensity carries a value.
DIVERGING = _ramp("mm_diverging", [SIG_DOWN, "#f7f7f7", SIG_UP])
SEQ = _ramp("mm_seq", ["#ffffff", "#f6b3b4", SIG_UP, _shade(SIG_UP, 0.45)])
GROUP_CMAPS = {g: _ramp("mm_" + g, ["#ffffff", c, _shade(c, 0.42)])
               for g, c in GROUP_COLORS.items()}


def set_style():
    """Apply a clean Nature-journal-like matplotlib style."""
    import matplotlib as mpl
    mpl.rcParams.update({
        # 300 dpi and larger type throughout: these PNGs are embedded as rasters
        # in the PDF reports, so the figure dpi IS the print quality of the report.
        "figure.dpi": 300, "savefig.dpi": 300, "savefig.bbox": "tight",
        "font.size": 13, "font.family": "sans-serif",
        "axes.titlesize": 14, "axes.titleweight": "bold", "axes.labelsize": 13,
        "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 1.0,
        "xtick.labelsize": 12, "ytick.labelsize": 12,
        "legend.frameon": False, "legend.fontsize": 11,
        "figure.titlesize": 15,
    })


def sig_color(coef, q, alpha=0.05):
    """Color a feature by significance and effect direction (autism − control)."""
    if q >= alpha or not np.isfinite(q):
        return SIG_NS
    return SIG_UP if coef > 0 else SIG_DOWN

# --------------------------------------------------------------------------- #
# Paths
# --------------------------------------------------------------------------- #
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
DATA = os.path.join(ROOT, "data")
RESULTS = os.path.join(ROOT, "results")

METAGENOMICS_TSV = os.path.join(DATA, "metagenomics.tsv")
METABOLOMICS_TSV = os.path.join(DATA, "metabolomics.tsv")
CLINICAL_TSV = os.path.join(DATA, "clinical.tsv")

PRE = os.path.join(RESULTS, "preprocessed")
LOGS = os.path.join(RESULTS, "logs")

# Reference year for deriving age from birth year (sample-collection year; see PLAN_MM.md §0).
AGE_REFERENCE_YEAR = 2024
AGE_COL = "Godine"                           # age in years, recorded directly (current database)
BIRTH_YEAR_COL = "godina_rodjenja_deteta"    # legacy: age = AGE_REFERENCE_YEAR - birth year
SEX_COL = "pol_deteta_ispitanika"

# Clinical questionnaire variable blocks (1-based positions in clinical.sav; PLAN_MM.md §0).
# Raw item blocks are EXCLUDED; only the calculated summary scores are kept.
SSDS_ITEMS = (138, 208)   # excluded
SDQ_ITEMS = (209, 241)    # excluded
GIRBI_ITEMS = (242, 353)  # kept (many items not captured by factor scores)

SSDS_SCORES = [
    "SSDS_Social_Motivation", "SSDS_Social_Affiliation",
    "SSDS_Expressive_Social_Communication", "SSDS_Social_Recognition",
    "SSDS_Unusual_Approach",
]
SDQ_SCORES = [
    "SDQ_Emotional_Difficulties", "SDQ_Conduct_Difficulties", "SDQ_Hyperactivity",
    "SDQ_Peer_Difficulties", "SDQ_Prosocial_Scale", "SDQ_Total_Difficulties",
    "SDQ_Internalising_Difficulties", "SDQ_Externalising_Difficulties",
    "SDQ_Parent_reported_impact",
]
GIRBI_FACTORS = [
    "GIRBI_Bowel_Movement_Pain_Factor_1", "GIRBI_Aggressive_Disruptive_At_Mealtimes_Factor_2",
    "GIRBI_Particular_With_Food_Factor_3", "GIRBI_Abdominal_Pain_Upset_Stomach_Factor_4",
    "GIRBI_Refuses_Food_Factor_5", "GIRBI_Constipation_Encopresis_Factor_6",
    "GIRBI_Motor_Other_Behaviors_Factor_7",
    # GIRBI_Total is NOT included: it is not the sum of the seven factors
    # (r=0.97 but never exactly equal), so it cannot be reproduced from the
    # item-level database, and it had only n=34 in the previous export anyway.
]
# Clean continuous summary scores used as the clinical INTEGRATION block (PLAN_MM.md §5).
CLINICAL_SCORE_BLOCK = SSDS_SCORES + SDQ_SCORES + GIRBI_FACTORS

# The current database ships raw questionnaire items as named columns rather
# than at fixed positions. Psychometric items are dropped from the univariate
# testing family because their information is already in the derived scores
# above, and 113 extra correlated tests would only dilute the FDR correction.
# The 14 GI symptom items are NOT matched here: they are directly interpretable
# symptoms (abdominal pain, diarrhoea, constipation) in a gut study, they are
# new in this database, and 14 extra tests is a price worth paying for them.
ITEM_COL_RE = re.compile(r"(ssds|sdq|obroci|ponasanja)_\d+")


# --------------------------------------------------------------------------- #
# Logging — console + per-stage file (success criterion: logs saved to file)
# --------------------------------------------------------------------------- #
def get_logger(stage: str) -> logging.Logger:
    os.makedirs(LOGS, exist_ok=True)
    logger = logging.getLogger(stage)
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    fmt = logging.Formatter("%(asctime)s | %(name)s | %(levelname)-7s | %(message)s", "%H:%M:%S")
    sh = logging.StreamHandler()
    sh.setFormatter(fmt)
    fh = logging.FileHandler(os.path.join(LOGS, f"{stage}.log"), mode="w")
    fh.setFormatter(fmt)
    logger.addHandler(sh)
    logger.addHandler(fh)
    return logger


def ensure_dirs(*paths: str) -> None:
    for p in paths:
        os.makedirs(p, exist_ok=True)


# --------------------------------------------------------------------------- #
# Data loading
# --------------------------------------------------------------------------- #
def load_harmonized():
    """Load the three harmonized matrices (samples as rows, identical order)."""
    mg = pd.read_csv(METAGENOMICS_TSV, sep="\t", index_col=0)
    mb = pd.read_csv(METABOLOMICS_TSV, sep="\t", index_col=0)
    cl = pd.read_csv(CLINICAL_TSV, sep="\t", index_col=0)
    assert list(mg.index) == list(mb.index) == list(cl.index), "harmonized order mismatch"
    return mg, mb, cl


def derive_age(clinical: pd.DataFrame) -> pd.Series:
    """Age in years (blanks/unparseable -> NaN).

    The current clinical database records age directly (`Godine`); the earlier
    one recorded only the birth year, from which age was derived. Prefer the
    recorded age and fall back to the subtraction, so both layouts work.
    """
    if AGE_COL in clinical.columns:
        return pd.to_numeric(clinical[AGE_COL], errors="coerce").rename("age")
    by = pd.to_numeric(clinical[BIRTH_YEAR_COL], errors="coerce")
    return (AGE_REFERENCE_YEAR - by).rename("age")


def get_group(clinical: pd.DataFrame) -> pd.Series:
    return clinical["group"].astype(str).rename("group")


def get_sex(clinical: pd.DataFrame) -> pd.Series:
    """Sex as a clean categorical (1=male, 2=female -> 'M'/'F'); other -> NaN."""
    s = pd.to_numeric(clinical[SEX_COL], errors="coerce")
    return s.map({1: "M", 2: "F"}).rename("sex")


# --------------------------------------------------------------------------- #
# Transforms
# --------------------------------------------------------------------------- #
def pretty_pathway(name: str) -> str:
    """MetaCyc feature -> physiological name: 'PWY-6349: CDP-archaeol biosynthesis'
    -> 'CDP-archaeol biosynthesis'. Leaves non-pathway names unchanged."""
    s = str(name)
    return s.split(": ", 1)[1].strip() if ": " in s else s


def clr_transform(df: pd.DataFrame, pseudo: str = "multiplicative") -> pd.DataFrame:
    """Centered log-ratio transform of a samples x features compositional matrix.

    Uses a multiplicative replacement pseudocount (half the smallest non-zero
    value per matrix) to handle zeros, then CLR = log(x) - mean(log(x)) per row.
    """
    X = df.to_numpy(dtype=float)
    nz_min = X[X > 0].min()
    X = np.where(X == 0, nz_min / 2.0, X)
    X = X / X.sum(axis=1, keepdims=True)          # re-close to relative abundance
    logX = np.log(X)
    clr = logX - logX.mean(axis=1, keepdims=True)
    return pd.DataFrame(clr, index=df.index, columns=df.columns)


# Developmental age strata (PLAN_MM.md; gut microbiome matures with age).
AGE_GROUP_BINS = [0, 8, 13, 200]
AGE_GROUP_LABELS = ["0-7", "8-12", "13+"]


def age_group(age) -> pd.Categorical:
    """Bin age into 3 developmental strata: 0-7, 8-12, 13+ (right-open)."""
    return pd.cut(pd.to_numeric(age, errors="coerce"), bins=AGE_GROUP_BINS,
                  labels=AGE_GROUP_LABELS, right=False)


def interaction_lm(features: pd.DataFrame, cov: pd.DataFrame):
    """Per-feature test for a group x age-group interaction (effect modification).

    Compares a full model (feature ~ group + sex + age_group + group:age_group)
    against the reduced model (no interaction) by F-test; BH-FDR on the
    interaction p-value. A significant q means the ASD effect differs by age band.
    """
    import statsmodels.api as sm
    from statsmodels.stats.multitest import multipletests

    d = build_design(cov)
    d = d.assign(ag=age_group(cov["age"]).astype(object))
    d = d.dropna(subset=["group01", "sex01", "ag"])
    dum = pd.get_dummies(d["ag"], prefix="ag", drop_first=True).astype(float)
    base = pd.concat([d[["group01", "sex01"]], dum], axis=1)
    inter = pd.DataFrame({f"gx_{c}": d["group01"].values * dum[c].values
                          for c in dum.columns}, index=d.index)
    Xr = sm.add_constant(base)
    Xf = sm.add_constant(pd.concat([base, inter], axis=1))

    rows = {}
    for feat in features.columns:
        y = pd.to_numeric(features.loc[d.index, feat], errors="coerce")
        ok = y.notna()
        if ok.sum() < 20 or y[ok].nunique() < 3:
            continue
        try:
            rf = sm.OLS(y[ok], Xf.loc[ok]).fit()
            rr = sm.OLS(y[ok], Xr.loc[ok]).fit()
            fval, pval, _ = rf.compare_f_test(rr)
        except Exception:
            continue
        rows[feat] = {"F_interaction": fval, "p_interaction": pval}
    out = pd.DataFrame(rows).T
    if not out.empty:
        out["q_interaction"] = multipletests(out["p_interaction"], method="fdr_bh")[1]
        out = out.sort_values("q_interaction")
    return out


def build_design(cov: pd.DataFrame) -> pd.DataFrame:
    """Numeric design matrix from covariates: group01 (autism=1), age, sex01 (M=1)."""
    d = pd.DataFrame(index=cov.index)
    d["group01"] = (cov["group"].astype(str) == "autism").astype(float)
    d["age"] = pd.to_numeric(cov["age"], errors="coerce")
    d["sex01"] = cov["sex"].map({"M": 1.0, "F": 0.0})
    if "log_depth" in cov.columns:
        d["log_depth"] = pd.to_numeric(cov["log_depth"], errors="coerce")
    return d


def differential_lm(features: pd.DataFrame, cov: pd.DataFrame,
                    adjust=("age", "sex01", "log_depth")):
    """Per-feature OLS: feature ~ group01 + age + sex01, BH-FDR on the group term.

    Used for both metagenomics (CLR) and functional pathways (CLR).

    `adjust` includes log_depth (log10 total classified reads) when the column is
    present: the CLR transform removes the compositional constraint but not the
    fact that deeper samples detect more taxa. DESeq2 (size factors) and
    ANCOM-BC2 (sampling-fraction estimation) model depth internally, so it is
    deliberately NOT added to their designs — that would double-correct.
    Returns a DataFrame indexed by feature with group coefficient, p, q, and
    per-group means; features/samples with insufficient data are skipped.
    """
    import statsmodels.api as sm
    from statsmodels.stats.multitest import multipletests

    d = build_design(cov)
    terms = ["group01"] + [a for a in adjust if a in d.columns]
    keep = d[terms].dropna().index
    d = d.loc[keep]
    X = sm.add_constant(d[terms])
    grp = d["group01"].astype(bool)

    rows = {}
    for feat in features.columns:
        y = pd.to_numeric(features.loc[keep, feat], errors="coerce")
        ok = y.notna()
        if ok.sum() < 10 or y[ok].nunique() < 3:
            continue
        try:
            res = sm.OLS(y[ok], X.loc[ok]).fit()
        except Exception:
            continue
        rows[feat] = {
            "coef_group": res.params.get("group01", np.nan),
            "pval": res.pvalues.get("group01", np.nan),
            "mean_autism": y[ok & grp].mean(),
            "mean_control": y[ok & ~grp].mean(),
            "n": int(ok.sum()),
        }
    out = pd.DataFrame(rows).T
    if out.empty:
        return out
    out["qval"] = multipletests(out["pval"], method="fdr_bh")[1]
    return out.sort_values("qval")


def classify_clinical_columns(clinical: pd.DataFrame):
    """Split clinical variables into continuous / categorical / dropped (free-text).

    Rules (PLAN_MM.md §0/§3): keep only numeric or low-cardinality categorical
    variables; exclude raw SSDS (138-208) and SDQ (209-241) item blocks, the ID
    column, the raw birth-year (replaced by derived age), and free-text columns.
    Returns (continuous_cols, categorical_cols, dropped_reasons).
    """
    cols = list(clinical.columns)
    # Raw SSDS/SDQ item exclusion is positional and tuned to the FULL 470-col
    # SPSS layout. The reduced/curated export already omits raw items, so only
    # apply the positional exclusion when the full layout is present.
    if len(cols) >= 454:
        excluded_positions = set(range(SSDS_ITEMS[0] - 1, SSDS_ITEMS[1])) | \
            set(range(SDQ_ITEMS[0] - 1, SDQ_ITEMS[1]))
    else:
        excluded_positions = set()

    continuous, categorical, dropped = [], [], {}
    for i, c in enumerate(cols):
        if c in ("group", "sex", "age", "_code_norm", "Šifra", "v1", "v2", "v3",
                 BIRTH_YEAR_COL, AGE_COL):
            continue
        if i in excluded_positions or ITEM_COL_RE.fullmatch(c):
            dropped[c] = "raw questionnaire item (the derived score is kept instead)"
            continue
        col = clinical[c]
        num = pd.to_numeric(col, errors="coerce")
        n_nonnull = col.notna().sum()
        if n_nonnull == 0:
            dropped[c] = "all missing"
            continue
        # numeric if most non-null values parse as numbers
        if num.notna().sum() >= 0.8 * n_nonnull:
            nuniq = num.dropna().nunique()
            if nuniq <= 1:
                dropped[c] = "constant"
            elif nuniq <= 6:
                categorical.append(c)
            else:
                continuous.append(c)
        else:
            # string column: keep only if low-cardinality (true categorical)
            nuniq = col.dropna().astype(str).str.strip().nunique()
            if nuniq <= 6:
                categorical.append(c)
            else:
                dropped[c] = f"free-text / high-cardinality string ({nuniq} levels)"
    return continuous, categorical, dropped


# --------------------------------------------------------------------------- #
# Taxon provenance flags — contaminants (*) and oral taxa (**)
# --------------------------------------------------------------------------- #
# Environmental / extraction-kit genera. Bradyrhizobium is among the most
# frequently reported reagent contaminants (Salter et al. 2014, BMC Biol), and
# in this dataset it has the contaminant profile almost exactly: 47 congeneric
# species, 2.3e-4 total mean relative abundance, 99% prevalence. There are no
# blank/negative controls in this study, so these taxa cannot be distinguished
# from genuine low-abundance gut members here -- hence a flag, not a filter.
# Non-microbial entries in the Bracken/Kraken2 reference that are not members of
# the gut community and must not sit in a compositional table: host reads, and
# host-genome-derived sequences in the database. They are dropped at
# harmonization so they never enter the relative-abundance matrix, the
# sequencing-depth covariate, the CLR denominator or any FDR family.
# Homo sapiens carried 9,566 reads across 120 of 198 samples (0.000% of all
# classified reads) yet passed the taxon filter and was called differentially
# abundant by DESeq2 (padj=0.024, "up in autism") -- host DNA reported as a gut
# species. Its abundance tracks host-DNA carryover and inversely tracks microbial
# biomass, which is a technical axis, not biology.
NON_MICROBIAL_TAXA = {"Homo sapiens"}


def drop_non_microbial(df, axis="columns"):
    """Remove NON_MICROBIAL_TAXA from a taxa-labelled axis; returns (df, dropped)."""
    labels = df.columns if axis == "columns" else df.index
    hit = [t for t in labels if t in NON_MICROBIAL_TAXA]
    return (df.drop(columns=hit) if axis == "columns" else df.drop(index=hit)), hit


# ---------------------------------------------------------------------------- #
# Reagent / environmental contaminant genera
#
# SOURCE: Salter SJ, Cox MJ, Turek EM, Calus ST, Cookson WO, Moffatt MF, Turner P,
# Parkhill J, Loman NJ, Walker AW. "Reagent and laboratory contamination can
# critically impact sequence-based microbiome analyses." BMC Biology 2014;12:87.
# doi:10.1186/s12915-014-0087-z -- Table 1, "List of contaminant genera detected
# in sequenced negative 'blank' controls": 92 genera recovered from blank
# controls processed alongside human samples at three laboratories over four
# years. Transcribed verbatim below.
SALTER_TABLE1_GENERA = {
    # Alphaproteobacteria
    "afipia", "aquabacterium", "asticcacaulis", "aurantimonas", "beijerinckia",
    "bosea", "bradyrhizobium", "brevundimonas", "caulobacter", "craurococcus",
    "devosia", "hoeflea", "mesorhizobium", "methylobacterium", "novosphingobium",
    "ochrobactrum", "paracoccus", "pedomicrobium", "phyllobacterium", "rhizobium",
    "roseomonas", "sphingobium", "sphingomonas", "sphingopyxis",
    # Betaproteobacteria
    "acidovorax", "azoarcus", "azospira", "burkholderia", "comamonas",
    "cupriavidus", "curvibacter", "delftia", "duganella", "herbaspirillum",
    "janthinobacterium", "kingella", "leptothrix", "limnobacter", "massilia",
    "methylophilus", "methyloversatilis", "oxalobacter", "pelomonas",
    "polaromonas", "ralstonia", "schlegelella", "sulfuritalea", "undibacterium",
    "variovorax",
    # Gammaproteobacteria
    "acinetobacter", "enhydrobacter", "enterobacter", "escherichia", "nevskia",
    "pseudomonas", "pseudoxanthomonas", "psychrobacter", "stenotrophomonas",
    "xanthomonas",
    # Actinobacteria
    "aeromicrobium", "arthrobacter", "beutenbergia", "brevibacterium",
    "corynebacterium", "curtobacterium", "dietzia", "geodermatophilus",
    "janibacter", "kocuria", "microbacterium", "micrococcus", "microlunatus",
    "patulibacter", "propionibacterium", "rhodococcus", "tsukamurella",
    # Firmicutes
    "abiotrophia", "bacillus", "brevibacillus", "brochothrix", "facklamia",
    "paenibacillus", "streptococcus",
    # Bacteroidetes
    "chryseobacterium", "dyadobacter", "flavobacterium", "hydrotalea",
    "niastella", "olivibacter", "pedobacter", "wautersiella",
    # Deinococcus-Thermus
    "deinococcus",
}

# Salter's table lists genera RECOVERED FROM BLANKS, which is not the same as
# genera that are always contaminants. Several are bona fide members of the human
# gut, oral or skin microbiota and are abundant in stool for real reasons; a
# blanket removal of Table 1 would delete 126 taxa from the tested set here,
# including 85 Streptococcus species and 10 of the 17 species in this study's
# oral-translocation signature. Those genera are therefore RETAINED and still
# analysed; their presence on Salter's list is a caveat to state, not grounds for
# deletion.
GUT_RESIDENT_EXCEPTIONS = {
    "streptococcus",      # oral/gut commensal; the oral-signature genus here
    "abiotrophia",        # oral commensal (A. defectiva), oral signature
    "escherichia", "enterobacter",   # core Enterobacteriaceae gut residents
    "oxalobacter",        # O. formigenes, an established gut specialist
    "kingella",           # oral/upper respiratory
    "corynebacterium", "propionibacterium", "facklamia",  # skin/mucosal
    "bacillus", "acinetobacter", "pseudomonas",           # gut/clinical, ambiguous
}

# Environmental soil/water genera with no established human gut niche. These are
# removed before differential analysis (mm_preprocess): their abundance here
# tracks extraction-kit batch rather than the gut community.
# Terribium and Telluria are NOT in Salter Table 1; they were flagged in this
# project as environmental Oxalobacteraceae/Actinobacteria and are kept in the
# removal set for that reason, which is recorded here rather than implied.
LOCAL_ENVIRONMENTAL_GENERA = {"terribium", "telluria"}
REAGENT_GENERA = (SALTER_TABLE1_GENERA - GUT_RESIDENT_EXCEPTIONS) | LOCAL_ENVIRONMENTAL_GENERA

# Limnospira (ex-Arthrospira, "spirulina") was previously flagged here. It is NOT
# in Salter Table 1 and is a plausible DIETARY exposure rather than a reagent
# contaminant, so it is no longer removed or flagged as one.

# Kept as the name the figures use for the "*" provenance mark.
CONTAMINANT_GENERA = REAGENT_GENERA

# Oral / upper-respiratory species. These move together, so their joint
# enrichment in stool is ONE observation -- an oralisation-of-the-gut pattern --
# not seventeen independent gut findings, and it is more parsimonious than
# reading the overlap with pathogen databases as a pathogen enrichment.
ORAL_SPECIES = {
    "streptococcus mutans", "streptococcus gordonii", "streptococcus parasanguinis",
    "streptococcus cristatus", "streptococcus oralis", "streptococcus intermedius",
    "streptococcus dentalis", "streptococcus lactarius", "streptococcus lingualis",
    "rothia mucilaginosa", "rothia dentocariosa", "gemella morbillorum",
    "granulicatella adiacens", "abiotrophia defectiva", "haemophilus parainfluenzae",
    "lachnoanaerobaculum gingivalis", "selenomonas sputigena",
}

CONTAMINANT_MARK = "*"
ORAL_MARK = "**"
FLAG_LEGEND = (f"{CONTAMINANT_MARK} environmental/kit-contaminant genus (no blanks "
               f"sequenced, so unverifiable here); {ORAL_MARK} oral/upper-respiratory taxon")


def taxon_genus(name) -> str:
    """Lower-case genus of a taxon label; 'Candidatus X y' -> 'x'."""
    w = str(name).replace("[", "").replace("]", "").split()
    if not w:
        return ""
    return (w[1] if w[0].lower() == "candidatus" and len(w) > 1 else w[0]).lower()


def norm_taxon(name) -> str:
    """Normalise a species name for matching: strip brackets, collapse
    separators, drop a 'Candidatus ' prefix, lowercase."""
    import re
    n = re.sub(r"[\[\]]", "", str(name)).strip().lower()
    n = re.sub(r"[._]+", " ", n)
    n = re.sub(r"\s+", " ", n).strip()
    return n[11:] if n.startswith("candidatus ") else n


def taxon_flag(name) -> str:
    """Return the provenance marker(s) for a taxon: '', '*', '**' or '*/**'."""
    n = norm_taxon(name)
    flags = []
    if n.split(" ")[0] in CONTAMINANT_GENERA:
        flags.append(CONTAMINANT_MARK)
    if " ".join(n.split(" ")[:2]) in ORAL_SPECIES:
        flags.append(ORAL_MARK)
    return "/".join(flags)


def mark_taxon(name, sep=" ") -> str:
    """Taxon name with its provenance marker appended, e.g.
    'Bradyrhizobium elkanii *' / 'Streptococcus mutans **'."""
    f = taxon_flag(name)
    return f"{name}{sep}{f}" if f else str(name)


# --------------------------------------------------------------------------- #
# Literature annotation for the taxa called by two or more differential methods
#
# Compiled 2026-12 from targeted searches of each species name. THE HEADLINE
# RESULT OF THAT SEARCH IS NEGATIVE: none of these 14 has a published
# species-level association with autism. The ASD microbiome literature operates
# at genus level at best, and where a genus-level claim exists it is either
# contradictory (Flavonifractor) or points the OPPOSITE way to what is seen here
# (Prevotella). Nothing below should be read as independent support; it is
# provenance and plausible function, so each hit can be judged on what the
# organism actually is.
#
# `group` collects taxa by shared function; `note` is 2-3 sentences; `lit` is
# what the literature does and does not say about ASD.
TAXA_ANNOTATION = [
    ("Oral taxa", "Prevotella denticola",
     "Oral species of the Prevotella oral clade, routinely recovered from dental plaque and "
     "periodontal pockets. Detected in 44% of autism vs 29% of control samples here.",
     "No species-level ASD report. Genus-level studies describe Prevotella as REDUCED in autism, "
     "but those concern gut-resident Prevotella/Segatella, not oral species, so they neither "
     "support nor contradict this."),
    ("Oral taxa", "Prevotella dentalis",
     "Oral species described from dental and endodontic infections. 31% vs 20% prevalence here.",
     "No species-level ASD report."),
    ("Oral taxa", "Prevotella sp. oral taxon 475",
     "'Oral taxon' is a Human Oral Microbiome Database designation: a species characterised only "
     "from the oral cavity and not formally named. 25% vs 7% prevalence here.",
     "No ASD report; the organism has essentially no literature beyond its HOMD entry."),
    ("Oral taxa", "Prevotella sp. E15-22",
     "Unclassified Prevotella isolate. The name does not place it in the oral or the gut clade, "
     "so its provenance is unresolved. 16% vs 3% prevalence - the largest prevalence ratio in "
     "this set.",
     "No ASD report."),
    ("Butyrate / SCFA producers", "Eubacterium callanderi",
     "Methanol-dependent acetogen: strain KIST612 converts methanol to acetate and butyrate via "
     "the Wood-Ljungdahl pathway and reverse beta-oxidation. Studied mainly as a biotechnology "
     "chassis for butyrate production rather than as a gut resident.",
     "No ASD report, and no strong evidence it is a normal gut coloniser."),
    ("Butyrate / SCFA producers", "Flintibacter sp. KGMB00164",
     "Oscillospiraceae genus named after Harry Flint for his work on gut butyrate producers; the "
     "defining trait of the genus is butyrate production (type species F. butyricus, 2016).",
     "No ASD report at species or genus level."),
    ("Butyrate / SCFA producers", "Pseudoflavonifractor gallinarum",
     "Oscillospiraceae, the sister genus to Flavonifractor, formed when Bacteroides capillosus "
     "was reclassified. Presumed butyrate producer by family placement.",
     "No Pseudoflavonifractor ASD report. Flavonifractor genus reports exist but contradict each "
     "other, raised in some ASD cohorts and lowered in others, so the genus gives no direction."),
    ("Butyrate / SCFA producers", "Leptogranulimonas caecicola",
     "Atopobiaceae, described in 2022 from the caecum of a diabetic mouse. Strictly anaerobic; "
     "ferments to lactate, formate, butyrate and hydrogen.",
     "No ASD report; described too recently and known only from mouse gut."),
    ("Hydrogen / methane axis", "Methanobrevibacter sp. YE315",
     "Archaeal methanogen and one of the five strains that define methanogen carriage in this "
     "study (Figs 6, 6b). 25% vs 9% prevalence. It is one of the two strains the previous "
     "mean-abundance filter wrongly excluded.",
     "Not an independent finding: it is part of the carriage signal already reported here, and "
     "should be counted once, not twice."),
    ("Plant-polysaccharide degraders", "Clostridium manihotivorum",
     "Described in 2020 from soil at a cassava-pulp landfill. Its genome encodes amylolytic, "
     "hemicellulolytic, cellulolytic and pectinolytic enzymes, i.e. a plant-fibre degrader of "
     "environmental origin.",
     "No ASD report. Environmental/dietary provenance makes exposure a plausible alternative to "
     "gut colonisation."),
    ("Plant-polysaccharide degraders", "Clostridium sp. DL-VIII",
     "Unclassified Clostridium isolate with no species description, so nothing can be said about "
     "its function beyond the genus.",
     "No ASD report. Clostridium is the most frequently implicated genus in the ASD literature, "
     "but that is a genus of enormous breadth and says nothing about this isolate."),
    ("Environmental / food-associated", "Reyranella sp.",
     "Alphaproteobacterial genus of SOIL AND FRESHWATER; the type species was recovered from "
     "river water by amoeba co-culture, and named species come from forest soil, agricultural "
     "soil, freshwater and bamboo litter. There is no established human gut niche.",
     "No ASD report. TREAT WITH CAUTION: this is the same character of organism as the reagent "
     "genera removed in Figure S1c. It is not on Salter's list, so it survived that filter, but "
     "an environmental alphaproteobacterium in stool is more likely contamination or exposure "
     "than a gut member."),
    ("Environmental / food-associated", "Haloimpatiens sp. FM7315",
     "Clostridiaceae genus described in 2016 from paper-mill wastewater. A later species of the "
     "genus was isolated from infant stool, so gut residence is possible but not established for "
     "this isolate.",
     "No ASD report."),
    ("Environmental / food-associated", "Enterococcus saigonensis",
     "Described in 2016 from retail chicken meat and liver in Vietnam, and vancomycin-resistant. "
     "A food-associated enterococcus rather than a characterised gut commensal.",
     "No ASD report. Detection may reflect diet; Enterococcus as a genus has no consistent ASD "
     "direction."),
]
