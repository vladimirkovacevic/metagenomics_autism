# Expert review — `data/metagenomics_report.pdf` and `data/multiomics_report.pdf`

Reviewed: both PDFs in full, plus `src/`, `results/`, and the input tables.
Every numeric claim below was recomputed from the files in this repo.

A note before the criticism: these reports are unusually self-critical for this
field. The beta-dispersion caveat on PERMANOVA, the circularity warnings on SNF
cluster labelling and WGCNA-space clustering, the diagnosis that the HUMAnN
block carries no independent signal, and the epilepsy threshold-instability
paragraph in Fig 11 are all correct and all things most papers get wrong. The
problems below are real, but they sit on top of a careful piece of work.

---

## A. Blocking — fix before anything else is quoted

### A1. The taxon table is rounded to 5 decimal places. Every presence/absence result is an artifact of that.

`data/metagenomics.tsv` holds relative abundances quantized to 1e-5:

- minimum non-zero value = `1e-05`; 22,472 cells sit at exactly `1e-05`, 8,788 at `2e-05`
- row sums are 0.99948–0.99988, not 1.0 — the missing 0.03% is the rounded-away tail
- 87.2% of the full 198 × 3205 matrix is zero; 33.7% of the filtered 507-taxon matrix is zero

Median sequencing depth is 2.0×10⁷ classified reads. So `1e-05` ≈ 200 reads, and
**everything below ~100 reads was written as 0.0**. The zeros in this matrix are a
file-format detection threshold, not biological absence.

What this invalidates or distorts:

| Analysis | How it breaks |
|---|---|
| Fig 5, group-exclusive rare taxa | "never seen in the other group" means "below ~100 reads". The whole figure, the 436 vs 315 counts and the binomial p=1.2e-5 are measuring rounding. |
| Prevalence filter (≥2.5%) | Is a "prevalence above 100 reads" filter. |
| Observed richness (Fig 1a, 2a, 8a) | Counts taxa above ~100 reads, and depth varies 2.7-fold across samples. |
| Methanogen carriage (Fig 6) | Defined as `rel > 0`, i.e. ≥ ~200 reads (see A5 — the finding survives, the definition should still change). |
| CLR pseudocount | Set to (global min non-zero)/2 = 5e-6, which is the rounding threshold itself. |

**The integer Bracken counts already exist and are already being read.**
`mm_preprocess.py:70-76` pulls `*.bracken_num` out of `data/merged_bracken.tsv`
for DESeq2. Derive the relative-abundance matrix from those counts instead of
from the rounded TSV, and re-run everything downstream.

---

### A2. ANCOM-BC2: 80 of the 88 "significant" taxa fail ANCOM-BC2's own sensitivity analysis.

From `results/metagenomics/ancombc/ancombc2_results.csv`:

```
q < 0.05                        : 88
passed_ss == False              : 88
q < 0.05 AND passed_ss == True  : 8
```

`passed_ss` is ANCOM-BC2's pseudo-count sensitivity check: a taxon that fails it
is one whose significance flips with the arbitrary pseudocount used for zeros.
The ANCOM-BC2 authors are explicit that results should be filtered on
`diff == TRUE & passed_ss == TRUE`. `mg_ancombc.R:69-70` extracts the column,
writes it to the CSV, and never uses it.

Everything built on "88" is affected: the `38 / 88 / 130` headline, the four-set
Venn in Fig 4, the 16-taxon three-method consensus described as "the most
defensible hits in the study", and the multiomics synthesis. Rebuild Fig 4 with
the 8 and restate the consensus.

---

### A3. ANCOM-BC2 was chosen for a capability the pipeline then removes.

`mg_ancombc.R:10-12` justifies the method because it

> handles STRUCTURAL ZEROS — taxa absent from an entire group — which is exactly
> the presence/absence pattern that defines Methanobrevibacter here

It found **0** structural zeros (Fig 3 caption says so). The reason: it is handed
the already-filtered 507 taxa (`mg_ancombc.R:39`), and the ≥2.5%-prevalence
filter removes, by construction, almost every taxon absent from a whole group.
Fig 5's 436 + 315 group-exclusive taxa *are* the structural zeros, and they were
discarded before ANCOM-BC2 ever saw them.

Separately: ANCOM-BC2 estimates the per-sample sampling fraction from the
features it is given. Passing 507 of 3205 taxa biases that offset. Standard
practice is to pass the full count table and let `prv_cut` do the filtering
inside the model.

---

### A4. Two age sources disagree for 120 of 198 samples; 18 samples are in the wrong developmental band.

`data/metadata.xlsx` carries a direct `age` column (e.g. A1 = 16, A10 = 11). The
pipeline ignores it and uses `2024 − godina_rodjenja_deteta`
(`mm_common.py:62, 128-131`). Difference (metadata − derived):

```
-10 :   1 sample  (K23)
 -1 : 106 samples
  0 :  78 samples
 +1 :  10 samples
 +2 :   2 samples  (K8, K43)
 +5 :   1 sample   (K85)
```

- The modal −1 says the reference year is probably wrong — collection in 2023, or
  birthdays not yet passed at sampling. The derived age is systematically ~1 year high.
- **18 samples change age band** under the 0-7 / 8-12 / 13+ cut. Those bands carry
  Figs 2, 8, 9, 10, 11 of the metagenomics report and Figs 12, 13, 14 of the
  multiomics report — including the headline claim that *age structures the control
  microbiome but not the autism one*. That claim needs re-running on corrected ages
  before it can stand.
- `age_flag` covers only K19 and K23. K85 (+5), K8 and K43 (+2) are at least as bad
  and unflagged — and the flag is computed and never used, which the report admits.

Also, **2 sex mismatches** between the two sources: K70 (metadata F / clinical M)
and K85 (metadata F / clinical NaN). Sex is a covariate in every model, and
"MEturquoise vs male" is the single strongest WGCNA result in Fig 12.

Resolve the age and sex of every subject at source, not just K19/K23.

---

### A5. The leading differential taxa are textbook reagent contaminants.

The Fig 3 caption names its "Leading hits: *Bradyrhizobium* sp. B097;
*Bradyrhizobium elkanii*; *Terribium terrae*; *Bradyrhizobium* sp. CCBAU 53421;
*Bradyrhizobium* sp. B120; *Bradyrhizobium* sp. Pha-3" — six of seven are
*Bradyrhizobium*, a soil / root-nodule genus and one of the most frequently
reported extraction-kit contaminants (Salter et al. 2014, *BMC Biol*).

In this dataset there are **47 Bradyrhizobium species**, totalling 2.3×10⁻⁴ mean
relative abundance at **99% prevalence** — ubiquitous, low-abundance, many
congeners. That is the contaminant signature almost exactly.

Across methods, in environmental/kit genera (Bradyrhizobium, Terribium,
Microbacterium, Rhizobium, Comamonas, Telluria, Sphingomonas, Limnospira):

- CLR-LM: **9 of 38** hits, and they are the top hits by q-value
- DESeq2: 9 of 130
- ANCOM-BC2: 7 of 88

There is no negative/blank control, no `decontam` step, and no batch or
extraction-run variable anywhere in the pipeline. If cases and controls were
extracted or sequenced in different batches — which nothing in the repo rules
out — this is a batch effect presented as biology.

Minimum action: state whether blanks exist; if they do, run `decontam`
(prevalence method); if they don't, say so as a limitation, pre-exclude a
documented contaminant list, and report whether the three-method consensus
survives.

---

## B. Major interpretation problems

### B1. "Opportunistic pathogens are enriched in ASD" is an oral-taxon signature.

The DESeq2 significant list contains, all up in ASD: *S. mutans*, *S. gordonii*,
*S. parasanguinis*, *S. cristatus*, *S. oralis*, *S. intermedius*, *S. dentalis*,
*S. lactarius*, *S. lingualis*, *Rothia mucilaginosa*, *R. dentocariosa*,
*Gemella morbillorum*, *Granulicatella adiacens*, *Abiotrophia defectiva*,
*Haemophilus parainfluenzae*, *Lachnoanaerobaculum gingivalis*,
*Selenomonas sputigena*.

Every one of those is an oral / upper-respiratory organism. This is a coherent
"oralization of the gut" pattern — well described in ASD, and plausibly driven by
oral health, diet, transit time or acid suppression. It is a more interesting and
far better-supported reading than "pathogen enrichment", and it is testable here
(do these taxa co-vary as a block? does the block track the GIRBI food/dental
items?).

The PATRIC step makes the pathogen framing look stronger than it is. A species is
counted as "disease-confirmed" if **one** BV-BRC genome carries any disease
annotation: *S. mutans* = 2 records ("dental caries"), *Gemella morbillorum* = 1
("dental plaque"), *Phocaeicola vulgatus* = 1 ("peritonitis"),
*Bifidobacterium dentium* = 1 ("dental caries"). Those are commensals with an
incidental annotation, not confirmed pathogens. Fig 7's own caveat ("treat the
pathogen list as a screen") is right but the headline bullet
("Opportunistic pathogens are enriched in ASD and confirmed against PATRIC")
does not honour it.

### B2. The cross-block "concordance" is circular, and is listed as convergent evidence.

Multiomics synthesis, under CONVERGENT SIGNAL:

> Microbiome and function are tightly coupled (significant Mantel).

HUMAnN pathway abundances are inferred from the **same reads** as the Bracken
taxonomy. A significant Mantel correlation (r=0.39) is guaranteed by
construction. Fig 1's caption, in the same document, says the pathway block
carries no signal of its own. The two statements contradict each other.

The same applies to the DIABLO relevance network (Fig 4d), the circos plot
(Fig 5), and every MOFA factor loading on both views: these show that two views
of one read set agree, which is a sanity check, not a finding. The scope note on
page 1 already reaches this conclusion for the differential pathways — extend it
to the integration figures.

---

## C. Concrete factual errors in the text

| # | Where | Error |
|---|---|---|
| C1 | multiomics HEADLINE + SYNTHESIS | "11 are PATRIC disease-confirmed pathogens (**all ↑ASD**)" — false. *Propionibacterium freudenreichii* has log2FC = −3.41, i.e. ↑control. It is 10 up, 1 down, and Fig 7 of the other report draws it in blue. |
| C2 | multiomics SYNTHESIS | Names "**C. jejuni, E. coli**" among the PATRIC-confirmed pathogens. Neither is in the list of 11 (`results/metagenomics/pathogen_validation.csv`). Stale example list. |
| C3 | `src/mg_report.py:232-233` → Fig 3 caption | "the SAME **507** filtered taxa (prevalence **>=10%**, mean relative abundance **>=1e-4**)". Those floors give 250 taxa; 507 comes from 2.5% / 1e-5. The count is interpolated, the filter string is hardcoded and stale. Self-contradictory in one sentence. |
| C4 | `src/mg_report.py:562` → synthesis | "WGCNA module-trait p-values are not corrected across the module × trait grid" — but Figs 12 and 13 both report BH-FDR q and count cells passing FDR. Stale caveat contradicting its own figures. |
| C5 | `src/mm_deseq2.R:31-32` | Comment still documents the old 10% / 1e-4 filter. |
| C6 | clinical variable counts | Five different denominators: `clinical_analysis.tsv` = 102 cols, `clinical_types.tsv` = 99, `clinical_group_tests.csv` = **74 rows actually tested**, multiomics header says "99 variables retained for testing", Fig 2b says "101 variables", Figs 8 and 10 say "98". The FDR denominator behind "5 clinical variables differ by group (q<0.05)" is unclear, and it matters. |
| C7 | Fig 7 | Taxon rendered as "*Propionibacter* freudenreichii" (should be *Propionibacterium*), with disease label "[no]" — the literal string `no` from the PATRIC field is being printed as a disease name. A parsing bug that reached the published figure. |
| C8 | both reports, throughout | Integer counts printed as floats: "436.0 taxa", "315.0", "45.0/198.0", "48.0 of 507", "171.0 at q<0.05", "0.0 of 496", "cluster c0 (n=14.0)". Cosmetic, but it reads as unfinished. |

---

## D. Method improvements

### D1. DESeq2 log fold changes are unshrunk and hit the ±30 cap.

Top hit *Methanosphaera stadtmanae*: **log2FC = +30.00**, padj = 4.9e-22 — that is
DESeq2's cap for a taxon with all-zero counts in one group. Three *Burzaovirus*
phages sit at ≈ −15. These three values set the x-axis of Fig 3a (which runs to
30) and dominate the "top taxa by effect size" ranking.

Apply `lfcShrink(type="apeglm")`. This also partly explains the "DESeq2 is the
most liberal method" observation that both reports note but neither diagnoses:
at 2×10⁷ reads/sample the NB dispersion estimates are tiny, so trivial fold
changes clear significance — and Bracken counts are EM-redistributed abundance
estimates, not independent sequencing counts, so the NB variance assumption does
not hold in the first place.

### D2. The CLR pseudocount is a single global constant.

`mm_common.clr_transform` replaces every zero with (global min non-zero)/2 = 5e-6.
33.7% of the filtered matrix is zeros, and the 90th-percentile taxon is 89% zeros.
Those CLR columns are two-valued presence indicators sitting at an arbitrary
magnitude, and the OLS coefficient on them is a presence/absence test whose effect
size is set by the pseudocount.

Use `zCompositions::cmultRepl` (Bayesian-multiplicative, per-sample) on the real
counts, or restrict CLR-LM to taxa below a zero-fraction ceiling and report the
rest as presence/absence tests.

### D3. The interaction model drops two covariates the main model uses.

`mm_common.interaction_lm` fits `~ group + sex + age_group (+ group:age_group)` —
no continuous `age`, no `log_depth`. `differential_lm` adjusts for
`age + sex01 + log_depth`. So the headline "group × age interaction significant
for 0 taxa" comes from a differently specified, depth-unadjusted model than the
main effects it is qualifying. Make the two designs match.

### D4. 32 of the 507 filtered taxa are phages/viruses.

15 of ANCOM-BC2's 88 hits are phages (*Mahlunavirus rarus*, *Endlipuvirus
intestinihominis*, three *Burzaovirus* …), and three *Burzaovirus* are among
DESeq2's largest effects. Phage abundance in a Bracken species table is not on
the same compositional footing as bacteria: extreme zero-inflation,
host-abundance-driven, no comparable genome-size normalization. Analyse the viral
fraction separately or exclude it from the bacterial CLR.

### D5. WGCNA modules are genus blocks, and the network barely forms.

- MEturquoise (19 taxa) is entirely *Bacteroides* / *Parabacteroides* / *Phocaeicola*;
  MEblue (15 taxa) is entirely *Faecalibacterium*. Bracken splits reads among
  congeners, so within-genus species abundances are correlated by the classifier
  as much as by ecology. These "co-abundance modules" may be annotation structure.
- **202 of 250 taxa (81%) are unassigned (grey)** in the all-samples run. Only 48
  taxa form modules. That is close to a failed network and should be stated as
  such rather than reported as "WGCNA recovers taxon co-abundance modules".
- The ASD-only run has **0 of 161 cells passing FDR** yet gets a full asterisked
  heatmap and a full page of module membership lists ranked by uncorrected r.

### D6. No rarefaction or coverage standardisation for alpha diversity.

Depth spans 1.2×10⁷ – 3.3×10⁷ (2.7-fold), and the report itself finds 8
depth–diversity associations passing FDR with Shannon vs depth ρ ≈ −0.3. Yet the
alpha-diversity null result still sits in HEADLINE FINDINGS uncorrected. Use
coverage-based rarefaction (Chao & Jost) or `breakaway`/`DivNet`, and move the
depth confound into the headline rather than a Fig 2 footnote.

Related: the negative depth–richness correlation (r = −0.47) that the synthesis
flags is itself a warning — it means "depth" here is total *classified* reads,
which is high when one organism dominates. It is partly a community-structure
variable, so adjusting for it in the CLR models removes some real signal along
with the artifact. Raw pre-classification library size would be the right
covariate; the synthesis says it is unavailable, which should be escalated to
whoever holds the sequencing run reports rather than left as a known gap.

### D7. PERMANOVA p = 0.001 is the floor of 999 permutations.

`mg_betadiv.R:39` sets `PERM <- 999`. Both reports quote "p=0.001" as an exact
value in more than ten places. Report `p < 0.001`, or raise to 9,999 permutations.

### D8. betadisper setup.

`type = "centroid"` on Bray-Curtis — for non-Euclidean distances `type = "median"`
is the recommended, more robust default. More importantly, the dispersion test is
run on the unadjusted grouping while the PERMANOVA is adjusted for depth. Since
depth explains more variance than group (R² 2.3% vs 1.2%), check that the
dispersion difference is not itself depth-driven before concluding "ASD
microbiomes are significantly MORE variable".

### D9. The 3-block MOFA fit is not healthy.

The appendix reports clinical-view **total variance explained = 107.5%**, with
per-factor values of **−1.4** and **−0.0** (Fig A1). R² above 100% and negative
per-factor R² are fit diagnostics, not a consequence of the view being small. The
appendix explains them away ("the clinical block is small (22 features) so its %
variance is high"); that is not the cause. Treat it as a convergence /
identifiability problem: more iterations, drop factors with negative R², scale
views, or report the model as unconverged.

---

## E. Smaller points

- **Methanogen carriage holds up.** I re-derived it from raw Bracken counts: 55/198
  samples have ≥1 *Methanobrevibacter* read; the 152 "non-carriers" have median 0
  and max 83 reads, so the trait genuinely is near-binary here. The association is
  stable across thresholds — ≥1 read: 41.4% vs 14.1%, OR 4.29, Fisher p = 2.9e-05;
  rounded table: 34.3% vs 12.1%, OR 3.79, p = 3.4e-04. Two notes: (i) the reports
  say 11.1% of controls (45/198); computed on the filtered table I get 12.1%
  (46/198), because carriage is evaluated on a taxon table that drops some
  *Methanobrevibacter* species — define it on the full count table; (ii) *Methanosphaera
  stadtmanae* is independently DESeq2's top hit and *Methanomethylophilus alvi* heads the
  autism-exclusive list, so the signal is methanogens generally, not one species.
- **MaAsLin2 is described as retired but its outputs are still in the tree**
  (`results/metagenomics/maaslin2/`, `src/mm_maaslin2.R`). A reader diffing results
  against the report will find a fourth method.
- **Fig 10f** plots epilepsy and anticonvulsant use as two bars next to carriage,
  while the caption correctly says they are one clinical fact counted twice. Plot
  them as one.
- **PLAN_MM.md documents 181 samples; the pipeline runs 198.** Still unreconciled.
- **PLAN_MM.md D3 matched-subset sensitivity** is still not implemented.

---

## Priority order

Ranked by *does this change a conclusion*, then by cost. "Re-run" means the
downstream figures have to be regenerated; "text only" means no recomputation.

### P0 — a stated conclusion is wrong or unsupported until this is done

| # | Item | Why it's first | Cost |
|---|---|---|---|
| 1 | **A1** rebuild abundance from `*.bracken_num` | Upstream of everything else. Fig 5 is pure artifact; richness, the prevalence filter, the carriage definition and the CLR pseudocount are all distorted. Fixing anything below without this means doing it twice. | ~1 line in `mm_preprocess.py` + full re-run |
| 2 | **A2** filter ANCOM-BC2 on `passed_ss` | 88 → 8. Kills the 38/88/130 headline, the Fig 4 Venn and the 16-taxon "most defensible hits" set as currently stated. | 1 line + rebuild Fig 4 |
| 3 | **A4** resolve age and sex at source | 120/198 ages disagree, 18 samples change band. The "age structures the control microbiome but not the autism one" headline cannot stand until this is settled. Also 2 sex mismatches, and sex is in every model. | data work + re-run all age strata |
| 4 | **A5** contamination assessment | 6 of the 7 quoted leading hits are *Bradyrhizobium*. Either `decontam` it or state plainly that no blanks exist and the top of the differential list is unverifiable. | 1 script, or 3 sentences |

### P1 — over-claims in the text; no new computation needed

| # | Item | Fix |
|---|---|---|
| 5 | **B1** pathogen panel is an oral-taxon signature | Reframe. 17 of the DESeq2 hits are oral/upper-respiratory; "disease-confirmed" rests on a single BV-BRC genome for several commensals. |
| 6 | **B2** cross-block concordance is circular | Move Mantel / DIABLO / circos out of CONVERGENT SIGNAL. Page 1 already reaches this conclusion for the pathways — extend it. |
| 7 | **A3** ANCOM-BC2 rationale defeated by pre-filtering | Pass the full count table with `prv_cut`, or drop the structural-zero justification from the method note. |

### P2 — factual text errors, cheap, no recomputation

| # | Item |
|---|---|
| 8 | **C1/C2** "all ↑ASD" (it's 10 up, 1 down) and the fabricated *C. jejuni* / *E. coli* examples |
| 9 | **C3/C4/C5** stale filter string in the Fig 3 caption, stale WGCNA-FDR caveat, stale DESeq2 comment |
| 10 | **C6** five different clinical-variable denominators (102 / 99 / 74 / 101 / 98) |
| 11 | **C7** "*Propionibacter* freudenreichii [no]" — species typo plus a PATRIC field printed as a disease name |
| 12 | **C8** integer counts rendered as floats throughout both reports |

### P3 — method improvements that move numbers

| # | Item | Effect |
|---|---|---|
| 13 | **D1** `lfcShrink(type="apeglm")` | Removes the ±30 cap artifacts; re-ranks Fig 3a/b and shrinks the DESeq2-vs-others gap |
| 14 | **D2** per-sample pseudocount (`cmultRepl`) | CLR-LM coefficients on 80%-zero taxa stop being pseudocount-determined |
| 15 | **D3** align `interaction_lm` covariates with `differential_lm` | The "0 interaction taxa" headline currently comes from a depth-unadjusted model |
| 16 | **D6** coverage-based rarefaction for alpha diversity | The alpha null is in HEADLINE FINDINGS while depth–diversity passes FDR |
| 17 | **D4** separate the 32 viral taxa from the bacterial CLR | 15 of ANCOM-BC2's hits are phages |
| 18 | **D5** WGCNA: 202/250 taxa unassigned; modules are genus blocks | State the weakness, or drop the ASD-only run (0/161 cells pass FDR) |
| 19 | **D9** 3-block MOFA clinical R² = 107.5% with negative factors | Convergence problem, not a small-view effect |

### P4 — polish

| # | Item |
|---|---|
| 20 | **D7** 999 → 9,999 permutations, or report `p < 0.001` |
| 21 | **D8** `betadisper(type="median")`; check dispersion against depth before interpreting |
| 22 | **E** MaAsLin2 outputs still in the tree; Fig 10f double-plots epilepsy/anticonvulsant; PLAN_MM says 181 samples vs 198 run; D3 matched-subset sensitivity still unimplemented |
