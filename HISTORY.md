# Changelog

All notable changes to ProteoPy will be documented in this file.
The format is based on
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to
[Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

**Documentation**

- Proteoform inference tutorial across subcellular fractions of HeLa
  cells (Schessner et al., 2023), using batch-aware COPF.
- Proteoform inference tutorial on a negative control dataset (Collins
  et al., 2017), comparing original and batch-aware COPF with and
  without ComBat correction.

### Changed

**Documentation**

- Updated the Karayel et al. (2020) and Bludau et al. (2021) tutorials.
- Tutorials page: workflows are listed in a table, followed by the
  basics.

## [0.2.0] - 2026-12-21

### Breaking changes

Code written for 0.1.x may fail or give different results:

- Python 3.10 is no longer supported; ProteoPy requires Python >= 3.11
- `pl` functions no longer accept a `title` parameter or draw default
  titles (see *Changed*)
- `pr.pp.normalize_median()`: defaults to `log_space=True`; `batch_id`
  renamed to `group_by`, `zeros_to_na` renamed to `zero_to_na`; sparse
  `.X` is no longer accepted
- `pr.pp.impute_downshift()`: `zero_to_na` now defaults to `False`, so
  zeros are no longer imputed unless requested
- `pr.pl.proteoform_scores()`: `pval_threshold` and `score_threshold`
  default to `0.1` instead of `None`
- `pr.tl.proteoform_group_inference()` / COPF with `batch_key`: pooled
  correlations, clusters, proteoform scores, p-values and calls change
  (see *Fixed*); results without `batch_key` are unchanged

### Added

**Documentation**

- Plotting tutorial.

**Plotting** (`pr.pl`)

- `n_var_per_group()`, `n_peptides_per_group()`, and
  `n_proteins_per_group()`: stacked or grouped bars of distinct IDs by
  the samples detecting them within each sample group. Supports count
  bins or fractional sample-detection bins with within-group ID
  percentages, explicit group ordering, and shared bin colors.
- `pairwise_peptide_correlations_heatmap()`: new feature
- `ann_hist()`: histogram of `.obs`/`.var` annotations (numeric, str or
  categorical), a thin wrapper around `seaborn.histplot`. `level_key`
  plots one value per higher-level group (e.g. one `protein_q_value`
  per `protein_id` in peptide-level data) and checks the value is
  constant within each group. `vline` / `hline` add labelled
  reference lines
- `peptide_intensities()`, `proteoform_intensities()`: new `facet_by`
  parameter splitting the samples (`.obs`) across a grid of subplots
- `peptide_intensities()`, `proteoform_intensities()`: `z_transform`
  also accepts an `.obs` column name (or a list of them)
- `var_categories_upset()`: new feature
- `peptides_on_prot_sequence()`: `ref_sequence` also accepts a
  reference proteome FASTA path (`.fasta`, matched to `protein_id` by
  accession) or an `.var` column holding the protein sequence.
  `add_sequences` also accepts a UniProt GFF path (`.gff`): its
  "Alternative sequence" (VSP) features are drawn one row per
  isoform, marking where each isoform differs from the canonical
  sequence

**Preprocessing** (`pr.pp`)

- `summarize_peptides_by_neighbourhood_union()`: collapses peptides
  that overlap in the protein sequence, keeping the most abundant
  member of each group. Reimplements CCprofiler's
  `summarizeAlternativePeptideSequences(topN = 1)`. `keep_var_cols`
  carries extra `.var` columns over to the output, joining each
  group's unique values with `';'`
- `var_consistency()`: per-variable Pearson correlation of the
  profiles across `group_by` groups between every pair of batches
  (`batch_key`, e.g. replicates), summarized as median, min and mean
  in `.var`; per-pair values in `.varm`
- `filter_by_var_consistency()`: keeps variables whose consistency
  score (e.g. `replicate_corr_min`) reaches a threshold.

**Tools** (`pr.tl`)

- `proteoform_group_inference()` wraps the
  currently recommended proteoform inference approach behind one call.
  `method` defaults to `"copf"` (correlations, dendrograms, clusters,
  scores), but the default may change in future releases; pass it
  explicitly for reproducibility
- `peptide_proximity()` tests whether the peptides
  of a proteoform cluster sit closer together in the protein sequence
  than a random grouping of the same size. A reimplementation of
  CCprofiler's `evaluateProteoformLocation`, which is the
  characterisation COPF applies to the proteoform groups it detects.

**Utilities** (`pr.utils`)

- `proteoform_group_simulator()`: generator yielding
  peptide-level datasets with planted proteoform groups (peptides of
  two real proteins merged under one ID) next to unmixed proteins.
- `proteoform_simulation_metrics()`: after running proteoform
  inference on a simulated dataset, returns one record of metrics
  plus the per-protein results table.
- `apply_peptide_batch_effects()`: simulates peptide-specific batch effects
  (`flavor="subset_shift"`) by shifting `n_peptides` peptides per
  protein by `log2fc` in selected (`batches` as list) or randomly
  drawn (`batches` as int) batches of `batch_key`.

### Fixed

**Preprocessing** (`pr.pp`)

- `calculate_cv()`: convert zeros to `np.nan` when `zero_to_na=True` on
  sparse inputs so sparse and dense matrices return identical CVs, and
  emit a `UserWarning` when densifying sparse inputs.

**Tools** (`pr.tl`)

- `proteoform_group_inference(method="copf", batch_key=...)`. The
  p-value treated the batch-pooled correlations as if they came from
  `n_obs` independent samples, so adding batches inflated significance.
  `proteoform_scores()` gains a `batch_key` parameter: with it, the
  proteoform score is computed per batch on the pooled clusters and
  the per-batch effects are combined by a DerSimonian-Laird
  random-effects meta-analysis. **This changes p-values and calls**
  whenever `batch_key` is given; results without `batch_key` are
  unchanged.
- With `batch_key`, `proteoform_score` and `proteoform_score_z` now
  report the effect the p-value tests (the random-effects mean μ of the
  per-batch contrasts, back-transformed to the r scale for
  `proteoform_score`), so `is_proteoform` filters and tests the same
  quantity. Previously they came from the pooled correlation matrix
  and could disagree with the test, even in sign. The pooled scores
  are kept as `proteoform_score_pooled` / `proteoform_score_z_pooled`
  (descriptive only), and `proteoform_score_se`,
  `proteoform_score_tau2` and `proteoform_score_k_batches` are added.
  Clusters and p-values are unchanged.
- `pairwise_peptide_correlations(batch_key=...)` (and therefore
  `proteoform_group_inference(..., batch_key=...)`) now pools the
  per-batch correlations of a peptide pair as the fixed-effects mean
  of their Fisher z values, `tanh(zbar_FE)`. Previously the between-batch
  variance `Q / W` was subtracted on the z scale, which estimates no
  correlation and penalized batch heterogeneity that the
  random-effects test already accounts for. `var_z_between` is still
  reported. **This changes the pooled correlations, and with them
  clusters, proteoform IDs, scores, p-values and calls** whenever
  `batch_key` is given; results without `batch_key` are unchanged.

**Datasets** (`pr.datasets`) and **Download** (`pr.download`)

- `williams_2018()` no longer conflates measured zeros with missing
  values. Three defects, each masked by another:
  - zeros in `.X` were coerced to `np.nan`, discarding 13,547 genuine
    measurements
  - charge-state summation used pandas' default `min_count=0`, so a
    group with no measurements summed to `0.0`, inventing 3,324
  - the same summation skipped `NaN` inside a *partially* measured
    group, reporting a partial total as complete for 260 cells
- **This changes `.X`**, and therefore the output of
  `pr.download.williams_2018()`. Verified against the PRIDE deposit
  used by the original publication: the two are now bit-identical,
  with an identical missingness pattern
- `williams_2018()`: new `zero_to_na` parameter (default `False`), for
  consistency with sibling functions; mutually exclusive with
  `fill_na`. Governs zero semantics only, and does not restore the
  summation defects above

### Changed

**Internal**

- CI tests Python 3.11–3.14 (previously 3.10–3.11) on Linux, macOS
  and Windows.
- Bumped pre-commit hooks: pylint 4.1.4, black 26.10.1, pyupgrade
  3.22.0.
- Moved and renamed the private matrix helper
  `utils.copf.reconstruct_corrs_df_symmetric_from_long_df` to
  `utils._matrix_wrangling.reconstruct_symmetric_matrix_from_long`
  (generic labels/values, `raise` instead of `assert` on conflicts)

**Plotting** (`pr.pl`)

- `proteoform_scores()`: `pval_threshold` and `score_threshold` now
  default to `0.1` instead of `None`.
- `peptides_on_sequence()`, `peptides_on_prot_sequence()`: with the
  default `color_scheme=None`, the `add_sequences` rows
  (e.g. GFF isoforms) are drawn in dark grey instead of continuing
  the color cycle after the `group_by` rows. A user-supplied
  `color_scheme` still colors all rows.
- `pl` functions no longer set plot or figure titles; set them on the
  returned Axes instead (e.g. `ax.set_title("...")`). **Breaking:**
  removed the `title` parameter from `abundance_rank()`,
  `binary_heatmap()`, `box()`, `differential_abundance_box()`,
  `hclustv_profile_intensities()` (also `titles`),
  `hclustv_profiles_heatmap()`, `intensity_hist()`,
  `n_var_per_sample()` / `n_peptides_per_sample()` /
  `n_proteins_per_sample()`, `peptides_on_sequence()`,
  `peptides_on_prot_sequence()`, `volcano()` and
  `pr.utils.volcano_plot()`. The default titles these functions drew
  are gone too
- `box()`, `peptide_intensities()`, `proteoform_intensities()`,
  `intensity_hist(per_obs=True)`, `hclustv_profile_intensities()`:
  plots and panels are titled with their ID (e.g. `protein_id`) only
  when the call draws more than one; a single plot gets no title
- `peptide_intensities()`, `proteoform_intensities()`: lines skip
  missing values with a dashed segment instead of a solid one
- `peptide_intensities()`, `proteoform_intensities()`,
  `peptides_on_sequence()`, `peptides_on_prot_sequence()`: proteoform
  colors are assigned in sorted label order, so the same proteoform
  gets the same color across calls and plots

**Preprocessing** (`pr.pp`)

- Filtering functions print one standardized Before/Removed/After
  summary of the samples or peptides/proteins when `verbose=True`
  (shared private helper `pp._verbose._print_filter_summary()`):
  - samples: `filter_samples()`, `filter_samples_completeness()`,
    `filter_samples_by_category_count()`
  - variables: `filter_var()`, `filter_var_completeness()`,
    `filter_proteins_by_peptide_count()`,
    `remove_zero_variance_vars()`, `remove_contaminants()`,
    `filter_by_var_consistency()`
  - merged peptides: `summarize_overlapping_peptides()`
- `normalize_median()`:
  - now defaults to `log_space=True`
  - `batch_id` parameter renamed to `group_by`
  - `zeros_to_na` parameter renamed to `zero_to_na`, for consistency
    with sibling functions
  - no longer accepts sparse `.X` input
- `impute_downshift()`: **`zero_to_na` now defaults to `False`**
  (previously `True`), so zeros are kept as measured values instead of
  being imputed. Pass `zero_to_na=True` for the previous behavior

### Removed

- Support for Python 3.10, which reached end of life in October
  2026. ProteoPy now requires Python >= 3.11.

## [0.1.1] - 2026-03-24

### Added

**Preprocessing** (`pr.pp`)

- `summarize_modifications()` for modification summarization

**Analysis** (`pr.tl`)

- ANOVA support in `differential_abundance()`

**Plotting** (`pr.pl`)

- `binary_heatmap()`, `box()`, `volcano()`,
  `peptides_on_sequence()`, `peptides_on_prot_sequence()`
- `print_stats` parameter across multiple plot functions

**Datasets** (`pr.datasets`)

- `williams_2018()` and `karayel_2020()` download functions

**Utilities** (`pr.utils`)

- public API: `is_proteodata()`, `check_proteodata()`,
  `is_log_transformed()`

**Documentation** (`docs/`)

- Sphinx documentation site
- proteoform inference and protein-level analysis tutorials

### Changed

**Reader** (`pr.read`)

- `diann()` supports version >=1.9.1, with automatic version dispatch

**Preprocessing** (`pr.pp`)

- `impute_downshift()`: now supports `group_by`
- `normalize_median()`: new `method` parameter
- `remove_contaminants()`: defaults to `inplace=True`

**Validation** (`pr.utils`)

- `is_proteodata()` now checks for NaN in ID columns, infinite values
  in `.X`/layers, and obs/var index sync

### Fixed

**Plotting** (`pr.pl`)

- `volcano_plot()`: type incompatibility and label display
- `n_cat1_per_cat2_hist()`: minimum bin width

## [0.1.0] - 2026-01-29

Initial release of ProteoPy.

### Added

**Reader** (`pr.read`)

- DIA-NN and generic long-format tables

**Annotation** (`pr.ann`)

- annotation of samples (`.obs`) and variables (`.var`)

**Preprocessing** (`pr.pp`)

- quality control: completeness filtering, CV calculation,
  contaminant removal
- median normalization, downshift imputation

**Analysis** (`pr.tl`)

- differential abundance: t-test, Welch's test, ANOVA with multiple
  testing correction
- proteoform inference: COPF algorithm reimplementation for detecting
  functional proteoform groups

**Plotting** (`pr.pl`)

- volcano, abundance rank, intensity distribution, CV, correlation
  matrix and hierarchical clustering profile plots

**Datasets** (`pr.datasets`)

- built-in example datasets (Karayel 2020)
