# Architecture

## Shared DataFrame schemas

Reusable DataFrame contracts live in `src/acib/schemas/` and are organized by
data entity rather than processing stage. Pandera `DataFrameModel` classes use
the column constants in `acib.constants` and `acib.name_matching.constants` as
field aliases. Schema configs use `strict = False`, so validating a frame does
not discard additional researcher or author metadata.

Implemented contracts:

- `ResearcherInputSchema` (`schemas/researchers.py`) requires a non-null,
  unique `sc_id`. University and name-source columns are optional nullable
  fields so the schema can describe supported name inputs; the workflow
  separately requires `university_name` when organization filtering is on.
  `scopus_author_id`, when present, is validated as a nullable, integral,
  exactly representable CSV numeric value and is not coerced in the preserved
  metadata frame.
- `AuthorAffiliationSchema` (`schemas/affiliations.py`) requires non-null
  `author_id` and `affiliation_id`. Author IDs are deliberately not unique
  because candidate rows represent multiple profile affiliations. Parent
  affiliation columns are optional nullable pandas `Int64` fields. The CSV
  boundary parses their integral text spellings, including `.0` suffixes,
  directly to integers without passing through floating point. Invalid,
  fractional, or out-of-range values are rejected. Additional affiliation
  metadata is allowed.
- `ScopusAuthorInputSchema` (`schemas/authors.py`) extends the affiliation
  contract. It requires the EID, indexed-name, initials, publication-range,
  name-variant, and subject-area columns used by the downstream disambiguation
  parser; values may be null. A name-source column or given-name/surname pair
  must be available for matching. Complex serialized fields are not coerced.
- `MatchingOutputSchema` (`schemas/matching.py`) requires non-null `sc_id`,
  `author_id`, and `priority`; priorities are restricted to 0–4. It does not
  impose uniqueness on either ID. Passthrough and incomplete candidate details
  can be null. Numeric author IDs are converted to `int64` from integer values
  or numeric strings; nullable affiliation IDs use pandas `Int64`. Other
  researcher metadata is retained as allowed extra columns.
  New matching outputs append `surname_preferred` and `given_name_preferred`,
  nullable strings from the original Scopus candidate `surname` and
  `given_name`, respectively, keyed by author ID. Blank source
  values are ignored; conflicting nonblank spellings after trimming leave
  the field empty. This also applies to pre-resolved IDs, which may have no
  candidate profile. The existing name fields retain their meaning. The new
  columns are optional when validating existing artifacts; matching owns
  them and rejects conflicting researcher metadata columns.
- `DisambiguationAuthorSchema` (`schemas/authors.py`) validates prepared
  author rows at the pair-scoring boundary. The same module defines contracts
  for the four tabular disambiguation artifacts and extends the Scopus input
  contract used by matching.
- `ArticleAuthorEvidenceSchema` and `ArticleReferenceSchema`
  (`schemas/publications.py`) validate publication-evidence inputs while
  allowing serialized fields and additional source metadata to pass through.
- `ResearcherDisambiguationSelectionSchema` (`schemas/researchers.py`)
  validates the final per-researcher selection artifact.

Input validation occurs once after CSV reading and explicit parent-ID parsing,
before matching or affiliation preparation. The returned validated frames are
used by the workflow. The final output is validated after researcher metadata
restoration and before CSV writing. Temporary matching frames are not repeatedly
validated.

Statistical-matching contracts live in `acib.statistical_matching.schemas`;
they validate researcher identity plus dynamically configured treatment,
covariates, and outcomes, while preserving extra producer columns. Regression
contracts live in `acib.regression.schemas` and describe the shared article
input, external impact/disruption inputs, mobility-proxy fields required by
regression, and regression-owned input/build artifacts. The regression input
contract validates the one-row-per-researcher artifact consumed by downstream
statistical matching; the professor-article contract covers the table used by
the regression suite's plot outputs.
Mobility consumes a GeoPackage and keeps that geospatial affiliation contract
distinct from the flattened Scopus author-affiliation rows validated here.

The standalone mobility command resolves its final researcher-selection
artifact from `name_disambiguation.outputs`, researcher metadata from
`name_matching.outputs.resolved_researchers`, and article-author and
GeoPackage datasets from `[data]`. It validates the tabular input boundaries,
optionally restores title/university metadata by researcher ID, then delegates
to `acib.mobility.inbreeding.analyze_academic_inbreeding`.
That function invokes stage-local input preparation before classification.
Results are written to the explicit mobility output paths as author
affiliation history, inbreeding proxies, and unique processed articles. The
`author_articles.csv` artifact contains one row per unique Mobility
author-profile/EID pair retained after affiliation and resolved-author
filtering. It preserves `selected_author_ids` and article metadata including
`subtype`. Mobility retains Affiliation subtype groups (`ar`, `cp`, `re`, `ch`,
`sh`, `bk`, `dp`, `le`, `ed`, `no`) for affiliation histories and classification,
and derives Research subtype groups (`ar`, `cp`, `re`, `ch`, `sh`, `bk`, `dp`)
for research-derived profile variables. Missing or other subtype values are
excluded from Mobility calculations and this artifact. The
Mobility author-proxy artifact also contains both the existing mean and the
median number of coauthors per Research publication; Regression uses the median
as a separate predictor while retaining the mean field. The
approved decision is that `professor_author_profiles.csv` must never be written
to disk, including when professor merging is enabled. The mobility workflow
remains a standalone command rather than a step in the minimal
matching/disambiguation runner.

Regression uses the Research subtype set (`ar`, `cp`, `re`, `ch`, `sh`, `bk`,
`dp`) only for its ASJC field shares, coauthor-core measures, and
Research-derived `first_year`. This filtering does not apply to publication
counts, impact or disruption outcomes, Mobility classifications, or other
Regression variables. Missing or unlisted subtype values are excluded from
those three calculations; rebuilding Regression input requires the `subtype`
column. Existing Regression artifacts reused without rebuilding are unchanged.

New professor-article builds include an `authorship_positions` column. It
records the selected researcher's `single`, `first`, `middle`, and `last`
roles as a JSON list in the existing professor-article artifact. Positions
come from the full, ordered publication author list after the existing
`selected_history` remapping; alias replacement preserves author slots.
Only one slot on the entire paper qualifies as `single`. If a paper credits
multiple IDs from the selected cluster, all matching roles on the retained
article record are listed, and the researcher-publication row still appears
once. An unordered author collection supplies no position evidence. This
column is optional for older artifacts and does not change standard regression
outcomes.

The explicit `regression-analysis --single-first-last` comparison keeps the
standard regression input cohort and its full-history explanatory variables.
It replaces only `n_public`, mwPR, the three relative and three absolute top
percentile outcomes. A researcher-paper pair qualifies once if any of its
recorded roles is `single`, `first`, or `last`. Counts include qualifying
papers without citation indicators; impact uses the existing eligibility
filter and formulas. No qualifying papers means zero Publications and
absolute P(top) but missing mwPR and PP(top). If there are qualifying papers
but an indicator is unavailable, the respective impact outcome is missing.
The existing minimum publication threshold still applies to the baseline,
not the restricted count. Missing responses are excluded per model.

The comparison uses the same sources and model specifications as standard
regression. It either rebuilds inputs in memory or reads the existing
regression input and role-annotated professor-article artifact from the same
baseline build. In reuse mode, a missing or legacy article artifact without
roles requires a rebuild; existence does not establish freshness or confirm
that two reused artifacts came from the same build. The variant writes its
inputs, diagnostics, models and available reports to the fixed
`single_first_last/` subdirectory of `[regression.outputs].directory`. No
baseline artifact is overwritten, and downstream stages continue to use
the canonical baseline output. `model_sample_diagnostics.csv` reports
title exclusions, missing responses, other exclusions and fitted sample
sizes for every configured model and outcome. ASJC diagnostics describe the
unchanged full-history shares when available.

## Dependency-Aware Pipeline Configuration

This section is the authoritative target architecture for pipeline paths and
dependencies. Stage migration documentation may record transitional behavior,
but must not establish a competing path declaration or dependency model.

### Canonical paths and ownership

Every external input and generated artifact has exactly one canonical
configuration path. External inputs belong in `[data]`; stage settings belong
in `[stage]`; generated artifacts belong in `[stage.outputs]`. A consumer
refers to an upstream artifact through its single owning output declaration.
Do not add duplicate aliases, legacy path declarations, implicit conventional
output names, or speculative configuration fields for the same path. Treat
compatibility declarations as transitional and resolve them deliberately
during migration.

Disambiguation can opt in to a stage-owned pair-scoring profile through
`[name_disambiguation].scoring_file`. Relative profile paths resolve from the
repository root; absolute paths are accepted. This is a settings file, not a
dataset or generated artifact. It owns `[thresholds]`, `[weights]`, and
`[rules]` for that run, and the loader rejects inline scoring thresholds
when a profile is configured. The optional profile-only rule
`[rules].require_strong_anchor_for_initial_only_given_name_match` is a
Boolean that defaults to `true`. The profile-only
`[rules].max_publication_gap_years` is a positive integer that defaults
to `25` and sets the inclusive maximum for a newly introduced gap during
clustering and the limit for the corresponding pair diagnostic and undated
fallback. A missing or invalid profile is a
configuration error, not a trigger for producer execution. Without a
profile, existing inline thresholds, default weights, and the default
initial-only safeguard continue to work.

Final selection has its own stage setting in `[name_disambiguation.picker]`.
The Boolean `require_staff_asjc` defaults to `true`, also when the table is
absent. Without staff subject codes or parent codes, the picker then requires
manual review, even for one candidate with a current target affiliation.
Set it to `false` explicitly to replay the prior policy, which still requires
a current target affiliation when staff ASJC is absent. This setting does
not belong in the pair-scoring profile and changes no paths or dependencies.

The optional `manual_review_sc_ids` setting in the same picker table lists
positive integer Staff IDs that must not receive an automatic final selection.
It defaults to an empty list. Matching records retain their candidates, pair
decisions, clusters, and picker diagnostics, but their final selection uses
the existing `manual_selection_required` status and carries no selected
cluster or Scopus IDs. This is a run-specific hold, not a Scopus-ID blacklist
or a cluster-scoring rule. Changing the setting does not invalidate existing
artifacts automatically.

External inputs and generated artifacts have different location rules. Dataset
paths are user-configured under `[data]`; they may be relative or absolute and
may point to any accessible directory, including the legacy repository. The
application must not hardcode external dataset locations. Generated artifacts
are owned by their producing stage, whose `[stage.outputs]` declarations are
the only paths downstream consumers may use. Do not read a generated upstream
artifact from a legacy-repository path.

The intended migration sequence is:

```text
name_matching
      |
      v
name_disambiguation
      |
      v
    mobility
      |
      v
   regression
      |
      v
statistical_matching
```

This sequence specifies migration order, not data dependencies. Actual
dependencies must be established by inspecting each stage's implementation;
do not infer artifact dependencies from sequence alone. The audited source
regression implementation consumes a mobility inbreeding artifact and external
article data; statistical matching consumes the regression input artifact.

The currently established artifact dependencies are:

- `name_disambiguation` consumes
  `name_matching.outputs.resolved_researchers` and the external article-author
  and citation-edge datasets. It reads original structured names and
  candidate ORCIDs from `[data].candidate_authors_file` for pair scoring.
  The same CSV supplies explicitly recorded Scopus history and active-profile
  metadata when replacing a historical candidate. Publication evidence is
  indexed by the active ID without changing source author or affiliation slots.
  Resolved historical IDs are exported in the existing selection contract.
  When `[data].author_affiliations_file_path` is configured, it also consumes
  that GeoPackage for address rules and to resolve parents of current Scopus
  affiliation IDs from the same candidate CSV.
- `mobility` consumes
  `name_disambiguation.outputs.final_author_selection`,
  `name_matching.outputs.resolved_researchers`, and the external
  article-author and author-affiliation datasets. It uses `selected_history`
  from the selection artifact to map historical IDs after pairing source
  author and affiliation slots. The existing author proxy carries the
  resolved history for its selected profiles.
- `regression` consumes `mobility.outputs.author_inbreeding_proxy`, the external
  `data.article_author_file_path`, the external
  `data.article_impact_file_path` dataset when configured, and an optional
  `data.disruption_indicator_file_path`. During input construction it uses the
  proxy's `selected_history` to resolve IDs in the raw publication authorship
  lists. It does not consume the Mobility article export or any
  `mobility_impact` artifact.
- `statistical_matching` consumes `regression.outputs.regression_input`.

`mobility_impact` is excluded from the migration scope. Do not add it as a
planned stage or infer dependencies on it. Regression and statistical-matching
packages/configurations migrate in the listed order. Statistical matching is
configured as a downstream consumer of regression. Regression owns
its outcome groupings, labels, and aliases; it must not require the downstream
statistical-matching configuration to run. Artifact-level dependencies are
recorded explicitly; they are not inferred from stage order. Users invoke each
stage explicitly, but a stage command ensures its required generated upstream
artifacts exist by running their producer stages when they are missing. This
dependency execution follows the actual artifact graph and does not introduce
a scheduler or general-purpose DAG runner.

Each `[stage.outputs]` table contains exactly one `directory`. Stage constants
define fixed filenames, and output dataclasses expose derived artifact
properties; consumers use those properties without reconstructing paths.
Regression's LaTeX and plot roots are `outputs.directory / "latex"` and
`outputs.directory / "plots"`; dynamic filename patterns remain unchanged.
Regression's fixed generated artifacts are owned under its output directory,
including `regression_input` (the statistical-matching input),
`professor_article_input`, diagnostics, model tables, and text reports. Regression outcome
groups and display aliases are owned by `[regression.outcome_metadata]`; the
regression stage does not read them from downstream statistical-matching
configuration. Downstream stages reference the producer's derived properties;
no regression path is duplicated in statistical-matching configuration.

The optional `[regression.transformations]` table selects transformations by
original regression input column name, for example `pp_top_10 = "log10"`.
`log10` means `log10(1 + x)` on the input column's original scale. The table
also accepts `log10_percent` for the three PP proportion outcomes only:
`log10(1 + 100x)`, where the original input must be in `[0, 1]`.
Both settings leave the original outcomes in the regression input artifact.
The table does not select estimators, change input paths, or modify producer
artifacts.
The regression suite derives separate analysis columns and uses them only
where the selected outcome or predictor occurs in a formula. Unlisted
variables keep their existing treatment. Descriptive statistics and
statistical matching continue to use original input values.

When a regression model explicitly selects `publication_history_years` or
an aligned mobility share, the regression builder carries the existing
Mobility proxy's `publication_history_years` into the regression input.
The history field is optional for other profiles. The share terms are
derived only for the fitted formula using this span plus one, and their
individual values must not exceed one. Neither the Mobility proxy nor
the default Research-only academic-age column is replaced.

The explicit regression CLI mode `--covariate-influence` reuses the selected
profile's canonical regression input instead of replacing existing model
artifacts. If its input is absent and rebuilding is enabled, it invokes
the configured regression input builder and its existing Mobility
dependency. Existing input presence and schema checks do not imply
freshness. The supplemental CSV, LaTeX, and plot artifacts are owned by
regression under `[regression.outputs].directory / "covariate_influence"`.

Canonical ownership is illustrated by these declarations:

```toml
[data]
article_author_file_path = "data/input/article.parquet"
article_reference_file_path = "data/input/article_reference.parquet"
author_affiliations_file_path = "data/input/author_affiliation.gpkg"

[name_matching.outputs]
directory = "data/slurm/output/name_matching"

[name_disambiguation]
max_workers = 3
same_author_score_threshold = 6.0
possible_author_score_threshold = 3.0
weighted_asjc_min_publications = 8
weighted_asjc_merge_threshold = 8.0

[name_disambiguation.outputs]
directory = "data/slurm/output/name_disambiguation"

[mobility.outputs]
directory = "data/slurm/output/mobility"
```

### Paths, ownership, and contracts

Resolve relative configured paths from the repository root, not the process
working directory. Explicit external absolute paths remain absolute. The
user is responsible for configuring accessible external dataset paths; no
dataset copy or relocation is required by the architecture. The producer owns
each generated artifact and defines its output contract;
consumers read it via that owner's declaration and validate it against the
applicable consumer contract/schema. Validate at meaningful stage boundaries
and preserve additional metadata where the schema permits it.

Keep path resolution, existence, validity, freshness, and execution distinct.
Resolution determines a path; existence checks presence; validity checks the
expected format/schema/contract; freshness asks whether the artifact reflects
current inputs and settings; execution runs a stage. Stale-artifact detection
is absent, and presence or schema validity does not establish freshness.
Automatic dependency execution is triggered only by a missing required generated
artifact; existing artifacts are reused without freshness checks. Missing
external inputs remain errors and never trigger a stage. If a required artifact
is missing while other outputs of its producer already exist, automatic
execution refuses to overwrite the partial output set unless the producer's
explicit overwrite option was supplied.

Preserve scientific reproducibility: configuration/path work must not change
algorithms, thresholds, classifications, statistical methods, randomness, or
output semantics without explicit approval. Record and test approved behavior
changes under the migration gates. The approved decision for
`professor_author_profiles.csv` is that it must never be written to disk; this
is an explicitly approved output behavior change. This records the decision,
not verification of its implementation.

`acib.pipeline.config` resolves external inputs from `[data]` and generated
artifacts from their producing stage's `[stage.outputs].directory`. Path aliases
and legacy duplicate declarations are rejected; stage-specific settings remain
in their respective packages. Disambiguation consumes the configured
name-matching output plus the article-author and citation-edge datasets. It
writes pair, cluster, final-selection, selection-score, text-report, and
JSONL-report artifacts under its single configured output directory. Stage CLIs
ensure their required generated dependencies before execution: disambiguation
ensures matching; mobility ensures matching and disambiguation; regression
ensures mobility when rebuilding its inputs; and statistical matching builds
the regression input when absent (ensuring mobility first). Matching has no
upstream stage dependency. Missing external datasets are reported as errors.
The explicit `run-acib-pipeline` command remains a convenience for the matching
and disambiguation sequence, not a general DAG scheduler.

The disambiguation workflow validates the matcher artifact, prepares canonical
author fields, validates publication-evidence tables and the configured
GeoPackage's affiliation ID, city, and country projection, executes researcher
batches, validates tabular outputs, and persists results. No freshness or stale
artifact detection is performed; an existing artifact is checked only for
presence and schema validity before runner reuse.
Disambiguation uses `surname_preferred` for primary surname evidence and
`given_name_preferred` for given-name evidence, each only when both matched
profiles provide it. Otherwise the existing comparison for that field
applies. These optional fields do not cause a producer rerun.

The Scopus Name Matching artifact may include `affiliation_ids_current_parent`,
an explicit-parent list for current affiliation rows, without a direct-ID
fallback. When original current links can be indexed from the Scopus candidate
CSV, Disambiguation pair scoring and final selection share that evidence and
its GeoPackage-resolved parents. Pair scoring compares like with like and
awards the configured bonus at most once. Final selection treats an original
direct or resolved parent match to a target-university ID as one positive
affiliation criterion; it excludes historical links and publication addresses
from current evidence. Legacy Matching fields are used only when the original
links cannot be indexed, not when an author has no current links in an
available index. The existing final-selection affiliation metadata export is
unchanged. Existing Matching artifacts without the additional column remain
valid.

Disambiguation tabular field names are centralized in
`acib.name_disambiguation.constants`; researcher, author, publication, and
affiliation fields confirmed to have cross-stage meaning come from
`acib.constants` or the existing matching schema constants. Private
implementation columns (for example, cluster sorting helpers) stay local to
their module, while labels and nested report keys remain values rather than
DataFrame schema constants.

## Identifier and validation considerations

The configured researcher input contains 93,855 rows with integral `int64`
`sc_id` values. The Scopus candidate input contains 679,325 rows; its
`author_id` and `affiliation_id` columns are integral `int64`, while nullable
parent-affiliation columns are read as float by pandas by default. Their
observed values are integral and well within exact integer range. The workflow
therefore reads those columns as text and parses them directly to `Int64`,
avoiding precision loss. It does not coerce the original researcher metadata.

Pandera validation adds a pass over each input frame and the final output.
Validation is limited to declared contract columns; `strict = False` preserves
additional columns. The Scopus author file is large, so validation is kept to
these stage boundaries and is not repeated on intermediate frames.

### Statistical-matching dependency and artifacts

Statistical matching is explicitly invoked with
`scripts/statistical_matching_analysis.py`, `statistical-matching-analysis`, or
`python -m acib.statistical_matching`. Its sole input is
`regression.outputs.regression_input`; it has no local input path and ensures
that regression's input artifact exists before running (building that artifact
without fitting regression models when absent). The ordered selected subset is
`[statistical_matching].outcomes`; outcome family and label come only from
`[regression.outcome_metadata]`. Nine CSV artifacts and `matching_formulas`
derive from `[statistical_matching.outputs].directory` and producer-owned
filename constants. LaTeX and plot files retain source filenames under
`directory / "latex"` and `directory / "plots"`. The plot utility reads these
canonical artifacts. Presence
and schema checks do not establish freshness.

The nine configured CSV artifacts are `balance_summary`, `covariate_balance`,
`outcome_effects_long`, `adjusted_outcome_means`, `outcome_effects_wide`,
`outcome_standard_errors_wide`, `method_diagnostics`, `propensity_scores`, and
`propensity_scores_by_method`. The LaTeX collection conditionally contains
`matching_results_relative.tex` and `matching_results_absolute.tex`; the plots
collection contains the balance and propensity figures, plus
`absolute_outcome_effects.png` when absolute outcomes are selected.

Matching validates dynamically configured treatment, covariates, and outcomes
and retains extra regression columns. It preserves current-source PSM, IPTW,
CEM, and entropy-balancing rules; balance diagnostics use the original pooled
within-group population SD and expand selected field/domain share families.
Outcome models use weighted least squares and configured robust covariance,
with separate relative/absolute LaTeX tables, PP-only percentage scaling, and
an absolute-outcome plot. Shared inbreeding/outcome/academic-age/year and
field/domain share fields are centralized in `acib.constants`.
