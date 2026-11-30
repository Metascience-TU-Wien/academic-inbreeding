# Migration plan and results

## Targeted P4 matching verification — Name Matching Phase 4

- Follow-up full-data audit report and CSV evidence are in
  `reports/name_matching_p4_full_comparison/`. The P3-corrected baseline and
  current implementation used the same configured inputs. P0–P3 resolved
  pair sets and priorities are unchanged; there are 12 new P4 pairs, 160
  removed P4 pairs, zero retained-pair priority changes, one researcher
  gaining coverage, and 60 losing all resolved candidates. The report records
  per-pair audit fields and identifies a possible false negative for
  `(sc_id=70758, author_id=56727702300)` for review.
- A second full integration-suite run completed with 26 passed and one
  unrelated statistical-matching fixture failure: the fixture omits required
  `n_coauthors_50`. The name-matching stage tests and name-matching workflow
  integration test passed; no statistical-matching files were changed.
- Migrated the source name-matching stage tests and added focused P4 regressions
  for exact metadata-artifact reconstruction, constrained surname changes,
  full-given-name overlap rejection, and protected false positives.
- Verification commands:
  - `uv run pytest tests/name_matching/ -q` — 368 passed.
  - `uv run pytest tests/integration/test_name_matching_workflow.py -q` — 5 passed.
  - `uv run ruff check src/acib/common/names.py src/acib/name_matching/matching.py tests/name_matching/test_matching.py` — passed.
  - `uv run pre-commit run --files src/acib/common/names.py src/acib/name_matching/matching.py tests/name_matching/test_matching.py` — passed, including Flake8, Black, mypy, and isort.
- The name-matching and workflow tests emitted three existing pandas
  `FutureWarning`s about concatenation with empty entries; no test failures
  occurred.
- Ran a controlled full-data comparison with the same configured inputs
  (`config/pipeline_v2_asjc_fix.toml`, 93,855 researcher rows and 679,324
  candidate author rows). The baseline retained current P3 `names_match`
  behavior but restored the prior P4 matching functions; pipeline outputs were
  captured under `/tmp/opencode`, not written to configured production output
  locations. Baseline: 38,695 resolved pairs. Updated: 38,547. Pair-level
  comparison: 38,535 retained, 160 removed, and 12 added; all 12 additions
  were at priority 4, and retained pairs had no priority changes.
- The 12 added priority-4 pairs were `sc_id` 4198, 21760, 29326, 39741, 40230,
  49622, 51138, 68664, 68731, 70073, 74463, and 79436. The requested
  non-recovery cases 30643, 34715, and 73749 have the same resolved pairs and
  priorities as baseline. The removed pairs are full-data behavioral changes
  from the approved P4 name-compatibility safeguard; per-pair results are in
  `/tmp/opencode/name_matching_p4_baseline.csv` and
  `/tmp/opencode/name_matching_p4_updated.csv`.
- Comparison limitations: the run used the configured research datasets and
  compared resolved `(sc_id, author_id)` pairs and priority, not intermediate
  candidate sets or byte-for-byte output files. Full-data run warnings included
  mixed CSV column types and pandas concatenation with empty entries.

## Targeted P4 recall and precision updates — Name Matching Phase 3

- User-approved Phase 3 changes: P4 compound matching now checks first
  full-given-name compatibility after field-shift alignment. Explicit P4
  aliases and reordered complete given-name sets remain eligible; a shared
  later name cannot by itself bridge conflicting full first names.
- Added a separate P4 surname-field artifact rule, without changing the
  existing metadata-artifact set or normalization behavior. It accepts only
  one recognized artifact surname followed by the researcher's complete
  given-name tokens and surname tokens, in that exact order.
- Added three constrained P4 surname reconstructions: exact fused compound
  surname with a complete shifted given-name component; one `rn`/`m`
  transcription substitution with every other surname and ordered given-name
  token identical; and a single `de`/`den` particle difference with all other
  surname and given-name tokens identical. No generic fuzzy surname matching
  was added. Cases `30643`, `34715`, and `73749` remain out of scope and are
  intended to remain rejected.
- The P3 safeguard, P0–P3 logic, priority ordering, inputs, downstream
  disambiguation, and generated pipeline outputs were not changed. The
  Paul–Vernant and Paul–Squifflet candidates remain protected by the existing
  P3 surname-accounting check.
- Phase 3 implementation is complete. Ruff and all applicable pre-commit
  hooks, including Flake8, Black, isort, and mypy, passed for the modified
  source files. No tests or controlled full-dataset comparison were run;
  both are reserved for separately approved Phase 4.

## P3 relocated-surname false-positive correction — Name Matching

- User-approved behavior change: P3 name matching now requires every
  substantive surname token in an explicit candidate surname-first name to be
  accounted for in the corresponding researcher name. The relocated-surname
  scorer enforces complete token coverage rather than allowing a compatible
  token to obscure an unexplained substantive surname component.
- This is deliberately directional: the matching API treats the first name as
  the researcher and the second as the candidate. P0, P1, P2, P4, inputs, and
  disambiguation scoring are unchanged. The change rejects the confirmed
  Paul–Vernant and Paul–Squifflet cases while retaining the tested researcher-
  to-candidate surname-transposition and compound-surname cases.
- Disambiguation audit: `score_surname_evidence` detects incompatible
  normalized surnames, but `_ENABLE_SURNAME_CONFLICT_BLOCKER` is false in the
  current behavior, so `surname_conflict` contributes 0 points rather than a
  negative blocker. This is unchanged; no disambiguation scoring modification
  is included in this correction.
- Controlled full-dataset comparison used the same unchanged inputs and
  `pipeline_v2_asjc_fix.toml` for both runs (93,855 researchers; 679,324
  candidate-affiliation rows; 1,695 researchers skipped due to existing
  Scopus IDs). Baseline output contained 38,825 rows and 32,475 researchers
  with candidate coverage; corrected output contained 38,695 rows and 32,438
  covered researchers. Of 393 baseline P3 pairs no longer at P3, 263 remain as
  P4 matches; 130 researcher-author pairs are absent from the corrected final
  output. No distinct author pair was newly introduced. Thirty-seven
  researchers lose all candidate coverage. The pair-level changes are recorded
  in `reports/name_matching_p3_candidate_changes.csv` (393 rows: 263 P3-to-P4
  reclassifications and 130 removals).
- `sc_id=35196` now has only `author_id=56118749200` (priority 2); the
  Vernant (`7102953298`) and Squifflet (`10044078300`) profiles are rejected.
  No input data, P0/P1/P2/P4 implementation, or disambiguation scoring was
  changed.
- Verification: `uv run pytest tests/name_matching/ -q`: 333 passed, 3
  pre-existing pandas FutureWarnings. `uv run pytest
  tests/integration/test_name_matching_workflow.py -q`: 5 passed, 2
  pre-existing pandas FutureWarnings. Ruff passed for the modified
  implementation and tests. Mypy passed through the project's pre-commit hook;
  direct `uv run mypy` is unavailable because the environment has no `mypy`
  executable.

## Author-affiliation mobility in M9 — Regression Phase 2

- Explicitly approved scientific change: Model 9's reference terms now use
  `n_author_away_years_domestic` and `n_author_away_years_abroad`, derived from
  the focal author's own affiliation-country metadata. `m9`, `m9_reference`,
  and `m9_log_robustness` inherit these observed-year terms.
- `m9_period` now uses
  `n_author_away_years_domestic_period` and
  `n_author_away_years_abroad_period`. These replace, rather than accompany,
  the observed author-specific mobility terms in that specification.
- All four author-specific columns are carried from the canonical
  `mobility.outputs.author_inbreeding_proxy` artifact into Regression's
  researcher-level input and validated as nonnegative integers. The existing
  publication-country mobility fields remain in that input and unchanged.
  M1–M8 and M10 retain their existing terms. No TOML paths or output paths are
  added.
- Model coefficient rows and the M9-based descriptive-statistics table identify
  the author-affiliation source in their labels, distinguishing them from
  publication-country mobility terms that remain in other models. The dedicated
  `performance_without_international_mobility.tex` remains based on M10 only.
- Existing Mobility proxy artifacts without the four author-specific columns
  fail the Regression input contract when inputs are rebuilt; rerun Mobility
  explicitly before rebuilding Regression. Existing Regression input artifacts
  without the new columns fail validation when reused. No freshness detection
  or automatic replacement of present artifacts is implemented.
- Phase 2 implementation is complete. Ruff and all applicable pre-commit hooks
  passed, including Flake8, Black, isort, and mypy. No tests were modified or run
  in Phase 2.
- Phase 4: updated Regression tests for the new required input fields, model
  terms, aggregation validation, and coefficient/descriptive LaTeX labels.
  `uv run pytest tests/regression/ -q`: 125 passed, 2 existing statsmodels
  runtime warnings. `uv run pytest tests/integration/test_regression_outputs.py
  -q`: 8 passed. Ruff passed for Regression source and tests. Mypy passed via
  `uv run pre-commit run mypy --files src/acib/regression tests/regression
  tests/integration/test_regression_outputs.py`; standalone `uv run mypy
  src/acib/regression` was unavailable because the project environment has no
  `mypy` executable.
- Broader `uv run pytest tests/integration/ -q`: 26 passed, 1 failed in the
  unrelated Statistical Matching workflow test
  `test_workflow_runs_from_toml_without_regression_upstream_execution`, whose
  fixture lacks the already-required `n_coauthors_50` column. No changes were
  made to Statistical Matching. Two existing Name Matching pandas
  `FutureWarning`s also occurred. No direct source-vs-target regression run was
  possible because the original Regression implementation is absent.

## Author-affiliation mobility measures — Mobility Phase 2

- Approved addition: four producer fields distinguish observed and
  publication-inferred domestic/abroad away years using the focal author's own
  affiliation-country metadata:
  `n_author_away_years_domestic`,
  `n_author_away_years_abroad`,
  `n_author_away_years_domestic_period`, and
  `n_author_away_years_abroad_period`.
- The author-specific measures use `country` from the Mobility affiliation
  metadata joined to the focal author's affiliation rows. They do not use the
  publication-level `affiliation_country` union. The existing home-institution
  rule remains: a publication with a home institution is not an away
  publication, including a home/foreign co-affiliation. Austria remains the
  domestic reference country. A publication with multiple focal-author
  affiliations is classified abroad if any known focal-author affiliation is
  outside Austria; it is classified domestic only when Austria is present and
  no foreign country is present. Missing country metadata supplies neither
  domestic nor abroad evidence.
- Period fields apply the existing bounded interpolation algorithm to the new
  author-specific observed years. Home evidence and observed mobility of the
  opposite type interrupt interpolation. No extrapolation occurs before or
  after observed endpoints. These remain publication-based affiliation proxies,
  not evidence of physical residence or work location between publications.
- Existing publication-country fields and classifications remain unchanged.
  Regression continues consuming the existing fields; this addition does not
  change M9, M10, regression inputs, TOML configuration, or existing output
  paths. The four new fields are part of the Mobility author-proxy producer
  contract. Regression does not use them; its derived consumer contract allows
  them to be absent so existing compatible Mobility artifacts remain consumable.
- Phase 2 implementation and scope-limited Ruff checks are complete. Ruff
  passed for the changed Mobility modules. Standalone mypy was attempted but
  could not start because the executable is unavailable in the `uv` environment.
  Standalone mypy remains unavailable; the configured pre-commit mypy hook passed.
- Phase 4 added Mobility tests proving that focal-author country metadata can
  classify a publication differently from its publication-level country,
  author-specific period interpolation and missing-country behavior. The
  Mobility output-schema test validates presence and nonnegative integer values
  for all four fields. The Mobility workflow integration verifies persistence
  and that Regression's consumer contract remains compatible with proxies
  containing the new fields; Regression also continues to accept legacy proxies
  without the unused author-specific fields.
- `uv run pytest tests/mobility/ tests/integration/test_mobility_workflow.py
  tests/pipeline/test_dependencies.py tests/regression/test_mobility_period.py
  -q`: **112 passed**, with four existing multiprocessing fork deprecation
  warnings. This covers Mobility algorithms and contracts, persisted outputs,
  stage dependency behavior, and the existing Regression mobility consumer
  contract.
- Ruff and all applicable pre-commit hooks passed, including Flake8, Black,
  isort, and the configured mypy hook. Standalone `uv run mypy` cannot start
  because its executable is unavailable.
- The original repository contains Mobility behavior tests but no importable
  Mobility implementation. Therefore source-versus-target execution was
  unavailable. Regression coverage verifies that the original
  publication-country measures remain unchanged when they disagree with the
  new author-affiliation-country measures; no full-research-dataset comparison
  was run.

## Publication-inferred international-away periods — Mobility Phase 2

- Approved Mobility-stage scope adds the producer-side field
  `n_away_years_abroad_period`. The existing `n_away_years_abroad` measure
  remains publication-year based. The existing publication-level away and
  away-abroad classification is evaluated once and reused; its classification
  rules, EID deduplication, date handling, subtype filtering, and existing
  output value are preserved.
- The user subsequently approved the analogous
  `n_away_years_domestic_period` measure. It starts with the years counted by
  the existing `n_away_years_domestic`; it fills only between consecutive
  observed domestic-away years. Home-affiliation or international-away
  publication evidence interrupts a candidate interval, including its endpoint
  years. The original domestic calculation remains unchanged.
- The period measure starts with all observed international-away publication
  years. It fills calendar years only between consecutive such years and only
  when no intervening year has evidence of a home-affiliation publication or a
  domestic-only away publication. Either type of evidence interrupts the span,
  including when it occurs in an endpoint year that also has a distinct
  international-away publication. A year with missing/invalid affiliation
  data does not itself provide international evidence. There is no extrapolation
  before or after observed away years.
- The configured article dataset is the observation window. No new TOML
  parameters are added. The resulting years are consequently bounded by
  observed international-away endpoints in that dataset.
- Both period measures infer continuity, not verified physical presence abroad
  or domestic mobility during publication-free years. A researcher may have
  moved during those intervals without publishing; the existing observed-year
  measures remain available without this interpolation assumption.
- This phase changes only Mobility's producer calculation, output field
  constant, and producer artifact contract. Regression input/model/table work
  is deferred to its separate stage phase. The approved future Regression
  design is an additional `m9_period` alternative with separate artifacts;
  default M9 remains the reference, and a controlled comparison must precede
  any proposed default change.
- Phase 4 added focused tests for publication-free interpolation, home and
  domestic interruptions, mixed same-year evidence, co-affiliated
  home/foreign papers, duplicate EIDs/affiliations, missing evidence, bounded
  endpoints, and both period measures being at least their corresponding
  observed-year measures. The artifact schema requires both period fields to
  be nonnegative integers; a Mobility workflow test verifies persisted values
  and dtypes.
- `uv run pytest tests/mobility/ -q`: **96 passed**, with four existing
  multiprocessing fork deprecation warnings. `uv run pytest
  tests/integration/test_mobility_workflow.py -q`: **2 passed**. Ruff and all
  applicable pre-commit hooks, including mypy, passed. Standalone `uv run
  mypy` remains unavailable.
- The original source test for observed away years was inspected. It could not
  be executed against the source repository because the imported
  `nmp.mobility.inbreeding` implementation is absent; the corresponding
  observed-year behavior remains covered by the migrated target test. The
  configured full-data in-memory Mobility check was explicitly stopped before
  author-chunk processing completed. It produced no complete-dataset invariant
  results and wrote no configured artifacts.

## Regression period-based mobility alternative — Phase 2

- Approved addition: Regression input carries both
  `n_away_years_domestic_period` and `n_away_years_abroad_period`, while
  preserving the corresponding observed-year fields. The input contract requires
  both period fields as nonnegative integers. Rebuilding uses the existing
  Mobility author-proxy producer artifact; no duplicate TOML path or config
  field was added. Existing Mobility artifacts lacking the producer fields fail
  schema validation; existing artifacts are not freshness-checked or
  automatically replaced when present.
- Added `m9_period` as an alternative to default M9. It replaces both observed
  mobility terms with their corresponding period measures and preserves the
  remaining M9 terms. Default M9's formula and identifier remain unchanged.
  Both observed and period versions of a mobility measure are not included
  together in `m9_period`.
- Dedicated coefficient, fit-statistics, formula, and summary artifacts are
  derived under the configured Regression output directory; the period model's
  LaTeX table has its own filename under the existing LaTeX output directory.
  Existing aggregate model artifacts also report the added alternative so the
  model remains visible for comparison. No output directory or TOML key was
  added. The LaTeX mobility row uses the exact label “International mobility”;
  the table note explains period inference and the lack of extrapolation.
- The source repository contains Regression tests, the input-build script, and
  TOML configuration but no Regression implementation package. Therefore its
  tests/configuration can inform interface expectations, but direct
  source-implementation comparison is unavailable.
- Phase 2 implementation and static checks are complete: Ruff passed, and
  `uv run pre-commit run --files ...` passed all applicable hooks, including its
  mypy hook. Standalone `uv run mypy` could not start because the executable is
  unavailable. No tests were added, migrated, or run in Phase 2.

### Phase 4 — Regression period-based mobility verification

- Added `tests/regression/test_mobility_period.py` for preservation of observed
  mobility input values, M9-period term substitution, Mobility and Regression
  input contracts, nonnegative/integer validation, and distinct coefficient,
  fit-statistics, formula, summary, and LaTeX outputs. The LaTeX test verifies
  the exact international-mobility label and period-inference note. Existing
  Regression fixtures were updated to represent the now-required Mobility
  producer fields; no other stage's tests were changed.
- `uv run pytest tests/regression/ -q`: **122 passed**, with two existing
  statsmodels ZINB runtime warnings.
- `uv run pytest tests/integration/test_regression_outputs.py
  tests/integration/test_stage_output_directories.py
  tests/pipeline/test_dependencies.py -q`: **17 passed**. This covers explicit
  Regression CLI/config behavior, output-directory ownership, and the existing
  dependency behavior that ensures Mobility when Regression rebuilds inputs.
- Full `uv run pytest tests/integration/ -q`: **26 passed, 1 failed**. The
  unrelated Statistical Matching workflow test
  `test_workflow_runs_from_toml_without_regression_upstream_execution` supplies
  an input missing its required `n_coauthors_50` column. This failure is outside
  the Regression changes; no Statistical Matching files or tests were changed.
- The source Regression test module was inspected read-only. Collection could
  not proceed because `scripts.run_regressions` is absent; `src/nmp/regression`
  contains cached bytecode but no Python implementation files. Thus direct
  source-versus-target fitting/output comparison was unavailable. The target
  tests verify unchanged default M1–M10 registry and M9 terms against the
  original test expectations, plus the approved additive alternative on
  deterministic synthetic data. No full research-dataset comparison was run.
- Ruff passed. All applicable pre-commit hooks passed, including the mypy hook;
  standalone `uv run mypy` remains unavailable. No generated research outputs
  were written.

## Regression formula-driven LaTeX coefficient rows — Phase 2

- Approved scope: render coefficient rows from the terms of each fitted
  `RegressionModelSpec`, rather than emitting fixed coefficient rows regardless
  of formula membership. In a single-model table, only included terms are
  rendered. In a comparison table, rows are the ordered union of included
  terms; models without a union term retain the existing unavailable-value
  marker.
- The regression suite passes its configured fitted model IDs to the general
  model-comparison renderers, so adding a specification such as `m11` to
  `PAPER_REGRESSION_MODEL_TERMS` also includes it in general model-comparison
  tables. Existing M9 and M10-specialized reports remain specialized.
- Known predictor labels and ordering are retained. Additional fitted terms
  receive a readable fallback label derived from the formula term. Dynamic
  field-share expansions continue to use the existing compact share-control
  rows rather than being expanded into unrelated coefficient labels.
- This necessarily removes placeholder `--` coefficient rows for omitted
  terms in single-model tables. It also displays any active model term that a
  previous fixed LaTeX row list did not show. Table typography, headers,
  estimate formatting, and inference semantics are unchanged. Model formulas,
  input artifacts, model fitting, scientific methods, and schemas are
  unchanged.
- Formula-term and coefficient names used by the renderer are imported from
  `acib.regression.constants` (including shared source-field constants), rather
  than repeating their string values in the LaTeX module. Variable construction
  remains in Regression input preparation; it is intentionally distinct from
  the per-model inclusion list in `PAPER_REGRESSION_MODEL_TERMS`.
- Implementation touched `src/acib/regression/constants.py`,
  `src/acib/regression/latex.py`, and `src/acib/regression/suite.py`. No
  regression inputs, TOML configuration, generated artifacts, fitting
  functions, or scientific calculations were changed.
- Phase 4 added coverage for model-specific omitted rows, union rows in model
  comparisons, M11 discovery, and the no-placeholder behavior in a comparison
  where none of the models specifies inbreeding. `uv run pytest
  tests/regression/ -q`: **117 passed**, with two existing statsmodels ZINB
  runtime warnings.
- The original repository's regression Python implementation is absent (only
  regression tests and cached bytecode remain). Its source tests were inspected
  read-only and confirm the default M1–M10 model IDs and formula-term
  expectations; its implementation could not be executed for a numerical or
  LaTeX-output comparison. Regression fitting and numerical output code were
  not changed. No full research-dataset rerun was performed.

## P4 full-name surname metadata and academic-title experiment

- The approved Rule A adds a P4-only fallback for a candidate surname field
  whose normalized ordered tokens exactly equal all fully spelled researcher
  given-name tokens followed by all surname tokens. It requires exactly one
  token in the candidate given-name field, drawn from the separately controlled
  `_METADATA_ARTIFACTS = {"and", "und", "wien"}` set. It does not normalize
  away these tokens elsewhere, permit extra or partial name components, or
  change earlier priorities.
- The controlled comparison used the established 38,821-pair output as
  baseline, the same `config/pipeline_v2_asjc_fix.toml`, 679,325 Scopus author
  rows, and the same researcher input with task exemptions. Rule A produced
  38,823 pairs: two added, none removed, unchanged accepted 38,821; priority
  counts P0–P4 changed from 1,692 / 25,150 / 3,595 / 4,240 / 4,144 to
  1,692 / 25,150 / 3,595 / 4,240 / 4,146. Researcher coverage remained
  32,473; no retained priority changed.
- Rule A's complete additions are P4:
  `sc_id=70391`, researcher `sihn, wilfried`, author
  `57208735938`, `wilfried sihn, and`; and `sc_id=82670`, researcher
  `lutter, christina`, author `60021514900`, `christina lutter, wien`.
  Both satisfy exact token order and have exactly one recognized artifact
  token. No potential full-name merge, extra token, or surname mismatch is
  present in these pairs. The source profile context was not treated as proof
  of identity.
- Rule B was evaluated separately as an experiment using `_ACADEMIC_TITLE_TOKENS`
  containing only `md`, with exact surname and positional initials. Relative
  to Rule A it added one P4 pair and removed none; its output had 38,824 pairs.
  The sole addition was `sc_id=32306`, researcher `sorantin, erich`, author
  `58499311300`, `sorantin, md e`. This is suspicious and the rule is not kept:
  the candidate has only a 2023 publication, no structured name variants, and
  broad Materials Science/Computer Science/Engineering subject areas. It
  shares a surname and a single initial with the researcher, while the source
  contains several distinct Sorantin profiles; the researcher already has a
  separate strong P2 match. Affiliation similarity does not resolve the
  identity ambiguity. Accordingly Rule B, its constant, and its acceptance
  tests were removed; the requested title case remains unresolved.
- Across baseline to Rule A+B, three pairs were added and none removed;
  P0–P3, coverage, and retained priorities were unchanged. The full Rule B
  addition audit is saved at
  `tmp/p4_metadata_title_audit/rule_b_new_pairs.csv`. Rule A's full output is
  `rule_a.csv`; the experimental output is `rule_a_b.csv`. Final behavior is
  Rule A only. Rejected researcher-author combinations are not materialized
  by the stage output, so no exact count of unchanged rejected combinations
  is asserted; the comparison verifies zero previously accepted pairs lost.
- Regression cases for the retained Rule A use synthetic names, including
  exact-order positives and extra-token, conflicting-name, and incorrect-
  surname negatives. The title experiment's required positive and negatives
  were checked separately; it was excluded from final code after the dataset
  audit identified an ambiguous single-initial candidate.

## P4 positional initials and leading-conjunction contamination

- Approved P4-only additions accept exact-position given-name abbreviations
  when punctuation explicitly signals abbreviated source tokens, and accept a
  leading `and`/`und` only before a complete sequence of positional single-
  character initials. Both require exact normalized surname equality and
  check every given-name component; no normalization, P0–P3, aliases,
  disambiguation, or input data changed.
- `tmp/p4_structural_metadata_audit/baseline.csv` was captured before the
  implementation with `config/pipeline_v2_asjc_fix.toml`, 679,325 candidate
  author rows, and the controlled researcher input excluding the designated
  task exemptions. It contained 38,819 candidate pairs. After the change,
  `after.csv` contained 38,821 pairs: two added and none removed. P0–P3 sets
  and counts are identical; P4 rose from 4,142 to 4,144. No retained pair
  changed priority, and researcher coverage did not change.
- The two additions are `urban, ernst christian` → `urban, e ch` and
  `melenk, jens markus` → `melenk, and j m`, both P4. The former's Scopus
  affiliation parent matches the researcher's university parent; the latter
  has matching TU Wien and institute affiliation data. Both have a one-year
  publication range and no structured name variants, so these are plausible
  candidates rather than identity determinations. The three explicitly
  deferred Sorantin, Sihn, and Lutter structures were not introduced by these
  rules.
- Pair audits are saved as
  `tmp/p4_structural_metadata_audit/newly_accepted_candidates.csv` (including
  the acceptance reason) and `newly_rejected_candidates.csv` (empty).
  Regression tests use anonymized synthetic names; the real examples were
  checked separately against the controlled full-stage outputs.

## Additional explicit given-name aliases

- The user approved symmetric configured aliases `Uve`/`Uwe` and
  `Urbaan`/`Urbanus` in `_GIVEN_NAME_ALIASES`. These are general given-name
  equivalences, not person- or identifier-specific exceptions.
- The aliases apply only when `enable_given_name_aliases` is enabled (the
  matching-stage default is enabled). They therefore can add name candidates
  wherever the alias-aware name matcher is used; they do not alter
  disambiguation scoring, which calls the shared compatibility function with
  aliases disabled.
- Stage regression tests and a full candidate comparison for these two new
  aliases remain pending separate Phase 4 approval. No research output was
  regenerated for this change.

## P4 structural name-component shift

- Approved P4-only fallback handles the specific Scopus field-shift pattern:
  the exact ordered researcher surname tokens followed immediately by the
  researcher's first fully spelled given name must occur at the start of the
  Scopus given-name component. Every Scopus surname token must be in the
  separate, P4-local given-name-role registry, currently `bernadette` and
  `johann`.
- The role registry only supports interpreting those displaced Scopus surname
  tokens as plausible given names; it does not establish name equivalence.
  Remaining Scopus given-name tokens must align with the researcher's full
  given names or their initials under existing matching rules. Unknown
  displaced surname tokens, out-of-order/partial token alignment, and
  conflicting reconstructed full given names are rejected. The registry is
  explicit and is not expanded from corpus frequencies.
- The fallback runs only after the existing P4 compound and structured-variant
  rules reject a pair. It does not change the existing alias dictionaries,
  normalization, P0–P3, priority ordering, input data, output schema, or
  downstream disambiguation.
- Phase 4 added focused regression cases for both approved positive structures,
  the previously specified unsupported surname-role tokens, partial and
  out-of-order alignments, and conflicting given names. The target
  Steinbichler/Teresa and Domig/Konrad pairs are accepted at P4; all tested
  negative cases remain rejected.
- The controlled full-data comparison used
  `config/pipeline_v2_asjc_fix.toml`, the same 679,325 candidate-author rows,
  and the same researcher input excluding the three designated records.
  Baseline: **38,817** unique pairs (P0–P4:
  **1,692 / 25,150 / 3,595 / 4,240 / 4,140**). After: **38,819** pairs
  (**2 added, 0 removed**; P0–P3 counts unchanged, P4 **4,142**). Retained
  pairs kept their priorities. The only additions were the intended P4
  candidates `steinbichler, teresa` → `bernadette, steinbichler teresa` and
  `domig, konrad` → `johann, domig konrad`. Comparison files:
  `tmp/name_matching_structural_shift_audit/baseline_current.csv` and
  `tmp/name_matching_structural_shift_audit/after_p4.csv`.
- Verification: `uv run pytest tests/name_matching/ -q` (**251 passed**),
  `uv run pytest tests/integration/test_name_matching_workflow.py -q`
  (**5 passed**), and focused component-shift tests (**28 passed**).
  Full-suite `uv run pytest -q`: **599 passed, 3 failed** in unrelated
  statistical-matching tests because their inputs lack `n_coauthors_50`.
  Ruff and pre-commit passed, including its mypy hook. Standalone `uv run
  mypy` remains unavailable because the executable is not installed in the
  environment. The full comparison emitted the existing mixed-type CSV
  `DtypeWarning` and pandas concatenation `FutureWarning`.

## P3/P4 false-negative investigation — Phase 2

- Approved behavior change is limited to candidate generation: P4 now considers
  structured Scopus name variants only when the first given-name token is fully
  spelled and agrees with the researcher's first given-name token, then applies
  the existing compound matcher and surname checks. Initial-only variants and a
  match to a later/middle given-name token are not sufficient evidence. A
  conflicting fully spelled first name in the primary Scopus display also blocks
  use of the variant.
- P4 also permits one constrained component realignment: the researcher's first
  fully spelled given-name token may be misplaced at an edge of the candidate's
  compound surname, provided removing it leaves a compatible surname. A later
  researcher given-name token cannot satisfy this rule. Existing
  incompatible-full-given-name rejection still applies, and initials do not
  override that conflict. No unrestricted token overlap, fuzzy-threshold
  reduction, identifier exception, researcher-input edit, or downstream
  disambiguation change was introduced.
- P0–P3 and priority ordering are unchanged. This produces candidate matches;
  it does not establish person identity. Eight of the 11 requested positives
  were recovered at P4. Three remain unresolved because their presented
  component structures do not permit a constrained alignment and no usable
  full-name variant is available. The three additional spelling/metadata
  examples and all 13 incomplete-name cases remain rejected.
- Ruff passed on both changed Python modules. The standalone `uv run mypy`
  invocation could not start because the executable is unavailable; the
  repository's applicable pre-commit hooks passed, including its mypy hook.
- Phase 4 added anonymized, symmetric P4 realignment tests, structured-variant
  tests, conflicting-primary-name and middle-name negative controls, and
  alias-enabled/disabled cases. `uv run pytest tests/name_matching/ -q`:
  **223 passed**, with three existing pandas concatenation `FutureWarning`s.
- The controlled comparison used `config/pipeline_v2_asjc_fix.toml`, 679,325
  candidate-author rows, and the same 93,852 researcher rows in both runs.
  The three user-excluded records were omitted from the temporary comparison
  input; no source input or configured output artifact was modified. Unique
  `(sc_id, author_id)` candidates increased from **38,801 to 38,815** (**14
  added, 0 removed**); candidate coverage rose from 32,464 to 32,472 researchers
  (**8 gained, 0 lost all coverage**). All additions were P4; P0–P3 remained
  unchanged (1,692 / 25,150 / 3,595 / 4,240), while P4 rose from 4,124 to 4,138.
  No retained pair changed priority.
- Of the 14 additions, 9 used a full-name variant whose first given name
  matched the researcher while not conflicting with a fully spelled primary
  first name; 5 used the
  constrained first-given-name-at-surname-edge realignment. These remain
  candidates, not identity determinations. The added variants may still reflect
  profile-level name aggregation, and component realignment can produce
  ambiguous candidates; downstream disambiguation remains necessary. One
  variant-based addition relies on a one-document given-name variant and a
  surname subset, so it is especially appropriate for manual identity review.
- The requested protected negatives, the three additional plausible cases, and
  all 13 incomplete-name pairs remained absent from accepted results. Full
  comparison files are under
  `tmp/name_matching_false_negative_kyyg8cf1/`: `newly_accepted_candidates.csv`,
  `newly_rejected_candidates.csv`, `all_candidate_comparison.csv`, and
  `summary.csv`. The run emitted the existing mixed-type CSV `DtypeWarning` and
  pandas concatenation `FutureWarning`.

## P4 compound given-name recall — Phase 2

- Approved P4-only behavior improvement: keep the full-given-name safeguard
  and required surname compatibility, while recognizing controlled initial-plus-
  token joins, explicitly documented given-name variants, and one-edit spelling
  variations for full tokens of at least four characters with the same initial.
- P4 variants are kept separate from `given_name_compatible()` and its existing
  opt-in alias semantics. They are applied only by `compound_match()`, the P4
  compound matcher. A variant match still requires compatible surnames; initials
  alone cannot satisfy the full-name safeguard. No researcher or author IDs,
  priority rules, P0–P3 matchers, or public function signatures change.
- `_GIVEN_NAME_ALIASES` and fused-name expansion are conditional on
  `enable_given_name_aliases`; `_P4_GIVEN_NAME_VARIANTS` is currently an
  unconditional P4-only rule. In the standard pipeline configuration, the flag
  defaults to `true`.
- Generic one-edit tolerance now excludes a final-character insertion,
  deletion, or substitution. Explicit P4 variants and configured aliases are
  checked separately and are not subject to that positional restriction. The
  P4 variant lookup checks both dictionary directions, so a documented
  relationship remains symmetric even if represented by a single mapping.
- The explicit P4 variant list currently covers Chris/Christopher,
  Dieter/Dietrich, Ellen/Eleonora, Hans/Johann, and Emeric/Emery. Token joining
  is limited to an initial followed by a full token. Spelling tolerance is
  limited to one insertion, deletion, or substitution, a minimum token length
  of four, and a matching first character; it is not a general fuzzy threshold.
- Phase 4 added anonymized, symmetric compound-name cases for all approved
  positive and protected-negative patterns, plus a check that shared
  `given_name_compatible()` behavior remains unchanged.
- `uv run pytest tests/name_matching/ -q`: **138 passed**, with three existing
  pandas concatenation `FutureWarning`s. Ruff and all applicable pre-commit
  hooks, including mypy, passed.
- Direct checks of the ten named positives and five protected negatives passed
  in both argument orders. All ten positive researcher/candidate-name pairs
  also appeared as newly accepted P4 pairs in the complete-data comparison;
  this verifies name-candidate behavior, not identity for a Scopus author ID.
- Controlled in-memory comparison used the same 93,855 researcher rows,
  679,325 candidate-author rows, and `config/pipeline_v2_asjc_fix.toml` in both
  runs. Against the immediately prior guarded P4 predicate, it found **727
  newly accepted unique `(sc_id, author_id)` pairs**, **no newly rejected
  pairs**, and **263 additional researchers with at least one candidate**.
  P4 increased from 3,803 to 4,530 accepted pairs. P0–P3 candidate sets and
  counts were identical (P0 1,692; P1 25,150; P2 3,595; P3 4,240); no retained
  candidate changed priority. The comparison wrote only temporary CSVs under
  `tmp/p4_variant_controlled_comparison_ef2f9b70/`; configured pipeline
  artifacts were not overwritten.
- The full-data run emitted the existing mixed-type CSV `DtypeWarning` and
  pandas concatenation `FutureWarning`. It was an in-memory before/after
  comparison, not independent identity ground truth.
- The follow-up terminal-edit refinement is implemented in Phase 2;
  regression tests, example verification, and the rerun against the 39,207-pair
  baseline remain pending Phase 4.
- Phase 4 regression coverage exercises both alias-flag settings, symmetric
  alias and P4 variant matching, internal one-character edits, rejected
  terminal-character edits, explicit alias overrides, fused-name expansion,
  and split/merged given-name cases.
- `uv run pytest tests/name_matching/ -q`: **179 passed**, with three existing
  pandas concatenation `FutureWarning`s. Ruff, applicable pre-commit hooks
  (including Black, mypy, and isort), and `git diff --check` passed.
- Controlled comparison used `config/pipeline_v2_asjc_fix.toml` and the same
  researcher and candidate-author inputs as the saved 39,207-candidate
  baseline. It found **38,780** current unique candidates: **0 newly accepted**,
  **427 newly rejected**, and **38,780 retained**. Candidate coverage changed
  from 32,601 to 32,453 researchers: 0 gained coverage and **148 lost all
  candidate coverage**. Of the previous 727 additions, **300 remain accepted**
  and 427 do not.
- All 10 previously recovered positive examples remain accepted at P4. All
  five previously protected negatives and all eight terminal-edit negatives
  remain rejected, symmetrically. P0–P3 candidate sets are exactly unchanged:
  P0 1,692; P1 25,150; P2 3,595; P3 4,240. Every changed pair was P4.
- Complete CSV results are in
  `tmp/p4_terminal_edit_comparison_61547a10/`: `summary.csv`,
  `all_candidate_comparison.csv`, `baseline_accepted_candidates.csv`,
  `current_accepted_candidates.csv`, `newly_accepted_candidates.csv`, and
  `newly_rejected_candidates.csv`. Configured pipeline artifacts were not
  overwritten. The full run emitted the existing mixed-type CSV and pandas
  concatenation warnings; the comparison script also emitted a pandas
  downcasting deprecation warning.
- Follow-up P4 extension: added symmetric P4-only variants for Helmut/Helmuth,
  Philip/Philipp, Susanna/Susanne, and Sophie/Sophia. Maria/Marie is not a
  global alias or dictionary entry; the compound-P4 rule permits that weak
  spelling only alongside independent cross-name initial evidence and
  compatible surnames.
- `uv run pytest tests/name_matching/ -q`: **193 passed**, with three existing
  pandas concatenation `FutureWarning`s. Ruff and all applicable pre-commit
  hooks passed, including Black, mypy, and isort. Standalone `uv run mypy`
  could not run because the executable is unavailable; the pre-commit mypy
  hook passed.
- Controlled comparison against the saved 38,780-candidate result used
  `config/pipeline_v2_asjc_fix.toml` and the same research inputs. It retained
  all 38,780 baseline candidates, added **21**, and rejected **0**, for 38,801
  total. Researcher coverage increased from 32,453 to 32,464 (**11 gained**);
  none lost all candidate coverage. All changes were P4; P0–P3 sets were
  identical (1,692 / 25,150 / 3,595 / 4,240).
- Newly accepted pairs (researcher → candidate) were:
  Sitter Helmut → Helmut(h); Huber Sarah Sophia → Sophie Theresia; Ritter
  Sophie → Sophia; Fischer Philip → Philipp; Horner Susanna → Susanne; Popper
  Helmuth → Helmut; Muhar Susanne → Susanna (two author IDs); Gruber Helmut →
  Helmuth; Haslacher Helmuth → Helmut; Heller Susanna → Susanne; Huber Leah
  Maria → Marie L; Lang Susanna → Susanne; Leonhardt Philip → Philipp; Wedel
  Maja Sophie → Sophia; Ofner Helmut → Helmuth (two author IDs); Weihs Philip
  → Philipp; Schmid Sophia → Katharina Sophie; Gruber Susanne → Susanna; and
  Salzmann Stockl Philipp → Salzmann Philip. Every addition uses one of the
  four explicitly requested variant pairs or the Maria/Marie rule; no generic
  typo-tolerance changes contributed. The single-variant-only compound names
  and the surname-subset case should be treated as candidates for identity
  review, not confirmed matches.
- No unexpected alias-triggered pattern appeared in the new candidate list.
  The comparison cannot establish identity ground truth; additions created by
  explicitly configured equivalences remain possible false positives.
- Complete CSVs are under
  `tmp/p4_given_variant_extension_10c408a6/`: `summary.csv`,
  `all_candidate_comparison.csv`, `baseline_accepted_candidates.csv`,
  `current_accepted_candidates.csv`, `newly_accepted_candidates.csv`, and
  `newly_rejected_candidates.csv`. The in-memory comparison did not overwrite
  configured pipeline artifacts. The run emitted the existing mixed-type CSV
  and pandas concatenation warnings.

## Name-matching fuzzy role-aware comparison — Phase 2

- Approved behavior correction: fuzzy name comparison now parses explicit
  comma-delimited surname/given-name components and considers both outer-token
  partitions for names without commas. It requires compatible evidence in both
  surname and given-name positions, supports swapped order, initials, partial
  middle names, compound-name token overlap, and conservative token spelling
  similarity. Candidate blocking retains initials so such comparisons reach the
  matching predicate.
- This remains candidate matching, not confirmed identity. A shared given name
  alone is insufficient; names with conflicting surnames and no supported
  alternative partition remain unmatched. Existing shared name utilities
  (`normalize_person_name`, `surname_compatible`, and `given_name_compatible`)
  were reviewed; the fuzzy layer uses its own token-level typo scoring because
  those utilities do not implement approximate spelling similarity.
- No configuration, artifact path, output schema, or stage dependency changes.
- Phase 4 added anonymized unit cases for swapped order, relocated trailing
  surnames, spelling variation, initials, partial given names, and explicit
  negative controls. No actual names from the temporary evaluation list are
  stored in repository tests.
- `uv run pytest tests/name_matching/ -q`: **56 passed**, with three existing
  pandas concatenation `FutureWarning`s.
- `uv run pytest tests/integration/test_name_matching_workflow.py -q`:
  **5 passed**, with two existing pandas concatenation `FutureWarning`s.
- Temporary in-memory checks (not saved in the repository) confirmed all eight
  user-designated positive examples and two negative controls. This validates
  those examples only; the proposed 175/205 candidate split has not been
  independently evaluated or calibrated against labeled ground truth.
- Comparison against the original token-set predicate on anonymized fixtures
  showed the approved differences: initials and small spelling variations now
  pass; the constructed false-positive surname/given-name overlap is rejected.
  Other representative accepted cases remain accepted.

## Mobility median coauthors summary — Phase 2

- Approved additive feature: calculate `median_coauthors_per_publication`
  alongside the existing total and mean in Mobility's author summary. Both
  statistics use the same Research-subtype publication rows, unique EIDs, and
  valid publication author counts; per-publication coauthors remain
  `max(unique publication authors - 1, 0)`. Solo publications contribute zero.
- The existing `mean_coauthors_per_publication` and all other Mobility values
  are unchanged. The new nullable field is added to the Mobility author-proxy
  artifact contract; no filenames, paths, configuration, or dependencies
  change. Regression will consume the new field in its separately gated stage
  change.
- This is an approved additive scientific variable. The code change does not
  alter the existing mean or other Mobility calculations.
- Phase 4 verification confirmed the Research-only median, unchanged mean, and
  persisted proxy contract. Regression's separately approved follow-up consumes
  this field; its code and tests are recorded in the Regression median section
  below.

### Phase 4 — Mobility median coauthors verification

- Added tests for the median on distinct EIDs, including solo publications,
  duplicated EIDs, missing EIDs, and invalid author counts. The subtype workflow
  fixture verifies the new median uses Research publications only. The
  configured Mobility workflow verifies the new author-proxy field is
  schema-valid and persisted, while the existing mean remains unchanged.
- `uv run pytest tests/mobility/ -q`: **79 passed**, with four existing
  multiprocessing `fork()` deprecation warnings.
- `uv run pytest tests/integration/test_mobility_workflow.py -q`: **2 passed**.
- Ran the original Mobility mean test read-only with bytecode and pytest-cache
  writes disabled: **1 passed**. The corresponding target test also passed.
  Both assert the original mean value; the new median is separately covered by
  the target tests because the original implementation has no median field.
- Ruff, mypy, applicable pre-commit hooks, and `git diff --check` passed. No
  configured research outputs were regenerated, and no commit was created.

## Regression Research-subtype calculations — Phase 2

- Approved scope: restrict Regression ASJC field/domain shares,
  `n_coauthors_50`/`coauthors_50_reachable`, and `first_year` to Research
  subtypes (`ar`, `cp`, `re`, `ch`, `sh`, `bk`, `dp`). Missing, blank, and
  unlisted subtype values are excluded. Rebuilding requires the `subtype`
  column; absence raises a clear `KeyError`.
- The subtype filter is applied only to these analytical calculations.
  Publication counts, impact/disruption outcomes, Mobility classifications,
  and other Regression variables continue to use the existing unfiltered
  records. Coauthor calculations retain their existing distinct-EID
  denominator, solo-publication inclusion, and pre-impact-filter timing.
- `first_year` is now derived from each researcher’s earliest Research-subtype
  publication evidence (cover date, falling back to publication year where the
  cover date column is absent), rather than Mobility’s unfiltered `first_date`.
  Therefore an existing configured `min_first_year` cutoff uses this Research
  year. Researchers without a usable Research publication year have a missing
  `first_year`; no new cutoff or configuration field is introduced.
- The shared Mobility subtype constants are reused. No artifact path, schema,
  producer dependency, or output filename changes. Existing built Regression
  artifacts reused without rebuilding remain unchanged; there is no stale
  artifact detection.
- Phase 4 is not yet verified. The approved tests will cover subtype
  normalization/exclusion, all three targeted calculations, absent subtype
  errors, unaffected outcomes, contracts, configured producer execution, and
  scientific regression comparisons.

## Regression median coauthors predictor — Phase 2

- Approved behavior change: add `median_coauthors_per_publication` to the
  Regression input using the same field produced by Mobility, retain
  `mean_coauthors_per_publication`, and replace the mean predictor with the
  median in every default model specification that previously used the mean
  (M6–M10, including the M9 reference/robustness forms). M1–M5 are unchanged.
- Mobility's proxy schema permits the additive field for compatibility, while
  `RegressionMobilityAuthorInputSchema` and `RegressionInputOutputSchema`
  require its column and allow its value to be null. Thus a pre-median Mobility
  artifact fails clearly at Regression input validation. There is no freshness
  detection or automatic execution for an existing artifact; users must
  explicitly rerun Mobility, then rebuild Regression input. Existing
  Regression input reused without rebuilding also fails its updated contract.
- The Regression input retains both mean and median. Descriptive reports show
  both; model coefficient labels identify the median. Custom model specs are
  not rewritten automatically and must name `median_coauthors_per_publication`
  to use the new predictor. No TOML keys, canonical paths, output filenames, or
  upstream/downstream dependencies change. Statistical-matching behavior is
  unchanged.
- Phase 4 verification covered default model terms, the generated Regression
  input's preservation of both Mobility statistics, required-field validation,
  descriptive/model labels, and configured workflows that rebuild or reuse
  Regression input.

### Phase 4 — Regression median predictor verification

- `uv run pytest tests/regression/ -q`: **115 passed**. This includes the
  Regression model, plots, schema, subtype, coauthor, and workflow tests.
- `uv run pytest tests/integration/ -q`: **26 passed, 1 failed**. The unrelated
  Statistical Matching workflow fixture
  `test_workflow_runs_from_toml_without_regression_upstream_execution` lacks
  the already-required `n_coauthors_50` column; failure occurs on that schema
  requirement before the median field is involved. The Regression integration
  workflow tests were included and passed.
- The Regression input tests confirm the generated artifact carries through
  distinct mean and median values. Default M1–M5 remain without either
  coauthor-summary term; M6–M10 and both M9 robustness specifications use the
  median. Missing median columns fail the Regression input artifact contract.
  Existing-mean value calculations and statistical estimators are otherwise
  unchanged. The predictor substitution is an approved intentional scientific
  change, so equivalence to original mean-based model coefficients is not
  expected; Phase 4 verifies the specified new term and associated contracts.
- Ruff and mypy passed for Regression source, Regression tests, and the
  Regression integration test file. Pre-commit and `git diff --check` results
  are recorded below after final checks.

### Phase 4 — Regression subtype verification

- Updated existing Regression build fixtures to declare Research subtype
  evidence; the configured build integration fixture now includes `subtype`.
  Added `tests/regression/test_subtypes.py` coverage for normalized Research
  inclusion, Affiliation/unknown/missing exclusion, all three filtered
  calculations, an absent-column error, no Research observations, the
  `min_first_year` cutoff, unaffected publication/impact outcomes, and
  `RegressionInputOutputSchema` validation.
- `uv run pytest tests/regression/ -q`: **114 passed**, with two existing
  statsmodels ZINB runtime warnings.
- Regression dependency/configuration coverage:
  `uv run pytest tests/regression/ tests/pipeline/test_dependencies.py
  tests/integration/test_regression_outputs.py
  tests/integration/test_stage_output_directories.py -q`: **132 passed**
  before final no-Research warning cleanup; after cleanup the combined
  Regression/Mobility command below passed.
- Final focused command:
  `uv run pytest tests/regression/ tests/pipeline/test_dependencies.py
  tests/integration/test_regression_outputs.py
  tests/integration/test_stage_output_directories.py tests/mobility/
  tests/integration/test_mobility_workflow.py -q`: **210 passed**, six
  warnings (two existing statsmodels runtime warnings and four existing
  multiprocessing fork deprecations).
- A source-versus-target comparison on an all-Research synthetic fixture
  matched all **57 common researcher-level output columns**, with dtype
  differences ignored and column order ignored. The subtype-specific expected
  behavior is verified separately; this is not a full research-dataset
  comparison.
- Full `uv run pytest tests/integration/ -q`: **26 passed, 1 failed**. The
  unrelated statistical-matching workflow fixture omits required
  `n_coauthors_50`; no statistical-matching files were changed.

## Mobility article export identifier dtype correction

- Fixed `unique_mobility_article_export` to validate that exported
  `author_ids` are integral and explicitly retain `int64` after record assembly.
  This addresses a Pandera failure where mixed-row assembly inferred
  `float64` for values such as `7004210914.0`; it does not change identifier
  values or scientific calculations.
- Added a targeted Mobility test using floating-point-form integer input to
  verify output values and `int64` dtype. The focused test passed. The complete
  configured in-memory Mobility computation against current input data is
  running without writing configured production outputs; its result will be
  recorded after completion.

## Regression input: coauthor concentration feature — Phases 2 and 4

- Approved feature: add `n_coauthors_50` and `coauthors_50_reachable` to the
  researcher-level regression input. `n_coauthors_50` is zero as a technical
  placeholder when the strict-more-than-50% threshold cannot be reached;
  `coauthors_50_reachable` records that status as 0/1.
- The feature is calculated from all distinct professor-publication EIDs before
  the impact-availability filter. The denominator includes solo-authored
  publications. Publication-author rosters are retained internally during
  input preparation, then omitted from the published professor-article schema.
- Coauthors are ranked once by their original count of distinct shared
  publications, descending, with normalized author ID ascending as the stable
  tie-break. The removal loop accumulates the union of their publications, so
  a publication shared by multiple selected coauthors is counted once. The
  result is the smallest ranked prefix that leaves strictly less than half of
  the full bibliography.
- Both fields are non-nullable in `RegressionInputOutputSchema`; the reachability
  contract permits only 0 and 1. This coding avoids dropping professors with
  predominantly solo-authored publications and avoids interpreting an
  unreachable threshold as a reachable value of zero.
- The implementation is limited to regression input construction and its
  schema/constants. No configuration path, generated artifact, or dependency
  was added.
- Phase 4 verification was explicitly approved. Added focused tests for
  the stated ten-publication example, deterministic tied ranking and fixed
  original ranks, solo-publication denominator/unreachable coding, overlap
  deduplication, and calculation before impact filtering. The representative
  result also validates against `RegressionInputOutputSchema`.
- Revised verification: `uv run pytest tests/regression/ -q` — 108 passed with
  two existing statsmodels ZINB runtime warnings;
  `uv run pytest tests/integration/test_regression_outputs.py -q` — 8 passed.
  Ruff, `git diff --check`, and pre-commit including mypy passed.
- Scientific regression comparison used the original repository's
  `nmp.regression.input.build_regression_input` and the target builder on the
  same deterministic ten-publication example. All 53 common output columns
  matched for the resulting researcher row; the target additionally returned
  `n_coauthors_50 = 2`. This was a representative fixture comparison, not a
  full-research-dataset comparison.
- The original M9 term tuple is retained as `m9_reference`. The main `m9`
  specification now includes raw `n_coauthors_50` and `coauthors_50_reachable`;
  `m10` also includes those two linear terms. The `m9_log_robustness`
  specification uses `log1p(n_coauthors_50)` and the reachability indicator.
  M1–M8 and all other terms, estimators, and fitting settings are unchanged.
- The three M9 forms were compared in memory on the same 7,842-row sample from
  `config/pipeline.toml`: original M9, linear M9, and log1p M9. All other terms
  and configured estimators were held fixed; each fit used all 7,842
  observations. The comparison did not overwrite existing regression artifacts.
- The final configured M9/M10, M9 reference, and M9 log-robustness specifications
  were also fitted in memory for all eight configured outcomes. All four fits
  used the same 7,842 observations per outcome. M9 and M10 formulas contain the
  approved linear variables; the log specification uses a derived
  `log1p_n_coauthors_50` analysis column, not an additional persisted input
  field. No output artifacts were overwritten.

  | Outcome | Candidate | ΔAIC vs. original | ΔBIC vs. original | Inbreeding β | Δβ vs. original |
  | --- | --- | ---: | ---: | ---: | ---: |
  | `hazen_perc_med` | Linear | -144.563 | -130.629 | -1.810712 | +0.038357 |
  | `hazen_perc_med` | `log1p` | -143.965 | -130.031 | -1.810120 | +0.038949 |
  | `pp_top_10` | Linear | -41.174 | -27.240 | -0.010024 | +0.000203 |
  | `pp_top_10` | `log1p` | -42.226 | -28.292 | -0.009996 | +0.000231 |
  | `pp_top_5` | Linear | -42.097 | -28.162 | -0.004142 | +0.000141 |
  | `pp_top_5` | `log1p` | -43.266 | -29.331 | -0.004119 | +0.000164 |
  | `pp_top_1` | Linear | -11.002 | +2.932 | -0.000704 | +0.000027 |
  | `pp_top_1` | `log1p` | -15.161 | -1.226 | -0.000689 | +0.000041 |
  | `P_top10` | Linear | -29.222 | -15.287 | 6.676684 | -0.003868 |
  | `P_top10` | `log1p` | -33.622 | -19.687 | 6.696739 | +0.016188 |
  | `P_top5` | Linear | -26.802 | -12.867 | 3.872498 | -0.001945 |
  | `P_top5` | `log1p` | -29.493 | -15.559 | 3.884273 | +0.009830 |
  | `P_top1` | Linear | -24.967 | -11.032 | 1.080821 | -0.000545 |
  | `P_top1` | `log1p` | -25.975 | -12.040 | 1.084422 | +0.003057 |
  | `n_public` | Linear | -94.966 | -81.032 | 0.115355 | +0.002384 |
  | `n_public` | `log1p` | -132.666 | -118.731 | 0.115617 | +0.002646 |

  Negative ΔAIC/ΔBIC favors the candidate relative to the original M9. The
  underlying comparison fits and coefficient tables were saved outside the repository
  under `/tmp/opencode/m9_coauthor_model_fits.csv` and
  `/tmp/opencode/m9_coauthor_model_coefficients.csv`.
- Regression coefficient LaTeX tables now label the new terms
  **Co-author core size (>50%)** (`n_coauthors_50`) and
  **Co-author majority coverage** (`coauthors_50_reachable`), including the
  model-comparison table.

## Mobility inbreeding module refactor — Phases 3–4

- Split the former 2,228-line `mobility/inbreeding.py` implementation into
  `models.py` (result records), `preparation.py` (author/affiliation input
  preparation), `early_affiliation.py` (early-affiliation estimation and
  publication-event normalization), `classification.py` (inbreeding
  classification and related helpers), `spells.py` (publication mobility and
  co-affiliation metrics), `summary.py` (author and affiliation result rows),
  `article_summary.py` (author-article export and publication/coauthor
  summaries), `worker.py` (chunk orchestration and top-level multiprocessing
  workers), and `output.py` (CSV writing).
- `inbreeding.py` is now a 432-line orchestration module and compatibility
  façade. Existing imports from `acib.mobility.inbreeding` remain available.
  `detect_inbreeding_proxy` preserves the public call signature and passes the
  current façade-level `SCOPUS_ID_MAPPING` to the internal classifier, retaining
  existing monkeypatch behavior. Worker entry points remain top-level and
  pickleable.
- No scientific definition, threshold, classification rule, configuration
  default, output schema, or serialization behavior was intentionally changed.
  No generic common utility was introduced; related helpers with differing
  semantics remain in their owning modules.
- Pre-refactor baseline commands: `uv run pytest tests/mobility/ -q` — 74
  passed, 4 multiprocessing fork deprecation warnings;
  `uv run pytest tests/integration/test_mobility_workflow.py
  tests/integration/test_regression_outputs.py -q` — 10 passed.
- The authoritative full-data comparison used
  `config/pipeline_v2_asjc_fix.toml`. It ran the committed pre-refactor
  implementation from `git HEAD` and compared it with the final refactored code
  using both one worker and the configured five workers. For all three outputs,
  CSV SHA-256, row values/order, shape, column order, and dtypes matched exactly
  in both worker modes. Shapes were 44,012 × 13 (`author_affiliations`),
  8,225 × 79 (`author_summary`), and 675,488 × 24 (`author_articles`). No
  differences were found. Snapshots are under
  `/tmp/opencode/mobility-asjc-fix-equivalence/`; repository data/output files
  were not overwritten.
- Post-refactor verification: `uv run pytest tests/mobility/ -q` — 74 passed,
  4 multiprocessing fork deprecation warnings;
  `uv run pytest tests/integration/test_mobility_workflow.py
  tests/integration/test_regression_outputs.py -q` — 10 passed;
  `uv run pytest --import-mode=importlib -q` — 377 passed, 12 warnings.
  The warnings comprise existing pandas concatenation FutureWarnings,
  multiprocessing fork deprecation warnings, statsmodels ZINB runtime warnings,
  and one statsmodels perfect-separation warning.
- Compatibility checks confirmed all 55 public functions/classes from the
  pre-refactor module remain importable from `acib.mobility.inbreeding`.
  Existing stage tests, including monkeypatch and multiprocessing coverage,
  passed; worker entry points remain top-level and pickleable.
- `ruff check src/acib/mobility`, `git diff --check`, and the full configured
  pre-commit run on all changed files passed. The pre-commit mypy hook passed;
  direct `uv run mypy` is unavailable because mypy is not installed as a
  project command. No test files or unrelated pipeline stages were changed.

## Optional institution-share inbreeding classification (Mobility)

- The Mobility configuration now supports `inbreeding_detection_method =
  "institution_publication_share"`; the default `"existing"` preserves the
  current classification behavior. The opt-in method uses the processed
  institution IDs already consumed by Mobility and does not inspect
  `unmapped_id`.
- Publications are grouped by nonmissing EID, dates are not required, repeated
  institution IDs are deduplicated, publications with zero or more than two
  distinct processed institution IDs are excluded, and dual-institution
  publications count for both institutions. An institution qualifies only
  when its publication share is strictly greater than the configurable
  `institution_publication_share_threshold` (default `0.10`). A profile is
  classified inbred unless at least `min_qualifying_institutions` institutions
  qualify (default `2`).
- The selected rule supplies the existing `is_inbreeding_proxy` field, retaining
  the Mobility artifact and downstream regression interface. No paths,
  ownership, or dependencies changed.
- Phase 4 added tests for opt-in/default configuration, strict threshold
  boundaries, dual-institution counting, duplicate IDs per EID, missing EIDs,
  missing dates, zero eligible publications, and exclusion of publications
  listing more than two processed institutions. An integration test exercises
  both the existing and selected alternative through Mobility output writing.
- Verification: `uv run pytest tests/mobility/ tests/integration/
  tests/pipeline/test_dependencies.py` — 103 passed; `uv run pytest` — 373
  passed, 12 warnings; the original repository's two Mobility test modules —
  38 passed, 14 warnings, run read-only. The source contains no institution-share
  implementation, so alternative-method expected values were checked against
  hand-calculated fixtures; preserved legacy behavior was checked against the
  original tests. Phase 4 also caught and fixed a downstream interaction: the
  alternative method must retain the mapped home-university IDs used by the
  separate mobility-spell calculation. Ruff and the full pre-commit hook suite
  passed after fixes.

## Mobility canonical-profile and ambiguity correction

- Investigation of repeated `sc_id` values in the Mobility proxy found that
  resolved selected profiles were indexed twice: once by their canonical
  mobility-profile ID and again by the legacy scalar cluster/author ID. Article
  rows retained under both keys produced multiple Mobility summaries for one
  researcher, with overlapping publication evidence.
- Source-author IDs in both the selected ID set and the scalar cluster field now
  map to the one canonical mobility-profile ID. The author lookup no longer
  adds a second analysis row under the legacy scalar ID. Mobility rejects any
  remaining duplicate nonmissing `sc_id` summary instead of allowing ambiguous
  rows to flow downstream.
- Overlapping, nonidentical selected-author profiles remain flagged for manual
  review. The institution-publication-share method now applies that guard before
  classification, matching the existing method's treatment; it does not assign
  `True` or `False` to a flagged profile. The method's share calculation and
  threshold semantics are otherwise unchanged.
- Co-affiliated professor merging remains separate: it still merges rows with
  identical selected-profile identity and does not treat partial ID overlap as
  proof that two profiles belong to the same person.
- Full-data reruns for `pipeline_v2_asjc_fix` and
  `pipeline_v2_institution_share_5` were written only beneath `/tmp/opencode/`.
  Both fixed Mobility proxies have 8,225 rows and 8,225 unique `sc_id` values,
  with zero duplicate rows. In the existing-method output, 112 ambiguous
  profiles remain unclassified (plus one existing too-long-history case). In
  the 5% institution-share output, 112 ambiguous profiles now require manual
  review instead of receiving an inbreeding classification.
- Rebuilt regression inputs from those temporary Mobility outputs. The
  `v2_asjc_fix` input has 7,837 rows and 7,837 unique `sc_id` values; the
  institution-share-5 input has 7,838 rows and 7,838 unique `sc_id` values.
  The previous configured output directories were not overwritten.
- Focused tests cover scalar-ID alias mapping, one canonical summary per
  researcher, and the manual-review rule for ambiguous institution-share
  profiles. `uv run pytest tests/mobility/ tests/integration/test_mobility_workflow.py -q`
  passed 76 tests; the full suite passed 377 tests with 12 warnings. Ruff,
  scoped mypy, and configured pre-commit hooks passed.

## Approved FH Campus Wien ASJC organization mapping

- The user approved replacing the broad, inaccurate `Applied Life Sciences` →
  `1100` inference for FH Campus Wien with these department mappings, using the
  existing four-digit general-category inference convention: Applied Life
  Sciences → `1300, 1500, 1600, 1700, 2300, 2400, 2500`; Bauen und Gestalten →
  `2100, 2200, 2300`; Gesundheitswissenschaften and Angewandte
  Pflegewissenschaft → `2700, 2900, 3600`; Sozialwissenschaften →
  `1400, 3200, 3300`; Technik → `1700, 2100, 2200, 2500`; Verwaltung,
  Wirtschaft, Sicherheit, Politik → `1400, 1800, 2000, 3300`. An empty
  department produces no new ASJC evidence.
- These are department-derived inferences, not Elsevier classifications of
  individual researchers or their publications. The four-digit `xx00` codes
  follow the existing pipeline's parent-category comparison behavior. Extended
  categories and separate tie-break weighting are not used.
- `pipeline_v2.toml` now uses the user-updated `data/input/staff_records.csv`
  as its canonical researcher input. The change is limited to this config and
  the existing shared organization-to-ASJC mapping; all other organization
  rules and disambiguation behavior remain unchanged.
- Phase 4 added parameterized matching tests for all seven mappings, blank
  department evidence, deduplication across multiple organizations, and the
  configured `pipeline_v2` researcher input. The mapped 459-row FH input has 52
  Applied Life Sciences, 25 Bauen und Gestalten, 189 Gesundheitswissenschaften,
  58 Angewandte Pflegewissenschaft, 47 Sozialwissenschaften, 58 Technik, 23
  Verwaltung/Wirtschaft/Sicherheit/Politik, and 7 blank-department rows. All 52
  Applied Life Sciences rows infer the new mapping without `1100`.
- `uv run pytest tests/name_matching/ --ignore=tests/name_matching/test_openalex_fields.py -q`:
  **47 passed**, with 3 existing pandas `FutureWarning`s. The unfiltered stage
  command cannot collect because the pre-existing untracked
  `test_openalex_fields.py` imports the absent `acib.name_matching.openalex_fields`
  module; that file was not changed. The matching workflow integration command
  passed **5 tests**, with 2 existing pandas `FutureWarning`s.
- Ruff, scoped mypy, and configured pre-commit hooks passed. A direct source
  comparison against the read-only original mapping for six non-FH organization
  examples produced identical codes. The full configured matching pipeline was
  not run.

## Approved disambiguation self-name exclusion correction

- The user requested a reliable correction after investigation showed that
  publication author names could include a candidate's own name as coauthor
  evidence when name order differed between publication data and author-profile
  metadata (for example, `Max Mustermann` versus `Mustermann, Max`).
- Coauthor-name matching now excludes full-name token signatures irrespective
  of token order, while retaining exact normalized self-identity exclusions.
  This intentionally removes false-positive shared-coauthor evidence; it does
  not change identifier-based coauthor matching or scoring weights.
- Added a regression case using the notebook's exact author IDs, names, and
  publication author lists. `uv run pytest tests/name_disambiguation/ -q`:
  **73 passed**. `uv run pytest
  tests/integration/test_name_disambiguation_workflow.py -q`: **2 passed**.
- A direct source-versus-target check using those same records reproduced the
  original false evidence (`shared coauthors (1): max mustermann`) and confirmed
  that the corrected target emits no shared-coauthor component. Ruff and all
  configured pre-commit hooks passed on the changed files.

## Approved de-identified statistical-matching input

- The user approved allowing statistical matching to consume the anonymized
  regression artifact when it omits `sc_id`. `StatisticalMatchingInputSchema`
  retains the regression artifact's other shared field checks and validates
  uniqueness when `sc_id` is present; statistical matching does not use
  researcher identifiers in its calculations. The regression producer's
  `RegressionInputOutputSchema` remains unchanged and still requires unique
  `sc_id` values for generated inputs.
- The synthetic Regression Analysis and Statistical Matching notebooks both
  consume the canonical artifact at `regression.outputs.regression_input`.
  The synthetic config selects all four relative and four absolute outcomes
  and writes matching artifacts and plots beneath
  `data/output/synthetic/statistical_matching/`.

## Approved regression estimator refactor

- This section supersedes the earlier regression-robustness-bundle description
  below. Each outcome now selects one estimator independently. Supported values
  are `ols`, `olshc3`, `huber`, `frac`, `ppml`, `nb`, `pr`, and `zinb`;
  `fractional_logit` is renamed `frac`, and the former `nbhc3` behavior is
  represented by `nb` (negative-binomial likelihood with HC3 covariance).
  Combined values `huberfrac`, `huberppml`, and `nbppml` are rejected. `pr` and
  `zinb` remain available as independent legacy estimators.
- `frac`, `ppml`, and `nb` preserve raw fitted parameters in result objects and
  add separately identified average marginal effects. Continuous predictors
  use average derivatives; categorical predictors use average predicted
  differences from the Patsy reference category. Delta-method standard errors
  and p-values use the fitted covariance matrix. Fractional-logit effects are
  restored to the outcome's original scale. Model specifications 1–10 retain
  their existing formulas and sample selection. The age effect differentiates
  the complete formula, including a quadratic age term; the separate squared
  term row remains a placeholder for nonlinear estimators.
- `frac` requires outcomes in [0, 1] or [0, 100], retaining exact endpoints;
  observed 0–100 outcomes are divided by 100 for fitting and results are
  restored to the original scale. `ppml` preserves nonnegative outcomes,
  including fractional publication counts and zeros. `nb` requires
  nonnegative counts; fractional `P_top10`, `P_top5`, and `P_top1` responses
  are rounded to nearest integer using half-up ties (for example, 2.5 becomes
  3), on an estimator-owned copy of the data. This NB approximation affects
  only the response passed to NB and is identified in result metadata.
- LaTeX presentation retains existing templates and filenames. OLS-family,
  Huber, and nonlinear estimators use estimator-appropriate effect headings;
  the compact model-comparison table keeps its original stars-based p-value
  presentation. Huber's Model 1–10 fitting is generic; existing M9/M10-specific
  supplementary reports remain intentionally tied to those specifications.
- Approval of this estimator redesign, its half-up count rounding, the
  M9-specific supplementary reports, and the typed result metadata was granted
  during the design review. The user separately authorized Phase 4 regression
  test migration and verification.

## Regression estimator refactor — Phase 4 verification

- Migrated/updated regression tests under `tests/regression/`, including
  independent selection of all eight supported estimators, removal of combined
  identifiers, input reuse workflow coverage, outcome-domain checks, exact
  fractional endpoints, estimator-specific transformations, and standard
  output filenames.
- Added independent numerical AME references for fractional logit and PPML
  binary contrasts/delta-method inference, NB binary contrasts and title
  contrasts with robust standard errors and p-values, and a continuous Model 7
  age derivative that includes the quadratic term. The table keeps the age²
  coefficient row as a placeholder for nonlinear fits.
- Added half-up NB tie/boundary checks (`2.5 -> 3`), actual NB response checks,
  original-input immutability checks, PPML fractional-response preservation,
  mixed-estimator headings/notes, and M9/M10 supplementary output-file checks.
- Compared source and target Model 1–10 specifications using the original
  repository's implementations at
  `/home/chri/PycharmProjects/name-matching-playground`: all formula strings,
  complete-case row indexes, Patsy design columns, and design-matrix values
  matched exactly. Sample sizes were 119 for Models 1–8 and 118 for Models 9–10
  in the deterministic comparison fixture. Design dimensions were 6, 7, 8, 8,
  9, 10, 11, 36, 37, and 36 respectively.
- Additional source-vs-target estimator comparisons matched estimates and
  standard errors for OLS, OLS-HC3, Poisson regression, and ZINB on deterministic
  synthetic data. NB parameter estimates matched; its covariance intentionally
  differs because the requested target behavior uses HC3 while the source's
  default `nb` uses conventional covariance. Huber matched the direct statsmodels
  HuberT/RLM reference. Fractional logit and PPML matched direct Binomial-logit
  and Poisson GLM references.
- `uv run pytest tests/regression/ -q`: **101 passed**, 2 statsmodels ZINB
  optimizer runtime warnings (invalid logarithms during candidate fitting).
  `uv run pytest tests/integration/ -q`: after updating the regression-output
  assertion for estimator-specific inference notes, **24 passed**; 5 pandas
  concatenation FutureWarnings remain in name-matching/mobility tests.
- `uv run pytest --import-mode=importlib -q`: **349 passed, 2 failed**. Both
  failures are in `tests/pipeline/test_dependencies.py` and concern producer
  ordering/missing external inputs for name disambiguation; they are outside the
  regression scope. No regression test failed.
  Default `uv run pytest -q` still stops during collection because test modules
  named `test_workflow.py` collide; importlib mode collects the suite.
- `uv run ruff check` and all configured pre-commit hooks passed, including
  Flake8, Black, mypy, and isort. No research data or original-repository files
  were modified. No estimator-behavior discrepancy was found beyond the
  explicitly requested NB HC3 covariance change.
- Follow-up runtime investigation found that AME delta-method gradients rebuilt
  Patsy design matrices and evaluated parameter perturbations serially. AME
  scenario matrices are now built once, and the same central finite-difference
  parameter perturbations are evaluated as a batch. The scenario data,
  covariance calculation, finite-difference method, and reported estimand are
  unchanged. Regression tests (101 passed) and all configured pre-commit hooks
  passed after this optimization.

## Fractional-logit Model 9 independent validation

- Validated the completed run configured by
  `config/pipeline_regression_frac.toml`, reading its resolved researcher input
  and regression outputs without modifying either. Model 9's source and target
  formula terms matched; for each of mwPR and the three PP outcomes, the
  complete-case row indexes and Patsy design matrices matched the original
  repository exactly (7,842 rows, 38 columns).
- Independent direct statsmodels GLM fits used Binomial with the Logit link and
  HC3 covariance. For each outcome, fitted parameters and standard errors
  matched the saved target coefficients to maximum absolute differences below
  `5e-16` and `1e-16`, respectively. All four fits converged with finite
  estimates/covariances. Predicted probabilities stayed in `[0, 1]`; none were
  below `1e-6` or above `1 - 1e-6`.
- Independent Patsy scenario construction, SciPy inverse-logit predictions,
  parameter finite differences, and HC3 delta-method calculations reproduced
  all 37 saved AMEs per outcome. Maximum estimate differences were below
  `5e-15`, standard-error differences below `3e-11`, and p-value differences
  below `3e-12`. This includes inbreeding discrete effects, continuous
  derivatives, and categorical contrasts. The formula's Patsy treatment
  baseline for title is Ao. Prof.; the paper table separately contrasts each
  title against Full Prof., matching the original reporting convention.
- Only mwPR was rescaled from 0–100 to 0–1 for fitting and returned to
  percentile-point units. The three PP outcomes remained on their original
  0–1 fractional scale for fitting and their AMEs were expressed in percentage
  points. Their nonbinary responses and observed endpoints were retained; the
  actual sample contains 6,336/5,531/3,367 nonbinary observations for PP(top
  10%)/PP(top 5%)/PP(top 1%), respectively. PP(top 10%) has 1,486 zeros and 20
  ones; PP(top 5%) has 2,305 zeros and 6 ones; PP(top 1%) has 4,475 zeros and
  no ones. mwPR has no exact endpoints in this sample.
- For inbreeding, independently calculated AMEs (HC3 delta SE, z-test p-value)
  were: mwPR `-1.84454` (`0.32422`, `p=1.28e-8`, `***`); PP(top 10%) `-1.01886`
  (`0.31526`, `p=0.00123`, `**`); PP(top 5%) `-0.43251` (`0.21728`,
  `p=0.04653`, `*`); PP(top 1%) `-0.10233` (`0.07654`, `p=0.18121`, no star).
  The M9 LaTeX table labels estimates AME, gives percentile/percentage-point
  units and robust SEs, and keeps raw logit coefficients in separate CSV rows.
- Numerical-differentiation checks found the production `1e-5` parameter step
  stable against `1e-6`: inbreeding SE differences were at most `0.00004`
  percentage/percentile points. `1e-4` had larger discrepancies (up to about
  2.6% for PP(top 1%)); this is recorded as sensitivity to an overly large
  gradient step, not evidence of fit instability. Continuous age AMEs were
  stable across `1e-4`, `1e-5`, and `1e-6` predictor steps.
- OLS-HC3 M9 inbreeding benchmarks were `-1.84907`, `-1.02272`, `-0.42838`,
  and `-0.07309` in corresponding percentile/percentage-point units. These
  are descriptive linear-model comparisons, not a correctness criterion for
  the nonlinear AMEs; independent prediction and delta-method calculations
  above provide that validation. The original implementation has no
  Fractional-Logit estimator to compare directly.

## Negative-binomial AME overflow correction

- The configured NB failure was traced to an estimation/prediction-coordinate
  mismatch. NB fitting centers `first_year`, but AME scenarios had been rebuilt
  from the uncentered source frame. For Model 9/10, this produced invalid or
  overflowing mean predictions, non-finite delta-method variances, and a later
  LaTeX formatting failure on `nan`/`inf` standard errors.
- NB AME scenarios now use the same centered predictor coordinate as the fit.
  The NB delta-method gradient uses the exact derivative of its log-link mean,
  avoiding repeated parameter perturbation predictions; the AME definition,
  fitted likelihood, covariance, model formula, and sample remain unchanged.
  Non-finite gradient/covariance/variance inputs now fail with an AME-specific
  error rather than emitting matmul warnings and failing later in formatting.
- Validation with the configured 7,842-row researcher artifact: one Model 9
  `P_top10` NB fit plus its 37 AMEs completed in 0.62 seconds, with centered
  `first_year` mean approximately zero and all estimates, SEs, and p-values
  finite. The NB Model 9 regression test independently checks the centered
  prediction frame and compares the analytic log-link delta SE to numerical
  finite differences.

## Estimator-specific LaTeX effect headings

- The main relative/absolute performance, Model 9 supplementary, and Model 10
  templates already choose `AME` versus `Coef.` per outcome column. Added an
  explicit effect-type header beneath each M1–M10 model heading in the compact
  model-comparison tables, so NB model columns are labeled `AME` while linear
  model columns remain labeled `Coef.`. Estimate selection, standard errors,
  significance stars, and existing table filenames are unchanged.
- The negative-binomial table test asserts one `AME` label per model column.
- The Model 10 comparison table now reports the inbreeding estimate, robust
  standard error, and p-value, followed by estimator and effect rows populated
  from each outcome's configured model family. For the documented OLS-HC3/NB
  configuration this identifies OLS coefficients and the NB AME explicitly;
  numerical estimates and inference are unchanged. Its caption and estimator-
  specific note follow the requested research-performance table wording.

## Regression robustness estimators

- The `huberfrac`, `huberppml`, and `nbppml` bundles are selected directly as
  values in `[regression.dependent_variables]`. For each selected outcome and
  configured formula specification, the bundle fits its two named estimators
  under distinct model IDs. Model 9 therefore keeps the same formula, ASJC
  controls, and complete-case sample as that outcome's existing Model 9.
  Huber RLM retains its HuberT covariance; fractional logit, PPML, and NBHC3
  bundle fits use HC3. Fractional logit rescales mwPR to [0, 1] for fitting.
  Nonlinear GLM outputs include discrete average effects for binary inbreeding.
- The existing `nb` estimator retains its previous covariance behavior. The new
  `nbhc3` estimator uses the same negative-binomial likelihood and fitting process
  but explicitly uses HC3 covariance for standard errors, confidence intervals,
  and Wald p-values. This keeps HC3 selection separate from the existing `nb`
  specification.

- Regression dependent-variable configuration selects one existing model family
  per outcome or one explicitly named two-estimator bundle; selecting a bundle
  does not implicitly fit another estimator. Supported additions are
  `huber`, `fractional_logit`, and `ppml`. Huber uses the existing configured
  formula, covariates, and analytical sample. Fractional logit is limited to
  relative outcomes; PPML is limited to absolute outcomes. Both GLM estimators
  use HC3 covariance by default and reject non-converged or non-finite fits.
- Selecting a bundle in `[regression.dependent_variables]` replaces that
  outcome's previous model-family selection for all configured model
  specifications; it does not retain the previous estimator in parallel.
  This is the requested configuration behavior. For example,
  `pp_top_10 = "huberfrac"` fits Huber and fractional logit for that outcome.
- Bundles use the existing LaTeX filenames and layouts. The standard tables
  select one presentation estimator per outcome (Huber for `huberfrac` and
  `huberppml`; NBHC3 for `nbppml`), retaining the established one-fit-per-outcome
  table structure. Companion fractional-logit and PPML fits remain in the
  robustness CSV outputs rather than producing alternate suffixed LaTeX tables.
- Fractional-logit mwPR is divided by 100 for fitting because its input is stored
  on a 0–100 scale; the three configured top-percentile shares are already on
  the 0–1 scale. The academic-inbreeding marginal effect is a discrete mean
  prediction contrast (inbred versus non-inbred) with delta-method inference;
  mwPR marginal effects are reported on the original 0–100 scale.
- OLS and OLS-HC3 retain their existing coefficient/fit-statistics files. The
  selected non-OLS models write coefficient (including marginal-effect rows)
  and fit-statistics tables to separate robustness files, all beneath the
  user-configured `[regression.outputs].directory`. No estimator-specific path
  declaration duplicates the canonical output directory.
- RLM does not provide likelihood-based AIC/BIC. Such values remain missing;
  best-by-AIC/BIC reporting now returns an empty selection when every candidate
  metric is missing rather than failing the regression output write. No AIC/BIC
  values are fabricated for Huber fits.
- This is an additive estimator capability and changes results only when the
  user selects one of the added model types.
- Phase 4 was approved and completed with focused independent statsmodels
  references: Huber coefficients/standard errors match formula-API RLM with
  `HuberT`; fractional-logit and PPML coefficients, HC3 errors, confidence
  intervals, and p-values match direct Binomial-logit and Poisson GLMs. Tests
  also cover mwPR scaling, relative/absolute estimator restrictions, identical
  complete-case samples, nonlinear AMEs and delta-method inference for both GLMs,
  PPML nonnegative/convergence/finite-value checks, unchanged OLS-HC3 behavior,
  and output/config separation. `uv run pytest tests/regression/` passed **82
  tests** (16 warnings: statsmodels' documented GLM BIC `FutureWarning` and two
  existing ZINB optimizer `RuntimeWarning`s).
- Ruff and the complete pre-commit hook set, including mypy, passed on all
  changed files. A direct `uv run mypy` invocation is unavailable in the
  project environment; the configured pre-commit mypy hook succeeded. The
  default full-suite `uv run pytest` cannot collect because two test modules
  named `test_workflow.py` collide during import. Using
  `uv run pytest --import-mode=importlib` collected and ran the suite: **329
  passed, 2 failed**. Both failures are in `tests/pipeline/test_dependencies.py`
  and concern upstream dependency execution; no regression test failed. These
  unrelated failures were left unchanged.
- Created and independently executed these full pipeline configurations:
  `config/pipeline_regression_ols_hc3.toml`, `pipeline_regression_huber.toml`,
  `pipeline_regression_fractional_logit.toml`, and `pipeline_regression_ppml.toml`.
  They preserve all base settings except estimator selections and the
  regression output directory. OLS-HC3 was selected for all eight primary
  outcomes, including publications; fractional logit includes only the three
  top-percentile shares; PPML includes publications and the three absolute
  top-percentile counts. All four commands completed successfully. Their
  generated regression-input CSVs have identical SHA-256
  `6fdc85ee52a38ac77b7c5deb927e0000c923c2bb4a1024f8f2fa767c45e16733`, and all
  shared Model 9 formulas match exactly. Model 9 has 7,842 observations for
  every fitted outcome in every configuration.
- GLM convergence guards passed for all 30 fractional-logit and 40 PPML fits.
  A diagnostic re-fit of the 80 Huber models checked statsmodels RLM's default
  deviance tolerance (`1e-8`) against its final two deviance values: 66 converged
  before the 50-iteration limit; 14 reached the limit above tolerance. The
  affected pairs are `P_top1` m10/m3/m4/m5/m7/m8, `pp_top_1`
  m10/m2/m3/m4/m6/m8/m9, and `pp_top_5` m5. The Model 9 Huber effect for
  `pp_top_1` is therefore flagged as non-converged in the comparison output.
- Model 9 Supplementary Material tables, with linear coefficients distinguished
  from nonlinear average marginal effects, are saved at
  `data/output/regression/model9_estimator_comparisons/`. The directory also
  contains the per-model Huber convergence diagnostics. The four estimator
  results are isolated in their requested directories; the previous
  `data/output/regression/` main-paper coefficient and fit-statistics files
  retained their pre-run modification times and were not overwritten.

## Full-data name-disambiguation equivalence correction

- The migrated name-matching artifact correctly retains every field from the
  corrected researcher input; this artifact and the corrected source dataset
  were not changed. The source matcher, however, did not expose all of those
  fields on matched (`priority != 0`) rows to disambiguation. In particular,
  target-only `person_email` and researcher `orcid` values created email/ORCID
  pair evidence, while raw `[]` inferred-ASJC values prevented the source
  organization's ASJC inference from running.
- The candidate-author, article-author, citation-edge, affiliation, and impact
  inputs were SHA-256 identical between repositories. The 93,855-row researcher
  files differ only in `person_name`/`person_surname` for 884 rows; their
  `person_fullname` values and row order are identical. The target retained the
  corrected fields and added no matching-algorithm name swap.
- Disambiguation now creates a separate evidence copy of the matcher artifact:
  it applies the existing source-compatible ASJC inference helper; retains
  email only on pre-resolved (`priority == 0`) rows, as the source output did;
  and clears researcher ORCID, which the source matcher did not pass through.
  It does not mutate or rewrite the canonical name-matching artifact. No name
  swapping was added to matching; the corrected input remains authoritative.
- With identical current article/reference datasets, `PYTHONHASHSEED=0`, and
  five workers, the corrected target evidence projection matched the freshly
  generated original disambiguation outputs exactly across all tabular
  artifacts: 32,953 final selections, 13,847 pair decisions, 40,371 cluster
  rows, and 8,279 selection-score rows. Keys and all values matched.
- The existing target name-matching artifact's inferred codes, after applying
  the source helper to a copy, matched the source-generated codes for all
  32,953 researcher IDs. The full target disambiguation run then matched the
  fresh source run exactly despite retaining the corrected metadata in its
  upstream matcher artifact.
- Mobility was rerun to a temporary output directory with the matched
  disambiguation results. Its four output artifacts matched the fresh original
  outputs by row values, except one grant-number serialization difference in
  the mobility proxy (`DFF\\u2fff...` versus the corresponding Unicode
  character); article rows and all classification/history fields matched.
  Regression inputs exclude that field.
- Regression was rerun to temporary output using the temporary mobility
  artifact. The 7,842-row `author_regression_input.csv` matched the fresh
  original by researcher ID and every column value; the 653,163-row
  professor-article input also matched exactly. All 80 model/outcome fit rows
  had the same keys, formulas, and observation counts. Across all coefficient
  rows, maximum absolute differences were `1.271e-9` for estimates,
  `3.153e-11` for standard errors, `1.320e-9` for confidence interval bounds,
  and `2.124e-9` for p-values. These are floating-point differences, not
  estimator or specification changes. M9 used 7,842 observations for every configured
  outcome, with equivalent coefficients, standard errors, confidence intervals,
  and p-values.
- One regression invocation initially used a malformed temporary-config path
  replacement and wrote its newly generated outputs to the configured target
  directory. The previous 7,835-row target regression output was regenerated
  from the unchanged prior target mobility artifact and restored. The corrected
  7,842-row regression verification is in
  `/tmp/opencode/equivalent_pipeline/regression_corrected/`; mobility outputs
  are in `/tmp/opencode/equivalent_pipeline/mobility/`, and disambiguation
  outputs are in `/tmp/opencode/disambiguation_equivalence/target_projected/`.
  No original-repository files were written, and no commit was created.

## Name-disambiguation equivalence remediation

- Controlled source/target execution found that the migrated workflow passed every
  column from the article parquet into evidence indexing, while the source loader
  projects to its declared article-evidence column list. Unprojected funding and
  other metadata columns were therefore interpreted as additional grant evidence,
  changing pair scores and researcher selections. The migrated workflow now applies
  the source projection before validating the article-evidence contract; unknown
  parquet fields remain ignored as in the source. Researcher metadata and the
  name-matching output contract are not altered by this correction.
- The observed affiliation float/integer representation difference is normalized
  by affiliation-ID extraction to the same identifier string. It was not the cause
  of the decision differences; no blanket float coercion was added.
- With `PYTHONHASHSEED=0`, equal worker counts, the same matcher artifact, and the
  same article/reference paths, complete-data source/target outputs matched exactly:
  32,953 selections, 13,847 pair decisions, 40,371 cluster rows, and 7,876 final
  selection-score rows. Composite researcher/pair/author/cluster keys matched, and
  every output column had zero differences, including selected IDs, statuses,
  scores, confidence, labels, histories, and ASJC-derived fields.
- `gender_given_tokens` consumes a set returned by `given_tokens`, so Python hash
  randomization can change which name token is examined first. Unseeded independent
  runs consequently showed a small number of differing pair and selection results.
  The equivalence claim is therefore for controlled executions using the same
  `PYTHONHASHSEED`; the source pipeline does not enforce a seed. This existing
  nondeterminism is documented rather than hidden by altering the original.

## Scope

The source project is `name-matching-playground`, managed with Poetry. The target is this repository, `academic-inbreeding`. Migration is incremental: dependency/build setup comes first; application code and tests are not part of Phase 1.

## Phase 1 — Poetry to uv

### Results

- Replaced Poetry project configuration with PEP 621 project metadata in `pyproject.toml` and the `uv_build` backend.
- Carried over all 33 direct dependency declarations and their version bounds from the Poetry project. The source declares no dependency groups or optional extras, so dependencies remain in the main project dependency list.
- Preserved the source Python support range. Poetry's `>=3.12,<3.14.1 || >3.14.1,<4.0` is represented as the equivalent PEP 440 constraint `>=3.12,<4.0,!=3.14.1`.
- Added a standard `src/academic_inbreeding/` package scaffold; no application modules have been migrated.
- Added `.gitignore` entries for Python artifacts, uv's `.venv`, test/tool caches, and PyCharm's `.idea` directory.
- Carried over the existing `.pre-commit-config.yaml` and `mypy.ini` tool configurations.
- `uv.lock` is generated by uv and is the target's dependency lockfile. The source `poetry.lock` is not copied.
- The uv lockfile preserves the Poetry-locked version of all 33 direct dependencies while leaving the original version ranges in `pyproject.toml` unchanged.

### Deferred or changed configuration

- Poetry-specific `[tool.poetry]` package declarations are replaced by the `uv_build` src-layout backend configuration.
- Console scripts from the source project are deferred because their referenced `scripts` package is not part of this phase; registering them before migrating that code would create broken entry points.
- The source's `readme = "README.md"` is omitted because the target does not yet contain that file.
- The source had no dependency groups, optional dependency declarations, or tool-specific sections in `pyproject.toml` to transfer. Existing standalone tool configurations are retained as separate files.

### Verification

- `uv lock` completed successfully and resolved 86 packages.
- `uv sync` completed successfully under CPython 3.13.9, built and installed the local package, and installed 85 packages into `.venv`.
- `uv lock --check` confirmed the lockfile is current, and `uv pip check` reported all installed packages compatible.
- No dependency resolution conflicts were reported.
- Comparing lock selections, all 33 direct dependency versions match `poetry.lock`. The uv resolver selected newer versions for 30 shared transitive packages (for example, `numpy` 2.5.3 instead of 2.4.1) and the resolved graph has 86 packages versus 83 in Poetry's lock. These are allowed by the declared dependency ranges; transitive runtime compatibility remains to be covered by later application tests.

## Later phases

Migrate application modules and tests only after the dependency foundation is verified. Preserve matching and disambiguation behavior, and compare outputs against the source implementation using representative fixtures and datasets before considering each stage complete.

### Stage migration status and approved order

The project owner has decided that `mobility_impact` is excluded from the
migration scope. It is not pending, is not required before regression, and no
`mobility_impact` migration is planned. Historical references to this stage
below are retained where they document prior dependency analysis.

| Stage | Status |
| --- | --- |
| `name_matching` | COMPLETED |
| `name_disambiguation` | COMPLETED |
| `mobility` | COMPLETED |
| `mobility_impact` | EXCLUDED |
| `regression` | COMPLETED (PHASE 4) |
| `statistical_matching` | COMPLETED (PHASE 4) |

The approved migration order is `name_matching` → `name_disambiguation` →
`mobility` → `regression` → `statistical_matching`, one stage per migration.
This is a migration sequence only; actual artifact dependencies must be
established by inspecting implementations.

## Phase 2 — `name_matching` code migration

### Status

- The matching package, stage-specific TOML configuration, and runnable CLI workflow have been migrated. Phase 4 tests for `name_matching` have now been migrated and run; later stages remain untouched.
- The original repository remains read-only. Existing target changes were left untouched.

### Architectural decisions

- Added the stage package `src/acib/name_matching/` for matching algorithms and its TOML configuration model.
- Added `scripts/match_author_names.py` as the legacy-style script entry point, the `match-author-names` project command, and `python -m acib.name_matching`. Added a target `config/pipeline.toml` containing only the original `[name_matching]` table; later stages' settings are intentionally not copied in this stage.
- Added `src/acib/common/names.py` for name normalization, splitting, surname compatibility/blocking, given-name compatibility, aliases, and compound matching. These primitives have no stage imports and use only the standard library plus optional `regex` (with the original standard-library fallback).
- Kept stage-specific token fuzzy matching, dataframe joins, priority assignment, and result structures inside `acib.name_matching`.
- Did not add imports from future pipeline stage packages. Existing target repository uses an `acib` package scaffold; no `AGENTS.md` or `docs/ARCHITECTURE.md` was present during this migration.

### Implementation and behavior notes

- Migrated the exact, containment, guarded fuzzy, and conservative compound matching paths, including match priorities (1–4), the 90 fuzzy score threshold, the two-token and 0.8 overlap guards, and researcher/author de-duplication.
- Added the name-matching TOML settings model and loader. It retains the source keys/defaults, expands environment/user paths, and resolves relative input/output paths from the project root.
- The workflow supports Scopus inputs, Scopus parent-affiliation normalization, existing Scopus ID passthrough, matching, stable output sorting, and CSV writing. It does not yet reproduce the complete Scopus name-formatting path or inferred ASJC enrichment; these remain code-migration limitations, and full behavior equivalence is not claimed.
- Default and relative config paths resolve from the project root rather than the process working directory, so the script works when launched with `scripts/` as its working directory. The workflow refuses to write output beneath the read-only `name-matching-playground` sibling repository.
- Shared name behavior was checked against its original consumers: the disambiguation parser, name scoring, gender utilities, and matching implementation use the same normalization/splitting/compatibility semantics. The shared module is independent of pandas and stage configuration.
- Reuse opportunity for the next stage: migrate disambiguation imports of `normalize_person_name`, `split_name`, `given_name_compatible`, and `surname_compatible` to `acib.common.names` rather than recopying those implementations. Future-stage organization/path utilities were not generalized.
- Cross-stage schema fields confirmed against source consumers have been moved to `src/acib/constants.py`; `acib.name_matching.constants` now imports those shared definitions rather than redeclaring them. Fields whose semantics are stage-specific remain in the name-matching constants module.
- The name-matching workflow intentionally separates researcher input metadata from a minimal matching projection. It validates non-null unique `sc_id` values and restores metadata by joining only match-owned result columns, so original metadata takes explicit precedence and merge suffix columns are not produced. The configured existing-Scopus-ID input column is omitted from output; derived `researcher_name` and candidate-author fields remain separate from researcher metadata. This improves the original output behavior, which dropped researcher metadata during its matching-column projection, without changing match priorities or organization filtering.
- Restored structured `structlog` progress events for input loading, existing-ID passthrough counts, per-organization matching results, output writing, and total runtime. The CLI logging configuration alone was not sufficient: the migration had omitted the original workflow and matching logger calls.
- Test migration exposed that target organization aggregation raised when all per-organization frames of a result type were empty. Restored the source implementation's safe aggregation behavior, returning an empty DataFrame instead; this does not alter matching criteria or priorities.
- Fixed the confirmed empty-researcher compound-match bug: organization groups with no researchers are skipped, and `compound_name_merge` now returns an empty frame when either side is empty. In the configured full output, the old implementation had 719 unlinked priority-4 rows, all mapped to FH Johanneum, for which the researcher input contained no researchers. The same early-return bug existed in the original implementation.
- Added reusable Pandera DataFrameModel contracts in `src/acib/schemas/` for researchers, Scopus author/affiliation input, and matching output. Input and output validation use the returned DataFrames; additional metadata remains allowed. Parent-affiliation ID CSV values are parsed lexically into nullable `Int64` without an intermediate float conversion; matching output normalizes numeric Scopus author IDs to `int64` after validation.
- Migrated the relevant matching, affiliation-preparation, existing-ID, and mapping assertions from the original name-matching tests into `tests/name_matching/`, and added a temporary-file end-to-end workflow test under `tests/integration/`. Original tests for inferred ASJC enrichment and formatting helpers were not ported because those features are not implemented in the target stage.
- Matching regression expectations cover exact, containment, guarded fuzzy, and compound priorities and organization-filter decisions, based on the original matching tests. The integration case verifies original metadata restoration, Scopus-ID passthrough, output row count, and the organization-filtered match. Full-dataset comparison against the original was not run.
- A direct representative-fixture comparison of original and migrated `simple_name_merge` results produced identical `(sc_id, eid, priority)` tuples for exact, containment, fuzzy, and compound cases.

### Approved full-data name-preparation correction

- After a same-input full-data source/target comparison, the user approved corrections to researcher and candidate-author name preparation. Complete structured given-name/surname fields take precedence; incomplete fields fall back to usable display-name fields. Names with no recoverable given or surname are excluded, and normalized names use exactly one space after the comma.
- Candidate-author fallback specifically checks `name` when `author_name` is empty. This restores 9,730 source-retained candidate rows observed in the controlled comparison; the target previously dropped them. The target previously retained 1,049 rows that source preparation rejected, including surname-only values; those are now excluded unless a fallback yields both components.
- Structured researcher fields preserve compound surnames that the source display-name parser split incorrectly (for example, `Diez Sanjuan, Lucia`). This is an intentional behavior difference approved by the user, not a claim that every changed match is more accurate.
- Full-data name-preparation comparison: source retained 92,161 researcher rows and target retained 92,162; 5,295 shared researcher names differed after whitespace normalization. Source retained 678,263 candidate rows and target retained 678,757; among 678,262 shared source-row identities, 64,881 normalized candidate names differed. One source-only candidate and 495 target-only candidates remained; target-only names now require both components. Comparison files are in `/tmp/opencode/name_preparation_comparison/`.
- The controlled full-data matching rerun used identical raw inputs and `max_workers = 1`, with source and target outputs written separately under `/tmp/opencode/name_matching_comparison/`. The source rerun exactly matched the saved playground output by SHA-256. The corrected target produced 41,029 rows versus 40,371 source rows. Of 39,615 shared researcher/author pairs, 3,106 had different priorities; 864 shared researchers had different candidate-author sets. Thus source/target full-data equivalence is not established; changed decisions include the approved structured-name behavior and require case-level assessment before target results are treated as source-equivalent.
- Added regression coverage for structured compound surnames, display-name fallback, candidate `name` fallback when `author_name` is empty, initials-only structured names, rejection of incomplete names, and end-to-end metadata/output behavior. `uv run pytest tests/name_matching/ tests/integration/test_name_matching_workflow.py` passed (40 tests; six existing pandas `FutureWarning`s).

### Verification

- `./.venv/bin/ruff check src/acib/common src/acib/name_matching` passed.
- `uv run --no-project --with mypy mypy --config-file mypy.ini src/acib/common src/acib/name_matching` passed with no type errors. Mypy reported unused module-specific configuration sections because this scoped invocation did not analyze those modules.
- The module entry point's `--help` smoke check passed using temporary package injection for missing runtime dependencies; it did not run the matching pipeline or validate output equivalence.
- Configured `tool.uv.build-backend.module-name = "acib"` to match the existing package scaffold. `uv build --wheel --out-dir /tmp/opencode` and `uv run /home/chri/PycharmProjects/academic-inbreeding/.venv/bin/python /home/chri/PycharmProjects/academic-inbreeding/scripts/match_author_names.py --help` both completed successfully. The help invocation verifies startup only; it does not execute or verify pipeline outputs.
- `uv run pytest tests/name_matching/` passed (25 tests); `uv run pytest tests/integration/` passed (4 tests). These focused tests emitted pandas `FutureWarning`s from `combine_first` when affiliation fields contain empty entries.
- `./.venv/bin/ruff check src/acib/name_matching tests/name_matching tests/integration` passed. `uv run --no-project --with mypy mypy --config-file mypy.ini src/acib/name_matching tests/name_matching tests/integration` passed with no type errors; mypy reported unused unrelated configuration sections.

### Full-data output-equivalence reconciliation

- The corrected researcher CSV is retained as the authoritative metadata source. Matching results are joined without overlapping match-side researcher fields, and the configured `scopus_author_id` control column is excluded from the resolved output. Metadata is read lexically for output so values such as Scopus IDs and scores retain their CSV spelling.
- Matched candidate output now retains the source's historical identifier, affiliation IDs/parent IDs, affiliation name, current-affiliation IDs, and all matching fields in source column order. Pre-resolved rows use the source-compatible `is_alternative=False` and `initials=False` values; other `is_alternative` values remain null. Affiliation IDs retain the source CSV `.0` spelling on serialization.
- The source full-data baseline and target output were compared as serialized string-valued CSVs after the final four-worker run. Both contain **40,371 rows and the same 57 columns in the same order**. Pair membership, row-key order, and priorities match exactly: zero assignment differences and zero priority differences. Every non-metadata output value matches the source baseline; all retained metadata values match the corrected input exactly. No unexplained column or value differences remain.
- The intentional metadata-retention differences versus source output occur only in researcher metadata columns; the per-column difference counts are: `person_fullname` 40,371; `person_role` 31,116; `person_link` 38,506; `person_functions` 1,142; `institute_link` 25,329; `person_grade` 8,503; `person_email` 14,112; `person_phone` 6,512; `person_location_link` 250; `orcid` 2,033; `scopus` 316; `organization_names` 38,679; `organization_names_relevant` 38,679; `inferred_asjc_evidence` 38,679; `inferred_asjc_codes` 2,984; `inferred_asjc_parent_codes` 38,679; `inferred_asjc_labels` 38,691; `inferred_asjc_parent_labels` 38,679; `has_inferred_asjc` 38,679; `inferred_asjc_max_score` 29,976; `inferred_asjc_confidence` 38,679; the corresponding seven JSON metadata columns have 38,679 differences each; `person_surname` 38,687; and `person_name` 38,762. For every one of these columns, target values were checked against the corrected researcher input and had zero differences.
- Output reconciliation exposed blank/empty author-name edge cases in unit fixtures. Candidate names now fall back to the source name when the alternate display-name field is blank, and empty candidate frames are safe in exact/fuzzy/prefix matching. Focused name-matching and integration tests pass (40 tests). The full target suite ran: **309 passed, 2 failed**. Both failures are in pre-existing pipeline dependency tests (`tests/pipeline/test_dependencies.py`) concerning missing external-input checks and stage invocation; no unrelated dependency code was changed. The full-suite failures do not concern matching output equivalence.

## Phase 2 — `name_disambiguation` code migration

### Status

- The disambiguation implementation, matcher-output dependency, publication-evidence inputs, configured artifact outputs, and minimal matcher-to-disambiguation runner have been migrated. Phase 3 static checks passed; Phase 4 test migration for this stage is now complete.
- The original repository's tests and source files remain unmodified. Target disambiguation tests are organized under `tests/name_disambiguation/`; one full workflow test is under `tests/integration/`.

### Architectural decisions and implementation

- Kept disambiguation algorithms and stage options in `src/acib/name_disambiguation/`; added six explicit outputs (pair decisions, cluster memberships, final selections, selection scores, text reports, and JSONL reports).
- Added `scripts/disambiguate_author_names.py` to pair with `scripts/match_author_names.py`; retained `scripts/run_disambiguation.py` as a backward-compatible alias. The `disambiguate-author-names` command and `python -m acib.name_disambiguation` entry points are also available.
- The stage consumes `name_matching.resolved_matches_output_file_path` as its
  upstream input. Shared external researcher, Scopus-author, article-author,
  and article-reference datasets are represented in `[data]`. Outputs are
  declared individually under `[name_disambiguation.outputs]`; duplicate and
  obsolete stage-local path declarations are rejected rather than translated.
- Implemented a minimal two-stage runner that validates and reuses a present matcher artifact, or runs matching if it is absent, before invoking disambiguation. This is intentionally not a generic pipeline framework.
- Reused `acib.common.names` for name operations and `acib.common.titles` for final-selection title classification. Kept legacy-compatible name normalization in the disambiguation package where whitespace/null semantics differ from the shared matcher helper.
- Added Pandera contracts for prepared author rows, publication evidence and citation edges, four tabular disambiguation outputs, and final researcher selections. Validation is at stage boundaries; unrelated researcher/author metadata is retained.
- Consolidated stable DataFrame field names through stage constants and reused confirmed shared or matching-stage fields rather than duplicating definitions. Temporary clustering columns remain private to the clustering module; decision/status values and nested report-object keys remain values, not DataFrame constants. Added Sphinx/reStructuredText documentation to the public disambiguation APIs and typed models without changing calculations.
- Ported scoring, pair clustering, selection, reporting, and output enrichment including author history and current affiliations. Preserved the 6.0/3.0 default pair thresholds, selection rules/statuses, output artifact names, and legacy report renderers. `enable_reporting` controls console reports; configured report files are still written with the other artifacts.
- Central configuration resolves relative paths from the project root and rejects conflicting duplicate declarations. Existing legacy key spellings are accepted as aliases so migrated TOML can load without changing scientific or path interpretation.

### Reuse opportunities and limitations

- Later mobility stages can reuse `common.titles` and shared author/researcher identity constants. Publication-evidence schemas and citation-edge loading may be reusable only after comparing their semantics with later-stage inputs; no broader evidence abstraction was introduced.
- The shared name-normalization helper is not a drop-in replacement for disambiguation normalization because whitespace and missing-value semantics differ.
- Article datasets and the matching artifact are external inputs; no full-dataset execution or source-output comparison was performed in this code phase. Existing artifacts are checked for presence and schema only; freshness/staleness tracking is not implemented.
- No intentional scientific or output behavior changes are approved or claimed. Input/output validation may reject malformed data earlier than the legacy implementation; scoring and classification behavior were not intentionally changed.

### Verification and approval gate

- `uv run ruff check src/acib/name_disambiguation src/acib/pipeline src/acib/schemas` passed.
- `uv run --no-project --with mypy mypy --config-file mypy.ini src/acib/name_disambiguation src/acib/pipeline src/acib/schemas` passed with no type errors. Mypy printed notices for unused module-specific config sections outside this analysis scope.
- `uv run python -m compileall -q src/acib/name_disambiguation src/acib/pipeline src/acib/schemas` passed. A runtime import/config smoke check resolved the configured paths and thresholds successfully.
- Migrated and grouped the original 87 disambiguation test methods into 66 pytest tests under `tests/name_disambiguation/`, preserving their scientific assertions for parsing, scoring, threshold/classification behavior, gender and temporal blockers, ASJC selection, clustering, histories, reporting, and configuration. Added edge coverage for nullable integer inputs, malformed/missing publication evidence, empty batches, output overwrite checks, and all six output artifacts.
- Added `tests/integration/test_name_disambiguation_workflow.py` with small temporary CSV inputs to verify matcher artifact loading, nullable affiliation IDs, publication evidence, scoring, selection, schema validation, and all six outputs. No tests for other unmigrated stages were added or changed.
- The source-referenced `data/disambiguation/author.csv` fixture is absent from the original repository. Three source tests depending on it were adapted to a small inline profile fixture; the original asserted cluster shape and representative ID checks remain, but full fixture-specific source comparison could not be performed.
- Ran the original test file read-only with bytecode and pytest cache writing disabled: `tests/test_disambiguation.py` collected 87 tests, with 82 passing and 5 failing. Three failures were `FileNotFoundError` for the absent `author.csv`. Two source assertions disagree with the source implementation: the initial-overlap case expects `given_conflict_with_initials_conflict` but emits `given_conflict_with_initial_overlap`; the lowered-threshold case expects `same_author` but returns `possible_same_author` because the initial-only risk cap takes precedence. Migrated assertions use the observed source behavior, and the original test file remains untouched.
- A direct representative score comparison between source and target produced identical decision labels, raw scores, confidence, and component/weight pairs. This does not substitute for comparison on the unavailable source fixture.
- `uv run pytest tests/name_disambiguation/` passed (70 tests); `uv run pytest tests/integration/` passed (5 tests, including the existing matching integration tests). The combined affected-scope command `uv run pytest tests/name_disambiguation/ tests/integration/ tests/schemas/ tests/name_matching/` passed (131 tests). It emitted six existing pandas `FutureWarning`s from name-matching affiliation aggregation; disambiguation tests had no warnings.
- Pre-commit hooks (Flake8, Black, mypy, isort, and repository checks), Ruff, and explicit mypy checks passed for the migrated test files. Mypy emitted notices about unused unrelated configuration sections. No commits were created.

## Phase 2 — `mobility` code migration

### Configuration ownership and independent execution

- Centralized all external inputs under `[data]`: `researcher_file_path`,
  `candidate_authors_file`, `article_author_file_path`,
  `article_reference_file_path`, and `author_affiliations_file_path`. The
  GeoPackage remains the verified source dataset at
  `/home/chri/PycharmProjects/name-matching-playground/data/input/author_affiliation.gpkg`;
  it was not replaced with a different file.
- Mobility resolves its author-selection input from
  `name_disambiguation.outputs.final_author_selection`, researcher metadata from
  `name_matching.resolved_matches_output_file_path`, and article-author and
  GeoPackage inputs from `[data]`. No generated upstream input points to the
  legacy repository. The checked-in sample `[data]` paths point to the verified
  external input datasets under the original repository's `data/input/`
  directory. Input locations are user-configurable and may be absolute or
  relative paths anywhere accessible, including that directory; copying or
  relocating datasets is not required. Application code has no hardcoded
  external input paths.
- Removed duplicate/obsolete input and output-directory declarations from
  `[mobility]`. Matching and disambiguation loaders now require canonical
  shared-data and explicit stage-output declarations; redundant legacy path
  keys are rejected rather than retained as indefinite aliases.
- Defined the four source artifacts individually under `[mobility.outputs]`:
  `author_affiliations.csv`, `author_affiliations_unique.csv`,
  `author_inbreeding_proxy.csv`, and `author_articles.csv`. Mobility checks all
  required inputs and identifies the producing stage for missing generated
  artifacts. It never invokes matching or disambiguation.
- The optional source-runner file `professor_author_profiles.csv` is no longer
  written. This output behavior change was explicitly approved by the user;
  professor profiles remain available in memory for analysis.
- Relative paths continue resolving against the target repository root, not
  the current working directory. No general runner or mobility orchestrator
  was introduced. Configuration architecture and future-stage dependencies are
  described in `docs/ARCHITECTURE.md`; permanent rules were added to
  `.opencode/agents/migration.md` and a concise root `AGENTS.md` was created.

### Implementation and validation

- Reused `acib.common.titles`, shared researcher/author/affiliation fields,
  disambiguation selection contracts, and disambiguation ASJC parsing. Mobility
  keeps its GeoPackage contract and analysis fields stage-local.
- Kept the GeoPackage input field `type` distinct from the mobility output field
  `affiliation_type`, restoring the original output schema rather than leaking
  the input column name into the author-affiliation artifact.
- The workflow applies existing Pandera contracts to the final selection,
  matching output, article-author input, and GeoPackage. Added meaningful
  mobility output contracts for the four written artifacts. ID parsing remains
  non-coercing: final-selection identifiers accept exact integer, integral
  float, or digit-string representations without rewriting their input dtype;
  fractional and malformed identifiers are rejected. This accommodates the
  configured CSV's actual inferred ID dtypes without changing IDs.
- Reproduced the mixed-type warning on the configured target matching artifact:
  columns 27 (`person_functions`), 28 (`institute_link`), 34
  (`person_location_link`), and 35 (`orcid`). These are serialized/free-text,
  link, or identifier strings—not researcher IDs, author IDs, priorities, or
  affiliation IDs. Mobility now uses stable CSV inference and explicit string
  dtypes for those four fields; leading zeros in ORCID values are preserved.
  The schema check on the configured target metadata also passed.
- The configured-data run initially failed in parallel preparation because
  calling `set_index(column_name)` removed the temporary chunk-index column
  before a subsequent `drop`. The original wrapper sets the index from the
  Series and then drops the retained column. The target now matches that
  behavior. Regression tests cover the index-preserving parallel path, the
  missing-index fallback, and a 5,001-row sequential/parallel preparation
  comparison.
- All 38 source test functions were migrated to `tests/mobility/` with their
  scientific assertions intact. Added configuration/dependency, missing-input,
  schema/invalid-ID, DtypeWarning, chunk-index, metadata-join, and standalone
  workflow coverage. The workflow integration test verifies all four
  configured artifacts and confirms the professor-profile file is absent.

### Scientific regression and end-to-end results

- The two original mobility test files were run read-only with bytecode/cache
  writing disabled and `PYTHONPATH` pointed at the original source. Result:
  **38 passed**. The original repository was not modified.
- The migrated and added mobility tests passed, and the complete target suite
  passed: `uv run pytest` — **195 passed**, 24 warnings. Warnings were existing
  pandas `FutureWarning`s in mobility/name-matching affiliation aggregation and
  a multiprocessing `fork()` deprecation warning; no tests failed.
- Executed the configured full mobility analysis using the verified GeoPackage
  and current target-generated upstream artifacts, with all four outputs
  redirected to a temporary directory. Inputs: 33,275 author-selection rows,
  40,984 researcher-metadata rows, 690,089 article rows, and 118,198 GeoPackage
  affiliation rows. The run processed 781,091 article-author rows and 8,238
  author IDs, generated four schema-valid artifacts (46,564 author-affiliation
  rows; 9,267 unique affiliations; 8,279 author summaries; 480,971 author
  articles), and wrote no professor-profile file. Production mobility outputs
  were empty before the run and were not overwritten.
- Ran the original mobility algorithm directly against those same target input
  artifacts and the same scientific settings, writing only to a separate
  temporary directory. The four artifacts had matching columns, row identities,
  and values: zero differences in inbreeding classifications/statuses,
  publication-history and mobility indicators, affiliation histories, unique
  affiliations, and all compared article fields. The source reader emitted the
  mixed-type warning described above. Existing source output files from
  September were also inspected but were not used as the equivalence baseline:
  their upstream inputs are older and the files are not freshness-verified.

### Quality checks and remaining limitations

- `uv run pytest` passed (195 tests).
- `uv run ruff check .` passed after making Ruff and isort configuration
  consistent with `combine_as_imports = true`; four existing disambiguation
  import blocks were reformatted only to align the two linters.
- `uv run --no-project --with mypy mypy --config-file mypy.ini src/acib/`
  passed with no type errors. The specifically requested `uv run mypy` command
  is unavailable because mypy is not a project runtime dependency; the scoped
  uv invocation and pre-commit mypy hook both ran successfully. Mypy emitted
  notices for unrelated unused config sections.
- The first `uv run pre-commit run --all-files` attempt found two Flake8 line
  length issues and Black reformatted `src/acib/schemas/researchers.py` and
  `src/acib/pipeline/config.py`. Those lines were fixed; the full test and
  static checks were rerun after formatting. The final
  `uv run pre-commit run --all-files` passed all hooks: whitespace/end-of-file,
  YAML/AST/JSON/TOML/private-key checks, license insertion, Flake8, Black, mypy,
  and isort.
- The stored legacy mobility outputs do not match the current pipeline inputs
  and are not treated as current results. Same-input current source-vs-target
  execution showed exact equivalence. Stale-artifact detection remains
  unimplemented and is not implied by file existence or schema validity.
- The current configured mobility run and direct source comparison succeeded
  using the external paths in `[data]`. The configured sample uses files under
  the legacy repository, but this is a user-controlled external-data location,
  not a generated-artifact dependency or migration blocker. No dataset copies
  were made.
- No later stage was migrated, no scientific method was changed, and no commit
  was created.

### Approved mobility output follow-up

- The user approved changing `author_articles.csv` from one row per EID to one
  row per mobility author profile and EID. The output now aggregates all
  resolved `author_afids` and original `unmapped_id` values into semicolon-
  delimited columns while retaining the other article fields. Existing
  author/affiliation association and parent-resolution logic remains unchanged;
  rows without an author ID are excluded from this per-author export and
  integral IDs are retained as `int64`. This is an output-contract change only.
  Regression does not consume this artifact and continues reading the
  configured external article dataset.
- The user also approved stopping production of `author_affiliations_unique.csv`.
  The earlier decision to stop writing `author_articles.csv` is superseded:
  Mobility must persist the articles used for each profile's calculations,
  linked to `selected_author_ids`. Existing generated files are not changed
  until the user explicitly runs Mobility.
- Verification: `uv run pytest tests/mobility/ -q` — 74 passed, with four
  existing multiprocessing `fork()` deprecation warnings;
  `uv run pytest tests/integration/test_mobility_workflow.py
  tests/integration/test_stage_output_directories.py -q` — 5 passed. The
  original writer test was run read-only with bytecode/cache disabled — 1
  passed, confirming the source still writes the CSV. Target Ruff, mypy,
  pre-commit, and `git diff --check` passed. The intentional difference is
  limited to omitting that serialized artifact; the in-memory table and the
  other mobility outputs remain.
- The user clarified that the export must contain publications used for
  Mobility profile calculations, associated with the profile's
  `selected_author_ids`; `sc_id`/EID is not the output key. Therefore
  `author_articles.csv` contains one row per unique Mobility author-profile/EID
  pair after Mobility's affiliation and resolved-author filtering, preserving
  `selected_author_ids` and article metadata including `subtype`. Regression's
  existing external article input and behavior are unchanged.
- The existing Mobility-owned artifact path is retained, with one canonical
  output property and no duplicate configuration path. Its contract requires
  `author_ids`, `mobility_author_profile_id`, `selected_author_ids`, `eid`, and nullable
  `subtype`, permits extra article metadata, and validates unique
  profile/EID pairs. Its path derives from
  `[mobility.outputs].directory`; it is created only by explicit Mobility
  execution and is not made a regression dependency. Phase 4 tests and
  source-vs-target verification were subsequently completed after separate
  approval; see the subtype follow-up verification below.
- Read-only inspection of current outputs found that the 1894-era rows do not
  belong to the example profile `sc_id=22692`. They are associated with another
  Mobility row (`sc_id=67035`, `author_ids=16543152100`, first/last dates
  1894–1929, 82 unique articles); the `sc_id=22692` row has profile
  `author_ids=-8935890036669453` and dates 1985–2025. The descriptive-statistics
  sample (`n=7,837`) is not the full Mobility proxy (8,269 rows). Mobility
  currently accepts those old records because it has no absolute lower-year
  cutoff; excluding them from proxy calculations would be a separate
  data-selection behavior change requiring explicit approval.
- The user approved subtype-based article selection per analytical variable
  and explicitly declined any separate year-based treatment of the 1894-era
  profile. This Mobility-only implementation keeps Affiliation subtypes
  (`ar`, `cp`, `re`, `ch`, `sh`, `bk`, `dp`, `le`, `ed`, `no`) for affiliation
  histories, away/mobility years, and inbreeding classification. The Research
  subset (`ar`, `cp`, `re`, `ch`, `sh`, `bk`, `dp`) supplies academic age,
  first publication year, co-affiliation share, mean coauthors, publication
  count, and Mobility's publication ASJC summaries. Missing and unlisted
  subtypes are excluded from these views; no year cutoff is introduced.
  `first_date`/`last_date` and inbreeding's internal early-career evidence
  remain Affiliation-based, while the exported academic-age and first-year
  measures are Research-based. `author_articles.csv` records Affiliation-view
  profile/EID pairs and preserves each row's subtype. This is an approved
  scientific behavior change. Regression calculations
  (including regression-derived ASJC field shares, coauthor-core measures, and
  its first-year construction) are explicitly not changed in this Mobility
  stage and require a separate Regression-stage implementation.
- Phase 3 implementation checks for this follow-up: `uv run ruff check
  src/acib/mobility` passed; mypy passed for the 19 Mobility source files with
  only existing unused-configuration notices; `uv run pre-commit run --files`
  on the seven changed implementation/documentation files passed all
  applicable hooks after Black formatting; `git diff --check` passed. No tests
  were created, modified, or run. No configured Mobility outputs were
  regenerated, and no commit was created.

#### Phase 4 — approved subtype and Mobility artifact verification

- Added `tests/mobility/test_subtypes.py` to verify case/whitespace-normalized
  Research and Affiliation views; nullable and unlisted subtype exclusion;
  research-only academic age, first year, publication count, coauthors,
  co-affiliation share, and ASJC summaries; and Affiliation-based boundary dates,
  institution sets, inbreeding classification, affiliation history, and article
  export. Added a missing-subtype-column error test. Existing Mobility fixtures
  now explicitly declare their Research subtype.
- Updated Mobility artifact contract/configuration assertions and the Mobility
  workflow integration fixture for the configured `author_articles.csv`
  artifact. Phase 4 uncovered that the workflow still called the legacy
  author-article exporter, which omitted the approved profile and selected-ID
  fields. The Mobility producer now calls `unique_mobility_article_export`;
  the resulting artifact is verified as one row per profile/EID, retaining
  `selected_author_ids` and `subtype`.
- `uv run pytest tests/mobility/ -q`: **76 passed**, with four existing
  multiprocessing `fork()` deprecation warnings.
  `uv run pytest tests/integration/test_mobility_workflow.py -q`: **2 passed**.
  Full `uv run pytest tests/integration/ -q`: **26 passed, 1 failed**. The
  failure is in the unrelated statistical-matching workflow fixture, which
  omits its required `n_coauthors_50` field; no statistical-matching tests or
  code were changed.
- Ran the original Mobility input/professor tests read-only with bytecode and
  pytest cache writing disabled:
  `PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=../name-matching-playground/src uv run
  pytest -p no:cacheprovider ../name-matching-playground/tests/test_mobility_input.py
  ../name-matching-playground/tests/test_mobility_professors.py -q`: **38
  passed**, with 14 existing pandas/multiprocessing warnings. The original
  repository was not modified.
- For an all-Research (`ar`) synthetic fixture, source and target summaries
  matched exactly for academic age, first publication year, publication-history
  years, publication count, mean coauthors, co-affiliation share, mobility-year
  counts, inbreeding classification, and ASJC summaries. The mixed-subtype
  regression fixture verifies the intentionally different expected Research
  versus Affiliation results. No full research-data Mobility run was performed,
  and configured outputs were not regenerated.
- `uv run ruff check src/acib/mobility tests/mobility
  tests/integration/test_mobility_workflow.py` passed.
  `uv run --no-project --with mypy mypy --config-file mypy.ini
  src/acib/mobility tests/mobility tests/integration/test_mobility_workflow.py`
  passed with no type errors (existing unused-config notices only).
  `uv run pre-commit run --files` on all changed Python and documentation files
  passed all applicable hooks. No commit was created.
- After explicit Phase 4 approval, the existing mobility tests were updated to
  assert the changed output contract. `uv run pytest tests/mobility/`
  passed (60 tests) and `uv run pytest tests/integration/` passed (24 tests).
  Coverage checks grouped affiliations by author/EID, preserves distinct
  authors on the same EID, serializes resolved and original IDs, validates the
  schema, checks null author-ID handling and integer dtype, and confirms the
  removed unique-affiliation artifact is not written.
- Ran the original mobility tests read-only with bytecode and pytest cache
  writing disabled: 32 passed. A representative source/target comparison of
  author affiliation histories and scientific summary fields
  (`is_inbreeding_proxy`, status, publication-history years, and first/last
  affiliation sets) was identical. The intended CSV contract differences are
  tested separately.
- Final `uv run ruff check src/acib/mobility tests/mobility
  tests/integration/test_mobility_workflow.py` passed;
  `uv run --no-project --with mypy mypy --config-file mypy.ini
  src/acib/mobility tests/mobility tests/integration/test_mobility_workflow.py`
  passed with no type errors (mypy reported existing unused-config notices).
  Pre-commit passed all applicable hooks on changed files. Tests emitted 16
  existing mobility warnings and five warnings in integration tests: pandas
  `FutureWarning`s for affiliation-parent aggregation and multiprocessing's
  `fork()` deprecation warning. No tests failed.

## Phase 2 — `regression` code migration

### Configuration ownership and dependencies

- Regression's external article-author table, article-impact indicators, and
  optional disruption-indicator file are resolved from their canonical `[data]`
  entries. The author-level inbreeding input is resolved directly from
  `mobility.outputs.author_inbreeding_proxy`; it is not duplicated under
  `[regression]` and no upstream stage is automatically executed.
- Regression resolves relative external paths from the target project root and
  retains configured absolute external paths. Generated files never fall back
  to a legacy-repository output path.
- `article_impact_file_path` is an external dataset, not an output of the
  excluded `mobility_impact` stage. Regression has no dependency on
  `mobility_impact`.
- Regression outputs are explicitly declared in `[regression.outputs]`:
  `regression_input`, `professor_article_input`, three build diagnostics, model
  coefficients/statistics/descriptives, AIC/BIC reports, formulas, summaries,
  and the `latex_dir`/`plots_dir` collection roots. The future statistical-
  matching stage consumes `regression.outputs.regression_input` rather than
  declaring a duplicate input path.
- Regression's outcome groupings and aliases were moved from the source's
  `statistical_matching.dependent_variables` coupling to
  `[regression.outcome_metadata]`. The configured relative/absolute groups and
  labels are retained, and regression can run without the statistical-matching
  section. No statistical-matching code or configuration was migrated.
- The site-specific `run_regression.sh` Slurm/Apptainer wrapper was not
  migrated. The Python `regression_analysis.py` and `build_regression_input.py`
  entry points, `python -m acib.regression`, and the `regression-analysis` and
  `build-regression-input` commands are available without cluster-specific
  paths.

### Implementation and scientific behavior

- Added the separate `src/acib/regression/` package for input construction,
  fractional ASJC field shares, model fitting/diagnostics, tables, LaTeX, and
  the regression-suite plots. Reused `acib.common.titles`, mobility's author
  and ASJC summary helpers, and disambiguation's ASJC taxonomy where source
  semantics match.
- Regression validates the mobility proxy, the shared article-author input,
  optional impact/disruption data, generated researcher-level and
  professor-article tables, and coefficient/fit/descriptive outputs at stage
  boundaries. The same source article-author and mobility-proxy contracts are
  reused for those producer artifacts; regression-specific tables have their
  own contracts.
- Preserved the ten model specifications and configured model families: seven
  OLS outcomes and Negative Binomial for `n_public`. Also preserved
  `min_publications = 1`, `rebuild_input = true`, `drop_missing = true`,
  professor-title filtering, empty configured title exclusions, the 1996–2023
  impact eligibility window, fractional top-percentile aggregation, ASJC field
  shares/reference selection, NB/ZINB diagnostic policy `error`, and gradient
  tolerance `0.0001`. No scientific method or model specification was changed.
- The source regression package's module-level documentation said the default
  was nine models, but its actual model constants define ten. The target
  documentation now correctly says ten; model terms remain unchanged.
- The `regression_input` output is the canonical future statistical-matching
  artifact. `professor_article_input` remains available for the regression
  suite's professor-title plot and existing analysis helpers; the two plot
  families are written only under the configured `plots_dir`.
- Approved regression plot fix: the Model 9 prediction plot's non-OLS guard now
  considers only the plot's configured outcomes. The unrelated `n_public` Model
  9 Negative Binomial fit no longer suppresses the four-outcome OLS prediction
  figure. The user reported that the original pipeline produced this plot; the
  regression output run showed Model 9 OLS fits and an NB `n_public` fit, while
  only the professor violin PNG was present. Verification of the fix through
  regression tests and a source-comparison run remains pending Phase 4 approval.
- Fixed generated files retain their source filenames: the two prepared input
  artifacts, three input diagnostics, coefficient and fit-statistics tables,
  descriptives, AIC/BIC outputs, the inbreeding comparison, formula text, and
  summary text. Model-dependent LaTeX and plot files remain grouped under their
  explicitly configured collection directories.
- The regression builder validates the shared mobility article-author schema,
  mobility author-proxy contract, configured external impact/disruption
  contracts, and its researcher-/professor-level output contracts. Model
  coefficient, fit-statistic, and descriptive artifacts are also validated at
  the write boundary. Missing mobility inputs report the mobility producer;
  regression never executes mobility.
- `RegressionConfig` can either rebuild from external/mobility inputs or load
  its own previously generated `regression_input` artifact when
  `rebuild_input = false`. This checks the configured path and contract only;
  freshness is not established.
- The optional `disruption_indicator_file_path` remains unset in the checked-in
  sample, but if configured its sole declaration is `[data]`.
- Regression's fixed model outputs are individually configured, while
  model-dependent LaTeX tables and conditional figures are grouped under the
  configured `latex_dir` and `plots_dir`. No output root or legacy output
  filename is hardcoded in the regression package.
- The user approved updating the model-comparison LaTeX tables to the supplied
  template: sample size moves from the caption to the notes, the estimator row
  is omitted, and the requested labels and notes are used for OLS models with
  HC3 covariance. The coefficient/effect header row is omitted for mwPR,
  P(top x%), PP(top x%), and `n_public` comparison tables. Notes identify each
  table's actual dependent variable. Negative-binomial `n_public` comparison
  tables report AMEs and use NB-specific notes, including dynamic sample size
  and HC3/delta-method/z-test inference. Other estimator families retain
  estimator-appropriate notes. The sentences defining `Coef.` and adjusted
  $R^2$ are omitted from generated table notes wherever they previously
  appeared. Model estimates and scientific calculations are unchanged. Static
  checks passed; Phase 4 behavioral verification of this follow-up remains
  pending separate approval.

### Phase 3 — code migration report and Phase 4 gate

- `uv run ruff check .` passed.
- `uv run --no-project --with mypy mypy --config-file mypy.ini src/acib/` passed with no type errors across 79 source files; mypy emitted notices for unrelated unused config sections.
- `uv run pre-commit run --all-files` passed all applicable hooks, including Flake8, Black, mypy, isort, AST, TOML, and whitespace checks. The two plot modules intentionally select the Agg backend before importing pyplot; `.flake8` scopes their Flake8 E402 exemption, while Ruff passes without unused `noqa` directives.
- CLI `--help` smoke checks for `python -m acib.regression`, `scripts/regression_analysis.py`, and `scripts/build_regression_input.py` passed. Loading the configured regression settings resolved the mobility proxy, external article/impact paths, outcome groups/aliases, and all explicit outputs. The mobility proxy and external inputs exist; the regression output directory did not exist before implementation checks.
- Path resolution and configured-input existence were checked; output declarations and schemas are implemented, but the regression workflow and model fitting were not run, so end-to-end artifact validity and numerical equivalence remain unverified. Existing artifact presence/schema checks do not establish freshness; stale-artifact detection is not implemented.
- No regression tests were created, migrated, modified, or run during Phase 2, as required by the approval gate. Phase 4 coverage and verification are recorded below.
- The original repository remained read-only. No regression workflow or output write was run during Phase 2; production research outputs were not overwritten. No commit was created.

### Phase 4 — regression test migration and verification

- Migrated regression input aggregation, article/impact joins, professor article
  construction, ASJC label and field-share rules, model specifications and
  families, MLE diagnostics, model reporting, and plot behavior into
  `tests/regression/`. Added temporary-path integration tests for configured
  input building/reuse, LaTeX outputs, CLI/workflow flags, and regression
  artifacts. No tests for other stages were added or modified.
- Added canonical-configuration tests using a temporary TOML file: relative
  generated paths resolve from the target project root, external absolute paths
  remain absolute, and regression configuration loads without statistical-
  matching or mobility-impact sections. The regression input contract rejects
  duplicate researcher IDs and non-boolean inbreeding status values. Workflow
  reuse tests use missing upstream/external paths and verify regression can use
  its own configured input without executing mobility.
- Added coverage for the approved Model 9 plot fix: the fixture fits the four
  configured OLS plot outcomes plus an unrelated Negative Binomial `n_public`
  Model 9; writing to a temporary output directory produces
  `plots/model9_inbreeding_predictions.png` and the professor violin plot.
- Ran the original regression tests read-only with bytecode and pytest cache
  disabled using the target uv environment and `PYTHONPATH` set to the original
  source. `tests/test_regression.py`: **45 passed** (including parametrized
  cases). Original `tests/test_build_regression_input_script.py`,
  `tests/test_model9_inbreeding_prediction_plot.py`, and
  `tests/test_professor_violin.py`: **12 passed**. The source files were not
  edited.
- `uv run pytest tests/regression/` passed: **60 passed**, 3 statsmodels
  warnings (Poisson BIC deprecation and two ZINB numerical warnings).
  `uv run pytest tests/integration/` passed: **14 passed**, 5 pandas
  `FutureWarning`s from existing mobility/name-matching integration tests.
- A deterministic eight-row OLS fixture was fitted separately by the original
  and migrated implementations. Coefficients (`Intercept = -0.125`, inbreeding
  effect `0.75`, age effect `1.05`), R-squared (`0.9436893203883495`), AIC,
  BIC, observation count, and formula matched; the target assertion uses tight
  numeric tolerances. This is a representative model regression comparison,
  not a full-dataset comparison.
- `uv run ruff check tests/regression/ tests/integration/` passed.
  `uv run --no-project --with mypy mypy --config-file mypy.ini
  tests/regression/ tests/integration/` passed with no type errors in 8 test
  source files; mypy noted unrelated unused config sections. Pre-commit passed
  for all five changed regression test files, including Flake8, Black, mypy,
  and isort.
- Plot-specific legacy helper-script functions do not exist in the target
  package. Their input/configuration and file-output behaviors are exercised
  through the migrated plot classes and configured regression writer instead.
  No full research-dataset regression run was performed during Phase 4; the
  configured research outputs were not overwritten. No commit was created.

## Phase 2 — `statistical_matching` code migration

### Configuration, ownership, and implementation

- Added the independent `acib.statistical_matching` package and direct
  `load_statistical_matching_config` loader. The sole input resolves through
  `regression.outputs.regression_input`; selected ordered outcomes are configured
  under `[statistical_matching].outcomes`, and family/label metadata is derived
  only from `[regression.outcome_metadata]`. Matching introduces no local input
  path, aliases/types, or upstream auto-run.
- Declared nine CSV artifacts and `matching_formulas` individually, plus
  `latex_dir` and `plots_dir` collection roots. Added
  `scripts/statistical_matching_analysis.py`, the
  `statistical-matching-analysis` command, the module entry point, and the
  canonical-path plot-only utility.
- The CSV outputs are `balance_summary`, `covariate_balance`,
  `outcome_effects_long`, `adjusted_outcome_means`, `outcome_effects_wide`,
  `outcome_standard_errors_wide`, `method_diagnostics`, `propensity_scores`, and
  `propensity_scores_by_method`. The LaTeX and PNG filenames retain the source
  names within the configured collections.
- Input schema validation requires researcher identity and configured treatment,
  covariates, and outcomes while preserving additional producer columns. Missing
  regression artifacts identify the regression producer. Presence/schema checks
  do not establish freshness.
- Matching reads the producer artifact through regression's existing CSV/Parquet
  table reader and applies `RegressionInputOutputSchema` before configured-column
  checks. Each CSV table is validated against a matching-owned Pandera contract
  before its configured write; dynamic method and diagnostic columns are allowed.
- Centralized confirmed shared inbreeding, outcome, academic-age/year, and field/
  domain-share constants in `acib.constants`; regression and matching use those
  shared definitions directly.

### Behavior and migration gate

- Migrated current-source treatment parsing/preparation, PSM, ATT IPTW, CEM,
  entropy balancing, population-pooled-SD balance diagnostics, weighted outcome
  models and configured robust covariance. Preserved PP-only percentage scaling,
  two-decimal console/LaTeX p-values, relative/absolute LaTeX families, and the
  conditional absolute-outcome plot. `treated_value` remains inert as in source.
- The read-only source worktree had pre-existing changes to matching, outcome
  metadata, family reports, and absolute-outcome plotting when audited. Phase 2
  used that working-tree behavior as the approved reference; those source files
  and changes were not edited.
- Reuse includes regression's producer artifact contract and the lazy formula API
  helper only; matching does not depend on regression algorithms. The plotting
  helper consumes canonical configured outputs without duplicating input paths.
- No matching workflow/model fit against research data was run during Phase 2,
  and configured research outputs were not written. No tests were created,
  edited, migrated, or run during Phase 2. Phase 3 static checks were reported
  before the separate Phase 4 approval; Phase 4 verification is recorded below.

### Phase 4 — statistical-matching tests and verification

- Migrated the source statistical-matching suite, report, balance-diagnostic,
  workflow-output, and plot assertions into `tests/statistical_matching/` and
  `tests/integration/test_statistical_matching_workflow.py`. Added tests for
  canonical input/output path resolution, regression-owned metadata, absence of
  duplicate local paths/metadata, independent execution without mobility,
  producer and output contracts, strict balance threshold, zero-variance SMD,
  PSM tie/input ordering and control exhaustion, and EB's no-feasible-column
  case. No other stages' tests were changed.
- Ran the original selected source tests read-only with bytecode and pytest
  cache disabled through the target uv environment: the original
  `tests/test_statistical_matching.py`,
  `tests/test_matching_covariate_balance_plot.py`, and
  `tests/test_matching_propensity_overlap_plot.py` passed (**16 passed**).
  The selected matching-dependent-variable test from the original
  `tests/test_config.py` passed (**1 passed; 6 deselected**). The original
  repository was not edited.
- `uv run pytest tests/statistical_matching/` passed: **24 passed**, one
  `PerfectSeparationWarning` from the PSM no-control-group error-path case.
  `uv run pytest tests/integration/test_statistical_matching_workflow.py`
  passed: **7 passed**, no warnings. All integration output paths use temporary
  directories; no configured research outputs were written.
- A deterministic synthetic fixture was fitted using the original and target
  statistical-matching implementations. The source-derived PSM mwPR ATT was
  `-3.0`, robust standard error `0.2029223250`, and 95% CI
  `[-3.4002700049, -2.5997299951]`; the target test checks these values with
  justified tolerances. The fixture also verifies treated/control weight totals
  and zero maximum SMD across the four methods. This is representative coverage,
  not a full-data or all-estimator numerical comparison.
- `uv run ruff check tests/statistical_matching/
  tests/integration/test_statistical_matching_workflow.py` passed.
  `uv run --no-project --with mypy mypy --config-file mypy.ini
  tests/statistical_matching/ tests/integration/test_statistical_matching_workflow.py`
  passed with no type errors in five test source files; mypy emitted notices
  about unrelated unused configuration sections. Pre-commit passed for all
  five changed test files, including Flake8, Black, mypy, and isort.
- No full configured research-data matching workflow was run and no commit was
  created. Full-data scientific comparison and numerical comparison of every
  estimator/outcome remain outside this small-fixture verification.

## Final output-directory configuration refactor

The approved Phase 2 refactor changes every migrated stage to declare a single
`[stage.outputs].directory`. Fixed filenames remain owned by the producer's
stage constants and are exposed through output dataclass properties; consumers
reference those producer properties. Regression and statistical-matching
LaTeX/plot roots derive as `directory / "latex"` and `directory / "plots"`,
preserving dynamic filenames. Dependency properties are
`name_matching.outputs.resolved_researchers`,
`name_disambiguation.outputs.final_author_selection`,
`mobility.outputs.author_inbreeding_proxy`, and
`regression.outputs.regression_input`. Relative paths resolve from the project
root, absolute paths remain absolute, stages remain explicitly invoked, and
stale-artifact detection is not implemented. See `docs/ARCHITECTURE.md` for the
canonical specification.

## Approved dependency auto-execution

The project owner approved running a producer stage automatically when a
user-invoked stage is missing one of its configured generated inputs. The
dependency graph is explicit: disambiguation ensures matching; mobility ensures
matching and disambiguation; regression ensures mobility when it rebuilds its
input; statistical matching ensures regression's input artifact, building that
input without fitting the regression model suite. Name matching has no upstream
producer. Missing external datasets remain errors. Existing artifacts are
reused without freshness detection. To prevent accidental replacement,
auto-execution refuses partial producer output sets unless the producer's
explicit overwrite option is supplied. See `docs/ARCHITECTURE.md` and
`acib.pipeline.dependencies` for the canonical behavior.

## In-memory pipeline architecture refactor — `name_matching`

### Phase 1 baseline and dependency audit

- The actual dependency graph is not a simple stage chain. Matching consumes
  external researcher and candidate-author data. Disambiguation consumes the
  matching artifact plus external article-author and article-reference data.
  Mobility consumes matching metadata, disambiguation selections, and external
  article-author and GeoPackage data. Regression-input preparation consumes the
  mobility proxy plus external article/impact data; regression fitting consumes
  the prepared researcher-level table. Statistical matching consumes that
  regression-owned input and does not require fitted regression models.
- The synthetic baseline was run with configured outputs redirected to
  `/tmp/opencode/acib_pipeline_baseline_2026-11-04/`; the original repository
  and existing target outputs were not written. Matching, disambiguation,
  mobility, and statistical matching completed. A manifest with artifact
  schemas, dtypes, representative rows, and SHA-256 hashes is at
  `manifest.json` in that directory.
- Default `uv run pytest -q` fails collection because matching and
  disambiguation both contain a `test_workflow.py` basename. The compatible
  baseline command `uv run pytest --import-mode=importlib -q` passed **349 tests**
  with 26 warnings (pandas concatenation FutureWarnings, multiprocessing fork
  deprecation, ZINB optimizer RuntimeWarnings, and a propensity-model
  PerfectSeparationWarning).
- The synthetic regression workflow is not runnable from its current declared
  prebuilt input: `rebuild_input = false` is preserved, the artifact lacks the
  regression contract's `sc_id`, and direct `RegressionSuite` fitting also
  requires `n_away_years`, which is absent. Regression numerical equivalence is
  therefore not baselined by this synthetic run. The config was not changed.
- The existing mobility CLI currently ensures dependencies by running mobility
  when its proxy is missing, then invokes mobility again from the CLI itself.
  The baseline log confirmed two mobility analyses on a first run. Centralized
  execution must ensure a stage runs at most once per request while preserving
  standalone CLI behavior.

### Phase 2 — `name_matching` computation/persistence split

- Added `NameMatchingInputs` and `NameMatchingResult`. The result exposes the
  resolved-researchers table and the existing matched/possible/unmatched
  algorithm details. `prepare_name_matching_inputs` validates caller-provided
  DataFrames; `load_name_matching_inputs` handles configured CSV loading.
- Added `compute_name_matching`, which operates on in-memory inputs and returns
  a result without writing files, and `save_name_matching_results`, which owns
  schema validation, canonical CSV serialization, output-directory creation,
  overwrite protection, and the read-only source-tree guard.
- Kept `run_name_matching(config, overwrite=...)` as a compatibility wrapper
  returning the same DataFrame and writing the same configured artifact. No
  matching algorithm, priority, or configuration behavior was intentionally
  changed. Post-refactor scientific equivalence remains unverified pending the
  separately approved Phase 4 comparison.
- Ruff and mypy passed for the changed matching package; all applicable
  pre-commit hooks passed. No tests were modified in this phase.
- Future reuse: the new in-memory matching result is intended to feed
  disambiguation directly in the next approved stage. Mobility already has an
  in-memory `InbreedingResult`; regression input building and statistical
  matching also expose useful result objects that can be integrated later
  without changing their scientific logic.

### Phase 4 — `name_matching` verification

- Added workflow integration coverage for computation without output-directory
  creation, explicit result persistence, output schema/decision fields, and
  overwrite protection. Added an adapted original-source test for inferring
  ASJC codes from organization metadata while preserving configured codes. The
  existing matching unit and workflow tests cover source-derived ID handling,
  affiliation normalization, strategy priorities, and matching edge cases.
- `uv run pytest --import-mode=importlib tests/name_matching/
  tests/integration/test_name_matching_workflow.py -q`: **42 passed**, 5
  existing pandas concatenation FutureWarnings.
- `uv run pytest --import-mode=importlib -q`: **351 passed**, 26 warnings. The
  warnings are the existing pandas concatenation FutureWarnings, multiprocessing
  fork deprecation warnings, ZINB optimizer RuntimeWarnings, and statistical
  matching PerfectSeparationWarning. The default pytest import mode still has
  the previously documented duplicate `test_workflow.py` basename collection
  conflict; importlib mode was used for the complete run.
- Executed the original repository's `scripts.match_author_names.run_name_matching`
  against the same synthetic researcher and candidate-author CSVs, writing only
  under `/tmp/opencode`. The original and migrated output had the same 23
  researcher/author/priority/EID decisions, in the same order. The complete CSV
  is **not** equivalent: the original source output had 30 columns while the
  migrated output had 31; notably, the migrated output preserves additional
  source researcher metadata (including `historical_identifier`) and the
  original source output did not preserve the same `person_fullname` values.
  This metadata/serialization difference predates this computation/persistence
  split and was not changed here; therefore only matching decisions, not the
  complete source artifact, are confirmed equivalent. No approved behavior
  change was implemented in this phase.
- Independently compared the in-memory computation plus writer and the CLI
  artifact against the pre-refactor synthetic baseline. Both matched the
  baseline CSV byte-for-byte (SHA-256
  `0bf640a3911861c9a90649e20f8b19309f42e8e287757390193663bbc193aa99`). The
  historical baseline file was generated by the target's pre-refactor code;
  this verifies the new split preserved existing target serialization.
- Ruff passed for matching source and the scoped tests. Mypy passed for the
  same files with no type errors; it emitted existing unused-config notices.
  All applicable pre-commit hooks passed on the final changed files. No
  configuration or notebook files were changed.
- Limitation: synthetic regression fitting remains unverified for the reason
  recorded above; this was outside the selected matching-stage comparison.

## In-memory pipeline architecture refactor — `name_disambiguation`

### Phase 1 audit and approved design

- The artifact graph for this stage is `name_matching.outputs.resolved_researchers`
  plus the external article-author and article-reference datasets to
  `name_disambiguation.outputs`. Mobility consumes the disambiguation-owned
  `final_author_selection`; regression also consumes selection data downstream.
  These dependencies are artifact-specific and do not make the five-stage
  migration order a simple computation chain.
- The target already contained the source-derived scoring, clustering, and
  selection implementation, input/output contracts, reports, CLI, and producer
  dependency handling. This pass separates their I/O and compute interfaces; it
  does not port or revise algorithms. `add_inferred_asjc_columns` and shared
  title classification are reused. Disambiguation's own normalization remains
  distinct where its whitespace/missing-value behavior differs from matching.
- The approved API accepts in-memory matching rows and the two evidence tables,
  returns all per-batch data and the four collected analytical tables, and
  provides an explicit writer. `run_name_disambiguation` remains a compatibility
  wrapper with its existing DataFrame return, configured writes, and
  `enable_reporting` console behavior. The CLI continues to ensure the missing
  matching producer artifact through the existing dependency layer.

### Phase 2 — computation/persistence split

- Added `NameDisambiguationInputs` and `NameDisambiguationResult`. The result
  retains per-researcher `BatchDisambiguationResult` objects, pair decisions,
  cluster membership, final selections, and selection-score diagnostics.
- `load_name_disambiguation_inputs` reads the canonical matching artifact and
  external CSV/Parquet evidence paths. `prepare_name_disambiguation_inputs`
  validates already-loaded DataFrames with the same matching, article-evidence,
  and citation-edge schemas. Relative/absolute path resolution remains in the
  existing config loader; no TOML declaration changed.
- `compute_name_disambiguation(inputs, config)` applies the existing scoring
  preparation, thresholds, batch service, and output collectors in memory. It
  neither reads nor writes files nor prints reports. `save_name_disambiguation_results`
  persists an existing result through the canonical output properties, existing
  Pandera contracts, and the same CSV/text/JSONL formats. The compatibility
  `write_all_outputs` entry point remains available for per-batch results.
- No scientific, threshold, classification, selection, or artifact contract
  changes were intended. The CLI continues to invoke the existing configured
  producer when its required generated matcher artifact is missing; missing
  external evidence remains an error. Artifact existence and schema validity
  are distinct from freshness: existing artifacts receive no stale detection.
- Phase 4 coverage includes the stage's migrated unit/workflow tests and an
  integration case that supplies all inputs in memory, verifies compute creates
  no output directory, then explicitly saves and checks persisted tables and
  artifacts. The focused command
  `uv run pytest --import-mode=importlib tests/name_disambiguation/ tests/integration/test_name_disambiguation_workflow.py -q`
  passed: 74 tests.
- `uv run pytest -q` could not collect because two stage directories contain
  the same test module basename (`test_workflow.py`); default import mode loaded
  the disambiguation module for matching. With
  `uv run pytest --import-mode=importlib -q`, the full suite passed: 352 passed.
  It reported 26 warnings: NumPy concatenation future warnings, multiprocessing
  fork deprecations, statsmodels runtime warnings, and a perfect-separation
  warning. No tests were skipped.
- A representative synthetic run of the unmodified original repository was
  compared with the target. Pair decisions, clusters, and score diagnostics
  were byte-identical. All 17 final-selection rows and every shared selection
  field other than `inferred_asjc_labels` were identical. The target supplies
  ASJC labels and report details/formatting absent from original source, so the
  final-selection CSV and both reports differ bytewise. This is an existing
  source-versus-target difference, not an intended change in this in-memory
  refactor; it is recorded as a compatibility limitation, not represented as
  complete source equivalence. The pre-refactor target baseline and refactored
  outputs were byte-identical across all six artifacts.
- Dependency/path tests and configured producer behavior remain covered by
  existing CLI/dependency integration tests in the full suite; the direct
  in-memory path intentionally performs no producer execution. Missing external
  evidence remains an error, and no freshness behavior is claimed.
- Final Ruff passed for the stage source and tests; mypy passed for stage source
  with no type errors (and existing unused-config notices). All applicable
  pre-commit hooks passed on changed files after Black formatting.
- Ruff, mypy, and `compileall` passed for `src/acib/name_disambiguation`.
  Mypy reported the existing unused-config notices. All applicable pre-commit
  hooks passed on the changed files after Black formatting; Flake8, Black,
  mypy, and isort all passed in the final run.
- The follow-up notebook `notebooks/disambiguate_author_names.ipynb` now reads
  the same synthetic TOML configuration, ensures the configured matcher
  dependency, loads validated inputs, and calls `compute_name_disambiguation`
  directly. It displays all result tables and per-researcher batch details, plus
  descriptive plots, without calling the persistence API or writing
   disambiguation artifacts. This is a notebook execution/presentation change;
   it does not change scientific behavior or pipeline configuration.

## Mobility configured in-memory API follow-up

- Added `MobilityInputs` and `load_mobility_inputs(config)` to load the
  canonical configured researcher-selection and matching artifacts plus the
  external article-author and affiliation datasets, validating their existing
  contracts. Added `compute_mobility(inputs, config)` to apply the current
  metadata enrichment, optional professor preparation, scientific options, and
  output validation, returning the existing `InbreedingResult` without writing
  files. The notebook now uses those stage APIs rather than assembling the
  low-level analyzer call or manually wiring metadata.
- `run_mobility(config)` remains the compatibility persistence path: it retains
  the read-only-source output guard and writes the same three configured
  artifacts from the returned in-memory result. The in-memory loader resolves
  producer-owned upstream paths but does not run producer stages; missing
  generated artifacts must be prepared through explicit stage execution. No
  freshness/staleness detection or scientific behavior change is introduced.
- Added Phase 4 coverage for configured loading, in-memory computation without
  output-directory creation, exact CSV persistence equivalence between the
  in-memory result and compatibility runner, explicit CLI dependency invocation,
  and missing matching/disambiguation/mobility artifact producer execution.
- Before the warning cleanup, `uv run pytest tests/mobility/ -q` passed 61
  tests and the full suite passed 354 tests. These were superseded by the
  post-cleanup verification below.
- Executed all code cells in `notebooks/inbreeding_detection.ipynb` against the
  configured synthetic inputs: 3 profile summaries, 5 affiliation-history rows,
  and 11 per-profile article rows were produced in memory. The configured
  mobility output directory remained absent.
- Compared the source repository's mobility analyzer against the target
  `compute_mobility` on the same configured synthetic inputs and options. The
  79-column/3-row author summary and 13-column/5-row affiliation history were
  exactly equal. The 15-column/11-row author-article tables were equal after
  normalizing IDs to strings, which accounts for the already-approved target
  text-serialization contract. No unexpected scientific differences were
  observed. The source repository remained read-only.
- Ruff and mypy passed for the mobility package; mypy emitted only the existing
  unused-config notices. All applicable pre-commit hooks passed for the
  changed implementation, tests, notebook, and migration record. No commit was
  created.
- The notebook exposed pandas concatenation `FutureWarning`s when optional
  affiliation-parent columns were entirely empty. Mobility now omits only
  all-missing candidates before applying the same parent precedence, preserving
  selected values and the existing inferred dtype while avoiding the warning.
  A regression test checks both the IDs and `int64` dtype for this case.
  Source-comparison results remained unchanged after this adjustment.
- Post-cleanup verification: `uv run pytest tests/mobility/ -q` passed **62**
  tests with four multiprocessing fork-deprecation warnings;
  `uv run pytest tests/integration/ -q` passed **27** with two existing
  name-matching pandas `FutureWarning`s; and
  `uv run pytest --import-mode=importlib -q` passed **355** with 12 warnings
  (five name-matching pandas `FutureWarning`s, four multiprocessing fork
  deprecations, two statsmodels numerical warnings, and one
  `PerfectSeparationWarning`). Importlib mode avoids the known duplicate-module
  collection conflict. Re-executing the notebook produced no affiliation
  concatenation warnings; the Agg headless backend emitted its usual display
  warning. Ruff, mypy, and all applicable pre-commit hooks passed.

## Hierarchical ASJC pair scoring — Name Disambiguation follow-up

- Approved behavior change: replace the two additive subject-area components
  with one `subject_area_overlap` component. Compare the union of reported
  article and profile ASJC codes for each candidate. Exact shared specific
  subcategories award 3.0, otherwise shared parent categories award 1.5, and
  no overlap awards zero. A reported general code such as 1100 supports only
  parent-level evidence; no specific codes are inferred from general,
  missing, or unrecognized values. Two-digit broad codes are not scored.
- The existing article evidence contains detailed codes. Retain them in the
  in-memory index alongside the existing article parent view, which final
  cluster selection still uses. No new inputs, paths, dependencies, or output
  columns were introduced. The component name and reason change in the pair
  evidence and reports; all other scoring rules, thresholds, clustering, and
  selection logic are unchanged.

### Phase 4 verification

- A replay for researcher `67944` (`26039304800` and `8618460500`) through the
  production input projection gives **9.5 → 8.0**. The ASJC contribution is
  **4.5 → 3.0**, with 14 shared specific codes; the other score components,
  cluster membership, and selection diagnostics are unchanged. Both scores
  exceed the existing threshold of 6.0, so the false merge remains. The earlier
  **19.5 → 18.0** diagnostic bypassed that projection and included
  funding-sponsor and acronym fields outside the stage contract, accounting
  for the extraneous +10 grant score.
- Ran the original disambiguation implementation from a read-only archive
  of `name-matching-playground` (`name-disambiguation` at `1d5ab4c`) and both
  target variants against the same synthetic inputs at thresholds 6.0 and 3.0.
  Across 17 researchers and five pairs, target before/after pair labels
  were unchanged; the only score change was the intended ASJC reduction
  **28.5 → 27.0**. The cluster, selection, and selection-score CSVs were
  byte-identical across target variants. The original already differed from
  the target baseline on three pair labels due to temporal conflict handling
  and on three coauthor scores. The original source suite passed 58 tests;
  three fixture-dependent tests failed because `data/disambiguation/author.csv`
  is absent in the original checkout.
- Integration coverage verifies CSV/text/JSONL evidence, explicit CLI
  invocation from another working directory, repository-root resolution
  of relative inputs, absolute output directories, producer execution only
  when its artifact is missing, rejection of an invalid existing artifact,
  and early failure on missing external evidence. Reusing a present, valid
  artifact does not imply freshness; stale detection is still absent.
- The focused disambiguation, workflow, dependency, and output-path suite
  passed **95 tests**. The full suite with importlib mode had **757 passed,
  three failed**, and 12 warnings. All three failures also occur on the
  pre-change target commit: statistical-matching fixtures lack
  `n_coauthors_50`. No production artifacts or database records were changed.

## Paired publication addresses — Name Disambiguation follow-up

- Approved change: `publication_address_match` still contributes at most 2.0
  points, now only for a shared normalized city–country pair. The report
  displays the paired city and country. The separate author-linked address
  rule, other components, thresholds, clustering, and selection are unchanged.
- Preserve positions in semicolon-delimited fields on each article row; skip
  misaligned lists and omit incomplete pairs without shifting positions.
  Indexed addresses are still article-level evidence and can come from
  coauthors. No new input fields, paths, artifacts, or dependencies were
  added to the pipeline configuration.
- Reuse the already declared country-converter and GeoNames data through
  `acib.common.geography`. Normalize recognized countries to ISO alpha-3
  and resolve unambiguous city aliases within that country. If a city cannot
  be resolved, retain its normalized spelling. Missing or unknown countries
  do not contribute. This does not verify that the reported country is
  geographically correct. Pandas splits, aligns, and explodes the columns in
  bulk; geographic lookups are cached and performed only for distinct raw pairs.

### Verification of paired publication addresses

- The corresponding original address-scoring assertion was already covered
  by the migrated suite. Added cases for country and city aliases, swapped
  pairs, unmatched and missing values, unequal list lengths, blank positions,
  and evidence split across articles. The configured CSV workflow now checks
  the normalized pair in the evidence CSV, text report, and JSONL report.
- A controlled comparison against `name-matching-playground` at `1d5ab4c`
  confirmed that identical addresses still score 2.0 and unrelated addresses
  still score zero. Swapped and misaligned addresses now score zero rather
  than 2.0, while `Wien / Österreich` and `Vienna / AT` now score 2.0 rather
  than zero. A scoped replay of researcher `67944` found seven shared pairs:
  the address contribution remains 2.0, the total remains 8.0, and both
  candidates remain selected. No full production replay was performed.
- Disambiguation: **95 passed**. Integration and dependency tests: **34
  passed**, two existing warnings. Full suite in importlib mode: **772
  passed**, 12 existing warnings. Three relevant original tests passed
  (58 deselected). Existing CLI and dependency tests covered root-relative
  resolution, external inputs, artifact validation, and missing matcher
  execution; no freshness checks were introduced. Ruff and applicable
  pre-commit hooks, including mypy, passed.

## Direct author addresses — Name Disambiguation follow-up

- Approved: `author_address_match` awards 4.0 once when two Scopus profiles
  share a complete normalized city–country pair. Use the original direct
  affiliation IDs from `[data].candidate_authors_file`, including historical
  as well as current links. Do not use parent-mapped matcher affiliation IDs,
  publication addresses, or independently aggregated profile columns.
- The existing `[data].author_affiliations_file_path` enables the lookup; an
  omitted declaration leaves disambiguation usable with no address evidence
  from either rule. A declared but missing file is an external-input error, not a
  producer trigger. Both paths retain repository-root/absolute resolution.
  The name-matching output remains the only generated dependency and
  determines the eligible Scopus profiles. No output paths, schemas, or
  freshness checks were added.
- Open the GeoPackage read-only and project a single location layer with
  unique positive affiliation IDs and nullable city/country text. Join the
  projected original author-affiliation links for matched profiles in bulk,
  normalize distinct complete pairs through `acib.common.geography`, and
  share the resulting index across scoring workers. Missing locations do
  not contribute. This measures a shared location, not verified identity
  or simultaneous employment.
- Approved: `publication_address_match` awards 2.0 once when there is a shared
  coauthor city–country pair not already qualifying for the 4.0 direct rule.
  Use only the source positions in `author_ids` and `author_afids`, not
  independently aggregated publication fields or profile metadata. Skip
  unaligned rows, preserve blank slots, and exclude both scored profiles
  from the address owners. Addresses for both rules use the same normalized
  direct GeoPackage lookup; unavailable locations do not contribute.
- A read-only audit found position-aligned
  `author_ids` and `author_afids` fields in 689,940 of 690,089 article rows;
  149 lacked at least one field, and no nonempty lists had unequal lengths.
  Empty affiliation slots must retain their positions. Mobility already
  consumes this positional encoding; consider reusing its parsing semantics
  independently of its parent-affiliation mapping. Disambiguation's existing
  `affiliation_city` and `affiliation_country` fields do not identify the
  author of an affiliation and must not be used to infer coauthor locations.

### Phase 4 verification of direct and coauthor addresses

- The CLI fixture builds a missing matcher from another working directory,
  reuses a valid artifact without a freshness check, and rejects invalid
  artifacts or missing external evidence. It also verifies root-relative
  GeoPackage resolution and rejection of an invalid GeoPackage. The workflow
  fixture exercises a historical direct affiliation, distinct IDs and
  normalized aliases, exclusion of the shared direct pair from the coauthor
  rule, the configured candidate CSV encoding, and evidence persisted in CSV,
  text, and JSONL.
- Compared both address components with original `name-matching-playground`
  commit `1d5ab4c`: direct plus the same publication address changed from
  `(4, 2)` to `(4, 0)`; a city/country cross-match with focal-only publication
  evidence changed from `(4, 2)` to `(0, 0)`; independent usable coauthor
  evidence preserved `(4, 2)`. Two related original tests passed
  (59 deselected).
- Replayed the pre-change address behavior and the new rules from the same
  saved matcher artifact, article and citation inputs, and 6.0/3.0 thresholds,
  writing only to temporary directories. The baseline replay matched all
  9,220 pair scores and labels in the saved `disambiguation` run; cluster
  and final-selection CSVs were byte-identical to the saved baseline.
- Holding non-address evidence fixed, scores increased for 9,215 of the
  9,220 pairs (+2: 5,911; +4: 3,296; +6: 8); five were unchanged. There
  were 874 upward raw-score crossings at 3.0 and 937 at 6.0, with no
  downward crossings. Decision labels changed for 937 pairs: 632 distinct
  to possible, two distinct to same author, and 303 possible to same
  author. Raw-score crossings and label changes are not interchangeable
  because existing conflict and weak-name rules can override thresholds.
- In the two actual runs, cluster membership changed for 189 of 32,379
  researchers, cluster counts went from 34,791 to 34,596, and selected
  profile sets changed for 139 researchers (35,806 to 35,991 selected
  researcher–profile links). Manual selection dropped from 135 to 104.
  One pair, for `52660`, acquired a pre-existing hash-order-dependent
  `given_gender_conflict` across the replay processes. Its address-only
  score was 19.0 to 21.0, rather than the observed 19.0 to −79.0. Holding
  non-address evidence fixed and rechecking that pair with the existing
  clustering and selection functions gives 188 changed memberships,
  34,595 clusters, 138 changed selected profile sets, and 35,992 selected
  links. No gender rule was modified.
- For the production files, a standalone normalized location and direct-link
  load took 11.70 seconds in one local run and produced 110,041 affiliation
  locations and direct address evidence for 36,214 Scopus profiles. This is
  not a benchmark of the full disambiguation workflow.
- A scoped replay of `67944`, using the full matcher corpus for first-name
  frequencies, changed the score from 8.0 to 12.0 (confidence 0.881 to 0.953).
  The direct match was `vienna / AUT` (+4.0); Vienna was excluded from the
  coauthor evidence. Boston, Darmstadt, Freiburg, Karlsruhe, Leiden, and
  Stanford remained (+2.0 once). The name and ASJC contributions remained
  +3.0 each. The pair remained `same_author` and both profiles remained
  selected in cluster `8618460500`. The known false merge was not fixed.
- Disambiguation: **100 passed**. Integration and pipeline dependencies:
  **34 passed**, two existing warnings. Full suite in importlib mode:
  **777 passed**, 12 existing warnings. Ruff, mypy, applicable
  pre-commit hooks, and `git diff --check` passed.

### Direct author addresses as report-only evidence

- Approved follow-up: reduce `author_address_match` from 4.0 to 0.0 while
  retaining the matched pairs and explanation in the existing evidence
  artifacts. In the preceding replay, 9,215 of 9,220 candidate pairs shared a
  direct address, so the rule added almost the same bonus to every pair.
- Shared direct pairs remain excluded from `publication_address_match`,
  which still awards up to 2.0 for additional coauthor locations. The
  current affiliation ID rule, thresholds, clustering and selection logic,
  canonical inputs, and artifact contracts are unchanged.

#### Phase 4 verification of the zero-weight change

- Unit coverage verifies that a direct match stays in the evidence without
  changing the raw score, confidence, or pair label. The configured
  workflow verifies the 0.0 component in CSV, text, and JSONL while the
  independent coauthor match still scores 2.0. CLI tests cover external
  paths and input validity, explicit invocation, and missing matcher
  execution and reuse; there is no freshness check.
- Reclassified the 9,220 saved pair decisions from the +4 replay with all
  other evidence held fixed. Of these, 9,215 decreased by 4.0 and five
  were unchanged. Raw scores crossed 3.0 downward in 1,654 pairs and 6.0
  downward in 2,126 pairs. Labels changed in 1,984 pairs: 1,247 possible
  to distinct, 735 same author to possible, and two same author to
  distinct. This comparison did not rerun clustering or selection for
  the full corpus.
- Recomputed `67944` from the configured evidence and full matcher
  name-frequency corpus. Its score fell from 12.0 to 8.0 and confidence
  from 0.953 to 0.881. Only the direct-address weight changed; the
  coauthor address still scored 2.0. The pair remained `same_author`,
  with both profiles selected in cluster `8618460500`.
- Disambiguation: **101 passed**. Integration and dependency suites:
  **34 passed**, two existing warnings. Full suite: **778 passed**,
  12 existing warnings (`uv run --no-sync pytest --import-mode=importlib
  -q`). Two related original tests at `1d5ab4c` passed (59 deselected);
  the zero weight is an intentional divergence from the original +4.

### Shortened primary surnames — Name Disambiguation follow-up

- Approved: add one soft `shortened_primary_surname` component at −3.0
  when one normalized primary surname is a strict subset of the other's
  whole surname tokens. The weight is fixed and not calibrated to case
  `67944`. Shared aliases do not erase the distinction between the primary
  surnames. Missing primary surnames, full spelling equivalents (including
  fused forms), identical token sets in any order, and exact swaps of
  complete primary given-name and surname fields do not incur the penalty.
- Reuse the existing canonical primary fields and shared surname tokenizer
  without changing name matching or legacy name evidence, including its
  more permissive swap detection. A pair can still reach the existing
  threshold with sufficient other evidence. No path, config, input,
  dependency, threshold, clustering, or selection logic changed.
- Text evidence includes an explicit line; CSV and JSONL carry the
  component in the existing evidence lists when the penalty applies.

#### Phase 4 verification

- Unit tests cover symmetry, reordered compounds, fused spellings,
  missing names, exact primary swaps, variant-only overlap, and a strong
  identity anchor. The configured integration fixture verifies the same
  −3 component in CSV, text, and JSONL, while the existing CLI tests verify
  path resolution, validity, explicit invocation, and missing matcher
  execution and reuse. No freshness check was added.
- **113** disambiguation tests and **34** integration and dependency tests
  passed. The full suite passed **790** tests with 12 existing warnings
  (`uv run --no-sync pytest --import-mode=importlib -q`). Ruff, mypy, and
  applicable pre-commit checks passed. In the read-only source archive
  (`1d5ab4c`), eight related tests passed; a focused score comparison
  preserved the original outcomes for transliteration, fused spelling,
  and a complete swap, with the approved −3 difference in the shortened
  surname example.
- Re-scoring the 9,220 saved production pairs while holding all other
  evidence fixed applied −3 to 1,744 pairs. Of these, 140 fell from
  `same_author` to `possible_same_author` and 243 fell from
  `possible_same_author` to `distinct`. The raw score crossed 3.0
  downward in 288 pairs and 6.0 downward in 178 pairs.
- With saved pair evidence and the existing cluster and selection code,
  `67944` changed from 8.0 to 5.0 and from one cluster to two; the existing
  current-affiliation selection chose only `26039304800`. As a potential
  pair-level recall regression, two links for `19847` lost their `same_author`
  label although the University of Graz publicly documents that its
  Karin Ardjomand-Wölkart also used Karin Wölkart. Other links nevertheless
  kept that cluster and selection unchanged. The known mixed-profile case
  `45141` also remained unchanged. These checks do not establish the
  purity of every associated Scopus profile or corpus-wide accuracy.
- Both controlled CLI replays completed in separate temporary directories
  using the same configured inputs and `PYTHONHASHSEED=2`. Every existing
  evidence component was identical across all 9,220 pairs. The full replay
  reproduced the saved-evidence score and label changes and confirmed the
  `67944`, `19847`, and `45141` outcomes. For `67944`, confidence dropped
  from 0.881 to 0.777 and selection became `assigned_by_current_affiliation`.
- Across 32,379 researchers, cluster count rose from 35,074 to 35,149
  (75 researchers with changed memberships). Selected profile sets
  changed for 68 researchers; selected researcher–profile links declined
  from 35,524 to 35,420. Manual selections rose from 206 to 234, with all
  28 transitions going from automatic to manual. The fixed-seed baseline
  differs by one manual case from the earlier saved run, not from the
  penalty itself. No production artifacts were replaced.

### Original structured names for the shortened-surname rule (superseded trial)

- Approved: use the original candidate CSV's structured `surname` and
  `given_name` for the −3 rule without changing Name Matching or the names
  used by any other scoring or selection rules. The CSV's display name and
  variant list do not supply structured name evidence. For `22250`,
  the source surname is `Koiner` on both profiles despite the matcher-derived
  `Koiner-Erath` form; `67944` retains different structured surnames.
- Read `[data].candidate_authors_file` with the existing candidate encoding
  even without a GeoPackage. When address evidence is enabled, read names
  and direct affiliation links in the same CSV pass. Validate the required
  ID projection and restrict it to matched Scopus IDs. Repeated rows with
  the same normalized nonblank surname agree; conflicting surnames are
  unavailable, not resolved by row order. For a pair with either surname
  unavailable, use both matcher-derived names. Otherwise, the existing
  full-swap exception uses only structured given names; missing or conflicting
  given names do not establish a swap.
- Reports identify the name source for penalties and record when original
  structured evidence prevents a matcher-derived penalty. No output columns
  or TOML fields were added. Relative paths still resolve from the repository
  root; absolute paths remain external. A missing configured candidate file
  is an external-input error, not a producer trigger. Matching remains the
  sole generated dependency and no freshness check was added.
- Future work: preserve structured profile names alongside search names in
  the matching artifact only after separately evaluating that contract and
  whether to distinguish preferred-name matches from display-name matches.

#### Phase 4 verification

- Added coverage for symmetric scoring, complete structured field swaps,
  missing given names, pair-level fallback, consistent and conflicting
  source rows, and source attribution in CSV, text, and JSONL. The CLI
  integration verifies root-relative and absolute paths, the configured
  external candidate-file requirement without a GeoPackage, explicit
  invocation, and the existing missing/invalid/present matcher behavior.
- Disambiguation: **117 passed**. Integration: **31 passed**, two existing
  warnings. Full suite (`uv run --no-sync pytest -q`): **797 passed**, 12
  existing warnings. Ruff, mypy, applicable pre-commit hooks, and
  `git diff --check` passed. Six relevant surname and compound-name tests
  in the original source archive (`1d5ab4c`) also passed, with 55 deselected.
  The original predates this penalty and is not the reference for its
  approved behavior.
- Holding the other evidence fixed in the 9,220-pair comparison, 52
  penalties were removed and 36 were added. Nine pairs went from possible
  to same author, and one went in the opposite direction. Recomputing
  affected clusters and selections reproduced their saved baseline first.
  `22250` rose from 5.5 to 8.5 and selected both Koiner profiles. `67944`
  stayed at 5.0 with only `26039304800` selected. `74607` and `83071`
  retained their previous cluster membership and selection.
- The broad substitution is not recommended for production. It also
  merges Thomas Karl (Salzburg biosciences) into Thomas Karl Hannl
  (`2063`, BOKU chemical and energy engineering), and a new edge between
  thoracic surgeon Michael Rolf Müller and dentist Michael Müller-Kern
  causes a manual case (`41992`) to receive four automatic links. The
  new `same_author` edge for `79250` links an education researcher and a
  plant scientist, although it does not change the final selection. The
  new penalty for `37332` separates two profiles: the MedUni Vienna ethics
  register independently lists Sophie Brunner-Ziegler as an angiology
  investigator and Nicole Sophie Brunner as a thesis student in 2021.
- A narrower counterfactual, clearing an existing penalty only for two
  identical normalized structured surnames, would affect 30 scores and
  promote only `22250`, `51127`, and `62660` on this baseline. This
  alternative was not implemented.
- The separate full CLI replay (`PYTHONHASHSEED=2`) confirmed the
  counterfactual: all other pair evidence was identical for all 9,220
  pairs. Across 32,379 researchers, cluster membership and selected
  profile sets changed for six researchers each. Clusters decreased from
  35,149 to 35,145, selected researcher–profile links increased from
  35,420 to 35,428 (nine added and one removed), and manual cases decreased
  from 234 to 232. The replay wrote only to a temporary directory; no
  production artifacts were replaced.

### Identical structured surnames as a penalty exception

- Approved: apply the baseline −3 rule to matcher-derived primary names,
  including its existing fused-spelling and full-field-swap exceptions.
  Suppress an otherwise applicable penalty only if both original candidate
  profiles have the same unambiguous nonblank normalized `surname`. Missing,
  contradictory, or unequal source surnames leave the baseline result alone.
  Structured given names, display names, and aliases do not decide this
  exception. It never creates a new penalty or supplies positive points.
- CSV, text, and JSONL reports record suppression as a zero-weight
  `shortened_primary_surname` component with the matching source surname.
  Name Matching and all other scoring rules, thresholds, clustering, and
  selection logic are unchanged.
- Reuses the existing canonical candidate-file path, encoding, identifier
  validation, and optional shared read with address evidence. No new
  path, artifact, or schema; existing path resolution, external-file errors,
  and missing-matcher producer behavior are unchanged. No freshness detection.

#### Phase 4 verification

- Tests cover matching source surnames despite missing or different given
  names, different source surnames, structured field swaps, missing and
  conflicting source surnames, no new penalties, and unchanged other score
  components. Integration tests also exercise report formats, path
  resolution, explicit CLI invocation, the candidate-file requirement
  without a GeoPackage, and missing, invalid, and present matching artifacts.
- `uv run --no-sync pytest -q tests/name_disambiguation/`: **118 passed**.
  `uv run --no-sync pytest -q tests/integration/ tests/pipeline/`: **37
  passed**, two existing warnings. `uv run --no-sync pytest -q`: **798
  passed**, 12 existing warnings. Ruff, mypy, and pre-commit passed.
  Eight relevant surname, compound-name, and transposition tests from the
  source archive at `1d5ab4c` passed (53 deselected). The source predates
  the penalty and its exception. Direct scoring comparisons preserved
  scores and labels for transliteration, fused spelling, and a complete
  swap; the strict subset produced the previously approved −3 difference.
- Applying the implemented rule with original structured names to 9,220
  saved pair decisions reproduced the baseline before the exception. It
  waived 30 penalties, created none, and confirmed the three predicted
  promotions: `22250` (5.5 to 8.5), `51127` (3.0 to 6.0), and `62660`
  (5.0 to 8.0). Recomputing clustering and selection for these three cases
  reproduced their saved baselines first. Each then moved from two
  clusters to one with both candidate profiles selected.
- The full research-data CLI replay (`PYTHONHASHSEED=2`) confirmed these
  results, including identical non-surname evidence for all 9,220 pairs
  and no other changes in cluster membership or selection. Across 32,379
  researchers, clusters decreased from 35,149 to 35,146, selected
  researcher–profile links increased from 35,420 to 35,424 (four added,
  none removed), and manual cases decreased from 234 to 233. The
  protected cases checked, including `67944`, `2063`, and `41992`, kept
  their prior cluster membership and selection. Outputs were written to
  a temporary directory only; no production artifacts were replaced.

### Scopus candidate ORCIDs in Name Disambiguation

- Approved: use the original Scopus candidate ORCID by `author_id`, not the
  researcher ORCID preserved by Name Matching. The existing pair rule awards
  +100 for equal identifiers, −100 for different identifiers, and no points
  when one or both profiles have none. The existing hard conflict prevents
  cluster unions through intermediate profiles, too.
- Read the optional ORCID column in the existing candidate CSV pass using
  the same canonical path and encoding, even without a GeoPackage.
  Trim whitespace and normalize terminal `X` case. Ignore blank or malformed
  values; repeated identical identifiers agree, while conflicting identifiers
  for one Scopus ID are treated as unavailable. Format checks do not certify
  identity or consult any external service.
- Use the resolved matching artifact for profile IDs but never take ORCID
  evidence from its staff metadata. Leave that artifact unchanged. The
  existing disambiguation cluster/report ORCID field can now contain candidate
  identifiers. No output columns, producer dependencies, or TOML keys were
  added. Path resolution, external-file errors, and missing-artifact producer
  behavior are unchanged; no freshness detection was added.
#### Phase 4 verification

- Synthetic workflow fixtures confirm equal, distinct, one-sided, and
  absent ORCIDs, UTF-16 input without a GeoPackage, repeated and conflicting
  source rows, malformed values, and the exclusion of staff ORCID. A third
  compatible profile cannot bridge an ORCID conflict. CSV scores, text
  reports, and cluster memberships were checked; the matcher artifact was
  unchanged. Existing CLI tests cover canonical path resolution, explicit
  invocation, missing external inputs, and producer execution and reuse.
- `uv run --no-sync pytest -q tests/name_disambiguation/`: **118 passed**.
  `uv run --no-sync pytest -q tests/integration/ tests/pipeline/`: **44
  passed**, two existing warnings. `uv run --no-sync pytest -q`: **805
  passed**, 12 existing warnings. Ruff, mypy, and pre-commit passed.
  The original missing-ORCID test at `1d5ab4c` passed (60 deselected).
  Direct synthetic pair comparisons against that source preserved the ORCID
  components, raw scores, and labels in all four cases, including both
  directions of missingness. The approved change is the workflow data path.
- A fixed-evidence comparison over 9,220 saved decisions found 13 equal
  and 23 different ORCID pairs; 1,456 pairs had only one and 7,728 had
  neither. Eighteen `same_author` and four `possible_same_author` decisions
  became `distinct`; one possible became `same_author`. Recomputing
  affected clusters and selections first reproduced the saved baseline.
  In `87649`, the focal pair scored 6.5 before the fix and −93.5 after.
  The profiles separated and `55455002200` dropped out of the selected
  cluster. The retained profiles were not independently audited for purity.
- The full CLI replay with `PYTHONHASHSEED=2` confirmed every predicted
  ORCID component, score, and label. All non-ORCID pair evidence was
  identical and no pair with conflicting candidate ORCIDs shared a
  cluster. Among 32,379 researchers, 19 had different cluster memberships
  and selected sets. Total clusters rose from 35,146 to 35,163; selected
  links fell from 35,424 to 35,397 and manual cases rose from 233 to 238.
  The run wrote only to a temporary directory; no production outputs
  were replaced.

### ASJC inference for the Institute of Political Science

- Approved: infer specific ASJC codes `3312` (Sociology and Political Science)
  and `3320` (Political Science and International Relations) from the German
  organization label `Institut für Staatswissenschaft`. Both belong to the
  existing parent category `3300`. The existing `Politikwissenschaft` rule
  and preservation of explicit inferred codes are unchanged.
- Reuse the shared organization mapper consumed by the Name Disambiguation
  evidence preparation. No stage configuration, path, artifact schema,
  scoring weight, threshold, or cluster-selection rule changed.
  The added organization evidence can affect final selection, but subject
  overlap alone does not verify a person's identity.

#### Phase 4 verification

- Synthetic selection tests confirmed both specific codes, their derived
  parent `3300`, preservation of explicit codes, and unchanged behavior for
  the existing `Politikwissenschaft` label. Stage, integration, and dependency
  tests: **164 passed** (two warnings). Full suite: **807 passed** (12
  warnings). Ruff, mypy, and applicable pre-commit hooks passed.
- A controlled replay covered all 30 matched researcher records carrying
  the organization label, holding pair decisions fixed and reproducing
  their saved baseline cluster memberships and selections. All 30 gained
  the codes; no selected ID sets changed. `90889` kept the same profile
  but switched from given-name-based to combined ASJC selection.
  `89831` remained manual: the two Vienna clusters tied on affiliation
  and both new specific codes. No production artifacts were replaced.

### Publication-weighted ASJC for pairs with sufficient publication history

- Approved: when both Scopus profiles have at least
  `name_disambiguation.weighted_asjc_min_publications` distinct local
  publications (initial default **15**, inclusive; now **8**, see below), use only recognized specific
  publication ASJC codes for the pair. Union repeated code observations per
  author and EID, contribute `1/k` to each of an EID's `k` distinct specific
  codes, and normalize by all distinct EIDs, including EIDs without such codes.
  The ASJC component is three times the histogram intersection; there is no
  parent or profile-level fallback for eligible pairs, even at zero overlap.
- Eligible pairs use `name_disambiguation.weighted_asjc_merge_threshold`
  (default **8.0**). Other pairs use the existing binary ASJC and
  `same_author_score_threshold`. `possible_author_score_threshold`, conflict
  handling, cluster construction, and final selection are unchanged.
  Pair evidence retains the same component label and output schema.
- The stage reuses its existing article-author input and publication index.
  No path declarations, artifact ownership, dependencies, explicit execution,
  missing-artifact producer behavior, or input/artifact validation changes.
  Path resolution does not imply existence or validity, and no freshness
  detection is implemented. Regression shares use a different denominator
  and hierarchy and are not a drop-in reuse point.
- The pre-implementation diagnostic covered 9,220 saved pairs: 491 eligible,
  63 same-to-possible and 15 possible-to-distinct label changes. It is the
  verification reference.

#### Phase 4 verification

- Synthetic coverage includes TOML defaults, overrides, and invalid values;
  the inclusive gate; repeated EIDs and code ownership; fractional weights;
  missing and parent-only evidence; exclusion of profile codes; the merge
  boundary; and precedence for ORCID conflicts. Workflow tests exercise
  configuration propagation with both serial and process-pool execution.
  Existing integration tests cover explicit invocation, path resolution,
  artifact contracts, and missing versus existing matcher artifacts.
- `uv run --no-sync pytest -q tests/name_disambiguation/`: **134 passed**.
  `uv run --no-sync pytest -q tests/integration/ tests/pipeline/`: **46
  passed**, four warnings. `uv run --no-sync pytest -q`: **823 passed**,
  14 warnings (including two fork warnings from the new worker test).
  Ruff, `git diff --check`, and the configured pre-commit hooks, including
  mypy, passed.
- A full CLI run with `PYTHONHASHSEED=2` used the configured research inputs
  and wrote to a temporary output directory. All 9,220 pair labels and
  rounded scores, all ASJC weights within `1e-12`, all non-ASJC components,
  and all 32,379 cluster partitions matched the diagnostic. The 38 changed
  cluster partitions and all 31 predicted selected-ID changes reproduced.
  The CLI showed two additional final-selection differences even though
  those pairs and clusters were identical and ineligible for weighted ASJC.
  A controlled re-run of the unchanged selector with identical inputs
  reproduced both differences by changing only `PYTHONHASHSEED` from 11 to
  2: gender inference takes the first recognized token from an unordered
  set. This pre-existing reproducibility issue was not changed. The CLI
  yielded 33 selected-ID changes versus the saved baseline and 251 manual
  cases, as many manual cases as the diagnostic.
- The 21 newly indirect pair instances cover 13 unique Scopus endpoint pairs.
  Independent focal-publication evidence supports different identities
  across all 13, sometimes alongside legitimate same-person publications
  under mixed profiles. None of the pairs became newly co-clustered. Seven
  recorded shortest paths include a legacy short-profile edge; 14 survive
  entirely through edges subject to threshold 8. Mixed-profile evidence and
  non-ASJC anchors can sustain a bridge even under the higher threshold.
  No new clustering or selection rule was introduced.

#### Research-run publication minimum: 8

`config/pipeline_dis.toml` now sets `weighted_asjc_min_publications = 8`
and retains `weighted_asjc_merge_threshold = 8.0`. The threshold applies
only when **both** profiles have at least eight distinct local EIDs. The
code default is also 8; configurations that omit the setting, including
the synthetic configuration, inherit it. Explicit overrides remain
supported. Weighted specific-code scoring, the
all-publications denominator, fallback scoring, merge constraints, and
the final selector are unchanged.

The sensitivity replay compared actual cluster memberships, not just
direct pair decisions. It held the non-ASJC evidence fixed for all 9,220
candidate pairs. The first block below compares each cutoff to 15; the
second uses 10 as its reference. Counts of weighted pairs are absolute.

| Minimum publications | Weighted pairs | Cluster comparison reference | Staff records with changed clusters |
| ---: | ---: | ---: | ---: |
| 15 | 491 | 15 | 0 |
| 14 | 523 | 15 | 1 |
| 13 | 568 | 15 | 3 |
| 12 | 604 | 15 | 5 |
| 11 | 644 | 15 | 8 |
| 10 | 698 | 15 | 12 |
| 9 | 750 | 10 | 3 |
| 8 | 829 | 10 | 9 |
| 7 | 929 | 10 | 14 |
| 6 | 1,057 | 10 | 18 |
| 5 | 1,260 | 10 | 40 |

- Compared with 10, a cutoff of 8 splits nine previously co-clustered
  staff–profile pairs and newly co-clusters two. Independent focal-publication
  evidence supports four different-person splits (Herrera, Schuß, Trautner,
  and the remaining Martin Müller namesake pair) and both new same-person
  pair relationships in José L. Toca-Herrera's cluster. Five splits are
  unresolved; none was verified as an incorrect same-person split.
- At 7 the additional five splits compared with 8 remained unresolved.
  At 6 one additional split compared with 7 was independently supported
  and five remained unresolved. At 5, at least two verified same-person
  pairs were incorrectly separated: Bernhard Wieser (four exact DOI matches
  under each ID in [ORCID](https://orcid.org/0000-0002-8594-1509)) and
  Johann Stötter (works from both IDs claimed in
  [ORCID](https://orcid.org/0000-0002-7750-988X)). Mixed profiles and
  unresolved pairs were not counted as confirmed gains or losses.
- We chose 8 for the additional identity-supported clustering gains
  over 10, without the verified fragmentation at 5. This is not a
  population-wide accuracy estimate or a claim that all splits at 8 are
  correct. Final-selection outcomes did not inform the cutoff choice.

### Final selection using current affiliation and specific publication ASJC

- Approved: map `Institut für Physiologie` to specific ASJC codes `1314`
  and `2737` (derived parents `1300` and `2700`). The shared organization
  mapper remains the source of this enrichment, and explicit inferred
  codes still take precedence over mapped codes.
- When comparing clusters, after the existing gender check, first consider
  clusters with a current target-university match. Select the one with a
  unique positive lead in the fractional publication share of the inferred
  specific codes. Reuse the pair-scoring publication distributions but not
  their eligibility gate: the selection share is weighted by each member's
  distinct local EID count, including unclassified EIDs. A shared EID can
  contribute once per member profile. Parent and profile-level ASJC codes
  do not contribute to this preference. Ties within `1e-12`, zero overlap,
  and missing usable evidence defer to the existing selection rules.
- Cluster assignment still returns all member IDs. This rule does not
  identify or clean mixed Scopus profiles. The publication-span check still
  applies. Pair scoring, cluster membership, and candidate eligibility are
  unchanged; the existing `assigned_by_combined_asjc` status and free-text
  reason report the selection without changing the artifact schema.
- No new inputs, outputs, TOML keys, path declarations, or producer
  dependencies. Relative paths still resolve from the repository root;
  absolute external paths are supported. Resolution does not establish
  existence or validity; existing artifact checks still apply. No freshness
  detection was added. The updated affiliation export requires regenerated
  Name Matching output before its changes reach final selection.

#### Phase 4 verification

- Fictional selection fixtures verify the two inferred codes, priority for
  the higher exact publication share, publication-count weighting across
  members, inclusion of unclassified publications in the denominator,
  exclusion of nonaffiliated clusters and parent-only hits, and fallback on
  a tie or no positive overlap. Existing CLI tests cover path resolution,
  artifact contracts, explicit invocation, and missing-artifact producer
  execution and reuse.
- `uv run --no-sync pytest -q tests/name_disambiguation/`: **139 passed**.
  `uv run --no-sync pytest -q tests/integration/ tests/pipeline/`: **46
  passed**, four warnings. `uv run --no-sync pytest -q`: **828 passed**,
  14 warnings. Ruff and the applicable pre-commit hooks, including mypy,
  passed.

### Specific ASJC evidence for Eastern European History

- Approved: add ASJC `1202` (History) for `Institut für Osteuropäische
  Geschichte` in the existing shared organization mapper. The broad
  `1200` evidence is retained, and the generic rule for other history
  institutes and precedence for explicit codes are unchanged.
- The existing final selector can use `1202` as specific publication
  evidence alongside a current target-university affiliation. No change
  to the selector, pair scoring, clustering, paths, or artifact schema.
- Phase 4: synthetic fixtures verify the specific mapping and tie-break,
  unchanged generic history mapping, and precedence for explicit codes.
  A read-only replay using the same production matching records, stored
  clusters, and local publications recovered the previous manual outcome
  with `1200` alone. Adding `1202` selected the supported historian profile
  at a 16.67% history share versus 0% for the other university-matched
  cluster. The political scientist's assignment was unchanged. This was
  a fixed-cluster comparison, not a full production rerun.
- Name-disambiguation tests: **142 passed**. Integration and pipeline
  tests (including path, artifact, and producer behavior): **46 passed**,
  four warnings. Full suite: **831 passed**, 14 warnings.

### Specific ASJC evidence for the Institute of Political Science

- Approved: add `3312` (Sociology and Political Science) and `3320`
  (Political Science and International Relations) for
  `Institut für Politikwissenschaft` in the shared organization mapper.
  The broad `3300` evidence, the separate `Institut für Staatswissenschaft`
  mapping, and precedence for explicit codes are unchanged.
- The existing final selector can use the specific publication codes
  alongside a current target-university affiliation. No selector,
  pair-scoring, clustering, configuration, or artifact contract changes.
- Phase 4 synthetic fixtures verify the new mapping and university tie-break,
  retention of the broad mapping outside the targeted institute label, and
  precedence for explicit inferred codes.
- In a read-only replay with fixed production clusters, the rule changed
  inferred codes for 83 of 32,379 researchers. The prior mapping reproduced
  the stored selections for all 83. Only one selection changed: the
  independently supported political scientist profile was chosen instead
  of manual review (12.94% specific publication share versus 2.08%).
  Production artifacts were not overwritten.
- `uv run --no-sync pytest -q tests/name_disambiguation/`: **144 passed**.
  `uv run --no-sync pytest -q tests/integration/ tests/pipeline/`: **46
  passed**, four warnings. `uv run --no-sync pytest -q`: **833 passed**,
  14 warnings. Ruff and pre-commit including mypy passed.

### Minimum classified publication evidence in final selection

- Approved: require at least three distinct local publications with valid
  specific ASJC codes in the winning cluster of the combined
  current-affiliation and publication field-share rule. Any valid specific
  code qualifies for the count; parent-only, unknown, and unclassified
  publications do not count. An EID shared by cluster members counts once.
  The count reuses the per-author EIDs behind the existing fractional
  publication distributions, including their duplicate-row handling.
- Rank clusters using the existing field-share calculation before checking
  the winner's evidence. If the winner falls short, skip that rule entirely
  and use the existing fallback criteria. Do not promote the runner-up.
  The share denominator, pair scoring and its publication minimum,
  clustering, organization mappings, and artifact contracts are unchanged.
  No new configuration or artifact dependencies are introduced.
- The exploratory replay found that minima of 3, 5, and 8 changed the same
  12 selected ID sets and produced no new manual cases. Three skipped
  the combined rule in 26 cases, versus 36 and 45 at the higher minima.
  Independent evidence supported several returns to larger profiles,
  but not all affected profile identities could be confirmed.
- Phase 4: the implementation reproduced the archived minimum-three
  replay with fixed clusters. All 244 potentially eligible researcher
  records matched the expected selections and reasons. The 17 changes
  comprised 12 changes to selected ID sets and five status-only changes.
  No case moved to manual review. Production outputs were not overwritten.
- Synthetic tests cover the three-publication boundary, shared and repeated
  EIDs, valid codes outside the target field, exclusion of parent-only,
  unknown, or missing codes, and fallback without promoting the runner-up.
  Existing integration and pipeline tests cover artifact and dependency
  behavior. `uv run --no-sync pytest -q tests/name_disambiguation/`:
  **174 passed**; `uv run --no-sync pytest -q tests/integration/ tests/pipeline/`:
  **46 passed**, four warnings; `uv run --no-sync pytest -q`: **863 passed**,
  14 warnings.

### Transposition safeguard with identical structured primary names

- Approved: do not let `transposed_name_fields` block a merge when both
  profiles have the same nonempty, unambiguous normalized surname and
  given name in the existing structured Scopus profile-name index.
  Missing, ambiguous, or differing structured names retain the old rule.
- The evidence component stays in the pair report and continues to affect
  name scoring as before. Only the pair classifier ignores it in this
  exception. Other blockers, scores, thresholds, clustering and final
  selection algorithms, paths, dependencies, and contracts are unchanged.
- The pre-implementation replay of 9,220 saved pairs promoted 24 pair
  labels and changed 16 cluster partitions. It restored a supported
  radiologist profile split but also exposed a bad merge supported by only
  a shared name, university, and broad subject overlap. General merge
  evidence and mixed profiles remain separate issues; no compensating
  gate was approved.
- Phase 4 synthetic fixtures verify the exact-name exception, preservation
  of scores and reported evidence, and unchanged blocking for missing,
  incomplete, differing, or reversed structured names and for conflicting
  ORCIDs. The existing integration and pipeline suites cover artifact
  contracts, path resolution, and explicit stage and producer execution.
  The temporary CLI replay confirmed identical scores, confidence, and
  reported evidence for all 9,220 pairs. It reproduced all 24 expected pair
  label changes and 16 cluster partition changes, with 17 fewer clusters.
  Final status or selected IDs changed for 14 researchers. No production
  outputs were overwritten.
- `uv run --no-sync pytest -q tests/name_disambiguation/`: **150 passed**.
  `uv run --no-sync pytest -q tests/integration/ tests/pipeline/`: **46
  passed**, four warnings. `uv run --no-sync pytest -q`: **839 passed**,
  14 warnings. Ruff and pre-commit including mypy passed.

### Targeted staff organization ASJC refinements

- Approved: use the published Elsevier ASJC taxonomy to add specific
  evidence for exact normalized labels for pediatrics, neurology,
  anesthesiology and intensive care, dermatology, pathology, psychiatry,
  Slavic and Romance studies, and pharmaceutical sciences. Existing
  broad evidence is retained where applicable. Radiology is deferred:
  adding `2741` alone is already known to favor a one-paper fragment
  over its supported main profile in the current selector.
- Restrict English `law` and banking terms to whole words, preserving
  explicit banking forms and the separate German law rules. This prevents
  false matches in labels such as `Slawistik`, `Lawinen`, `Biobank`, and
  `Datenbanken`. Replace generic business management evidence for specific
  water management, library, and administrative labels without removing
  business evidence contributed by a separate organization on the same row.
- The existing shared mapper and explicit-code precedence remain in use.
  No scoring, final selection, clustering, dependency, configuration,
  or artifact contract changes. These are targeted corrections, not a
  claim that all inferred codes are correct.
- Phase 4 fixtures cover false positives, legitimate law and banking
  labels, specific subject codes, retention of a separate business label,
  and selection with a specific pediatrics code. They also verify the
  workflow's nested JSON organization cells, which are parsed before
  comparing complete labels.
- The read-only comparison changed 174 of 9,278 distinct organization
  values, covering 3,291 staff records. Records with any specific code
  increased from 12,922 to 15,266. With the existing production clusters
  held fixed, 1,599 of 32,379 researchers received different codes, and
  the prior mapper reproduced all stored reference assignments in that
  subset. Selected ID sets changed for 19 researchers (seven previously
  manual and 12 previously assigned); 68 others changed status without
  changing IDs. The supported dermatologist profile was selected for a
  previously manual case. These deltas are not a validation of all 19
  identities. Production outputs were not overwritten.
- `uv run --no-sync pytest -q tests/name_disambiguation/`: **170 passed**.
  `uv run --no-sync pytest -q tests/integration/ tests/pipeline/`: **46
  passed**, four warnings. `uv run --no-sync pytest -q`: **859 passed**,
  14 warnings. Ruff and pre-commit including mypy passed.
