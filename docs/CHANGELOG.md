# Changelog

## Unreleased

Fixed

- Regression input builds, including `build-regression-input`, reuse an existing
  Mobility proxy without requiring the producer's upstream data. Regression's
  own inputs are still required.
- Statistical-matching balance plots use the configured threshold in the
  figure and legend. CEM-only runs no longer fit an unrelated propensity model;
  they write header-only propensity tables and do not generate overlap plots.
  Use a separate output directory to avoid confusing plots from earlier runs.
- Matching CSV exports and their downstream readers preserve nullable affiliation
  IDs as integers, including those outside the exact `Float64` integer range.
  Readers still accept legacy IDs with a zero-only decimal suffix.

[v0.11.0] – 2026-11-23

Added

- Optional institution-publication-share inbreeding classification, configurable
  by share threshold and minimum number of qualifying institutions. The existing
  classification remains the default.

Fixed

- Prevented duplicate mobility summaries by mapping selected author-ID aliases
  to one canonical profile ID.
- Removed a test that required the user-configurable `config/pipeline_v2.toml`
  file to exist in CI.

[v0.10.3] – 2026-11-19

Changed

- Updated the archived regression-input download to Zenodo record 24377175
  (version 2), including verification against the published file checksum.

[v0.10.2] – 2026-11-09

Added

- Synthetic mobility examples for university-affiliation inbreeding detection,
  with mapped TU Wien affiliations producing positive proxy cases for Ada and
  Jamie. The mobility notebook now displays only positive proxy profiles and
  omits requested columns that are absent from the result schema.

Changed

- Added an explanation to disambiguation reports when a hard publication-history
  safeguard overrides the raw matching score and keeps profiles distinct.

Fixed

- Prevented a candidate author's own name from being counted as shared-coauthor
  evidence when publication and profile names use different word orders.

[v0.10.1] – 2026-11-04

Fixed

- Included the missing name-matching and name-disambiguation modules required
  by workflow imports and test collection, fixing the GitHub Actions collection
  failure from v0.10.0.

[v0.10.0] – 2026-11-04

Added

- Notebook support for downloading the archived regression input from Zenodo
  when it is missing, with checksum verification and reuse of the
  regression-owned configured artifact path.
- A config-driven in-memory analysis API for matching, disambiguation, and
  mobility workflows.
- Synthetic affiliation information to the synthetic-data example.

Changed

- Updated the analysis notebooks and synthetic fixtures for the
  configuration-driven pipeline architecture.
- Updated CI to use a supported `setup-uv` release and added Flake8
  configuration.
