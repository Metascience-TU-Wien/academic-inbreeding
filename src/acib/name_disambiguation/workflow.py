# Copyright © 2026 TU Wien

"""Input validation and execution boundary for name disambiguation."""

from __future__ import annotations

import sys
from dataclasses import asdict, replace

import pandas as pd

from acib.constants import AUTHOR_ID
from acib.name_disambiguation.config import NameDisambiguationConfig
from acib.name_disambiguation.constants import (
    ORCID,
)
from acib.name_disambiguation.input.candidates import (
    original_given_name_corpus,
    prepare_disambiguation_author_frame,
)
from acib.name_disambiguation.input.history import (
    canonicalize_candidates,
    scopus_aliases_from_profiles,
)
from acib.name_disambiguation.input.loading import (
    NameDisambiguationInputs,
    load_name_disambiguation_inputs,
    read_dataframe as _read_dataframe,
    validate_matching_artifact as _validate_matching_artifact,
)
from acib.name_disambiguation.output.reporting import render_text_report
from acib.name_disambiguation.output.writing import (
    collect_name_disambiguation_result,
    save_name_disambiguation_results,
)
from acib.name_disambiguation.results import NameDisambiguationResult
from acib.name_disambiguation.service import (
    cluster_subject_codes_by_cluster,
    disambiguate_batches,
)
from acib.name_matching.constants import MATCH_PRIORITY
from acib.name_matching.workflow import add_inferred_asjc_columns
from acib.schemas.authors import DisambiguationAuthorSchema

_RESEARCHER_EMAIL_COLUMN = "person_email"

# Preserve the original workflow module's import paths for these public helpers.
read_dataframe = _read_dataframe
validate_matching_artifact = _validate_matching_artifact


def prepare_scoring_author_frame(
    matching: pd.DataFrame, *, candidate_orcids: dict[int, str] | None = None
) -> pd.DataFrame:
    """Build a scoring view of matcher rows with candidate-only ORCID evidence.

    The matching artifact retains corrected researcher metadata. The original
    matcher only carried researcher email on pre-resolved rows, omitted ORCID,
    and inferred missing ASJC codes from organization fields before matching.
    Discard any supplied inferred ASJC evidence and derive it from
    staff metadata using the shared mapper. Keep the email semantics. Never use
    the researcher's ORCID as a candidate ORCID or replace the canonical matcher
    artifact's metadata.

    :param matching: Validated matcher-output rows, including preserved metadata.
    :param candidate_orcids: Optional candidate ORCIDs keyed by Scopus author ID.
    :return: A scoring frame with researcher evidence and profile-level ORCIDs.
    """
    evidence = add_inferred_asjc_columns(matching)
    if MATCH_PRIORITY in evidence and _RESEARCHER_EMAIL_COLUMN in evidence:
        matched_rows = evidence[MATCH_PRIORITY].ne(0)
        evidence.loc[matched_rows, _RESEARCHER_EMAIL_COLUMN] = ""
    if candidate_orcids:
        evidence[ORCID] = evidence[AUTHOR_ID].map(candidate_orcids).fillna("")
    elif ORCID in evidence:
        evidence[ORCID] = ""
    return evidence


def compute_name_disambiguation(
    inputs: NameDisambiguationInputs,
    config: NameDisambiguationConfig,
) -> NameDisambiguationResult:
    """Compute disambiguation results from validated in-memory inputs.

    This function performs no file reads, writes, or console reporting. Construct
    inputs with :func:`prepare_name_disambiguation_inputs` or
    :func:`load_name_disambiguation_inputs`.

    :param inputs: Validated matcher and publication-evidence tables.
    :param config: Scoring thresholds and worker settings.
    :return: Complete per-batch decisions and collected artifact tables.
    """
    matching = inputs.matched_researchers
    aliases = inputs.author_aliases
    if aliases is None:
        aliases = scopus_aliases_from_profiles(matching)
    name_frequency = None
    if aliases and matching[AUTHOR_ID].astype(str).isin(aliases).any():
        # Candidate collapse must not change the common-name scoring cutoff.
        name_frequency = original_given_name_corpus(matching)
    profiles = inputs.active_profiles if inputs.active_profiles is not None else matching
    canonical_matching = canonicalize_candidates(matching, aliases=aliases, profiles=profiles)
    scoring_frame = prepare_scoring_author_frame(
        canonical_matching, candidate_orcids=inputs.candidate_orcids
    )
    authors = prepare_disambiguation_author_frame(scoring_frame)
    authors = DisambiguationAuthorSchema.validate(authors, lazy=True)
    batch_results = disambiguate_batches(
        authors,
        article_author_df=inputs.article_authors,
        article_reference_df=inputs.article_references,
        author_addresses=inputs.author_addresses,
        affiliation_addresses=inputs.affiliation_addresses,
        structured_profile_names=inputs.structured_profile_names,
        current_affiliations=inputs.current_affiliations,
        author_aliases=aliases,
        picker_profile_asjc=inputs.picker_profile_asjc,
        name_frequency_df=name_frequency,
        same_author_score_threshold=config.same_author_score_threshold,
        possible_author_score_threshold=config.possible_author_score_threshold,
        weighted_asjc_min_publications=config.weighted_asjc_min_publications,
        weighted_asjc_merge_threshold=config.weighted_asjc_merge_threshold,
        scoring_weights=config.scoring_weights,
        require_initial_only_anchor=config.require_initial_only_anchor,
        max_publication_gap_years=config.max_publication_gap_years,
        require_staff_asjc=config.require_staff_asjc,
        max_workers=config.max_workers,
    )
    for batch in batch_results:
        if batch.sc_id in config.manual_review_sc_ids:
            batch.final_selection = replace(
                batch.final_selection,
                status="manual_selection_required",
                selected_cluster_id=None,
                selected_disambiguated_cluster_id="",
                selected_author_ids=[],
                scopus_asjc_codes=cluster_subject_codes_by_cluster(batch.final_selection_scores),
                reason="Staff record is explicitly held for manual review by the run configuration",
            )
    return collect_name_disambiguation_result(batch_results)


def run_name_disambiguation(
    config: NameDisambiguationConfig,
    *,
    overwrite: bool = False,
) -> pd.DataFrame:
    """Run configured disambiguation and persist its legacy output artifacts.

    This compatibility wrapper retains the original DataFrame return, optional
    console reports, and configured persistence behavior.

    :param config: Resolved disambiguation paths and scoring options.
    :param overwrite: Permit replacing existing configured output artifacts.
    :return: Final selections as one row per processed researcher batch.
    :raises FileNotFoundError: If an upstream or external input is absent.
    :raises ValueError: If an input fails validation.
    :raises FileExistsError: If outputs exist and overwrite is disabled.
    """
    config.check_output_paths(overwrite=overwrite)
    inputs = load_name_disambiguation_inputs(config)
    result = compute_name_disambiguation(inputs, config)
    if config.enable_reporting:
        for batch_result in result.batch_results:
            sys.stdout.write(
                render_text_report(
                    batch_result.decisions,
                    batch_result.clusters,
                    batch_result.final_selection,
                    batch_result.final_selection_scores,
                )
            )
    save_name_disambiguation_results(result, config, overwrite=overwrite)
    return pd.DataFrame(
        [asdict(batch_result.final_selection) for batch_result in result.batch_results]
    )
