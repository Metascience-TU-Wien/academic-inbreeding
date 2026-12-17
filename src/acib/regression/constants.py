# Copyright © 2026 TU Wien

"""Regression outcomes, artifact names, and stable data-frame fields."""

from __future__ import annotations

from acib.constants import (
    ABSOLUTE_P_TOP_1,
    ABSOLUTE_P_TOP_5,
    ABSOLUTE_P_TOP_10,
    ACADEMIC_AGE,
    DOMAIN_SHARE_COLUMNS as _DOMAIN_SHARE_COLUMNS,
    EID,
    FIELD_SHARE_COLUMNS as _FIELD_SHARE_COLUMNS,
    FIRST_YEAR,
    HAZEN_PERCENTILE,
    IS_INBRED,
    N_PUBLIC,
    P_TOP_1,
    P_TOP_5,
    P_TOP_10,
    PERSON_TITLE,
    PP_TOP_1,
    PP_TOP_5,
    PP_TOP_10,
    PRIMARY_FIELD,
    RESEARCHER_ID,
    SUBJECT_AREAS,
    TITLE,
)
from acib.mobility.constants import (
    ACADEMIC_AGE_YEARS,
    ARTICLE_COVER_DATE as COVER_DATE,
    ARTICLE_DOI as DOI,
    ARTICLE_SUBTYPE,
    IS_INBREEDING_PROXY,
    N_UNIQUE,
    PUBLICATION_GENERAL_ASJC_SUBJECT_AREAS as ARTICLE_ASJC_FIELD_COLUMN,
)
from acib.name_disambiguation.constants import (
    AUTHOR_IDS,
    SELECTED_DISAMBIGUATED_CLUSTER_ID as SELECTED_CLUSTER_ID,
)

DOMAIN_SHARE_COLUMNS = _DOMAIN_SHARE_COLUMNS
FIELD_SHARE_COLUMNS = _FIELD_SHARE_COLUMNS

AUTHOR_REGRESSION_INPUT_FILENAME = "author_regression_input.csv"
PROFESSOR_ARTICLE_INPUT_FILENAME = "professor_article_input.parquet"
PROFESSOR_ARTICLE_DIAGNOSTICS_FILENAME = "professor_article_diagnostics.csv"
ASJC_FIELD_SHARE_DIAGNOSTICS_FILENAME = "asjc_field_share_diagnostics.csv"
REGRESSION_INPUT_DIAGNOSTICS_FILENAME = "regression_input_diagnostics.csv"
MODEL_COEFFICIENTS_FILENAME = "model_coefficients.csv"
ROBUSTNESS_COEFFICIENTS_FILENAME = "robustness_model_coefficients.csv"
ROBUSTNESS_FIT_STATISTICS_FILENAME = "robustness_model_fit_statistics.csv"
MODEL9_PERIOD_COEFFICIENTS_FILENAME = "m9_period_coefficients.csv"
MODEL9_PERIOD_FIT_STATISTICS_FILENAME = "m9_period_fit_statistics.csv"
MODEL9_PERIOD_FORMULA_FILENAME = "m9_period_formulas.txt"
MODEL9_PERIOD_SUMMARY_FILENAME = "m9_period_summaries.txt"
MODEL9_PERIOD_LATEX_FILENAME = "research_performance_m9_period.tex"
MODEL_FIT_STATISTICS_FILENAME = "model_fit_statistics.csv"
DEPENDENT_VARIABLE_DESCRIPTIVES_FILENAME = "dependent_variable_descriptives.csv"
AIC_BIC_COMPARISON_FILENAME = "aic_bic_comparison.csv"
AIC_BIC_RANKED_FILENAME = "aic_bic_ranked.csv"
BEST_MODELS_BY_AIC_FILENAME = "best_models_by_aic.csv"
BEST_MODELS_BY_BIC_FILENAME = "best_models_by_bic.csv"
INBREEDING_DISCIPLINE_SPEC_COMPARISON_FILENAME = "inbreeding_discipline_spec_comparison.csv"
MODEL_FORMULAS_FILENAME = "model_formulas.txt"
MODEL_SUMMARIES_FILENAME = "model_summaries.txt"
LATEX_DIRECTORY_NAME = "latex"
PLOTS_DIRECTORY_NAME = "plots"
SINGLE_FIRST_LAST_DIRECTORY_NAME = "single_first_last"
AUTHORSHIP_MODEL_SAMPLE_DIAGNOSTICS_FILENAME = "model_sample_diagnostics.csv"

PAPER_REGRESSION_DEPENDENT_VARIABLES: tuple[str, ...] = (
    HAZEN_PERCENTILE,
    PP_TOP_10,
    PP_TOP_5,
    PP_TOP_1,
    ABSOLUTE_P_TOP_10,
    ABSOLUTE_P_TOP_5,
    ABSOLUTE_P_TOP_1,
)
DEFAULT_REGRESSION_DEPENDENT_VARIABLES = PAPER_REGRESSION_DEPENDENT_VARIABLES
RELATIVE_PERFORMANCE_OUTCOMES: tuple[str, ...] = (
    HAZEN_PERCENTILE,
    PP_TOP_10,
    PP_TOP_5,
    PP_TOP_1,
)
ABSOLUTE_TOP_PERCENTILE_OUTCOMES: tuple[str, ...] = (
    ABSOLUTE_P_TOP_10,
    ABSOLUTE_P_TOP_5,
    ABSOLUTE_P_TOP_1,
)
ABSOLUTE_PERFORMANCE_OUTCOMES: tuple[str, ...] = (N_PUBLIC, *ABSOLUTE_TOP_PERCENTILE_OUTCOMES)

DEFAULT_REGRESSION_OUTCOME_METADATA: dict[str, tuple[str, str]] = {
    HAZEN_PERCENTILE: ("relative", "mwPR"),
    PP_TOP_10: ("relative", r"PP(top 10\%)"),
    PP_TOP_5: ("relative", r"PP(top 5\%)"),
    PP_TOP_1: ("relative", r"PP(top 1\%)"),
    N_PUBLIC: ("absolute", "Publications"),
    ABSOLUTE_P_TOP_10: ("absolute", r"P(top 10\%)"),
    ABSOLUTE_P_TOP_5: ("absolute", r"P(top 5\%)"),
    ABSOLUTE_P_TOP_1: ("absolute", r"P(top 1\%)"),
}
OUTCOME_DISPLAY_LABELS: dict[str, str] = {
    outcome: alias for outcome, (_, alias) in DEFAULT_REGRESSION_OUTCOME_METADATA.items()
}

FIELD_SHARE_TERMS = "FIELD_SHARE_TERMS"
BROAD_FIELD_SHARE_TERMS = "BROAD_FIELD_SHARE_TERMS"
INBREEDING_MODEL_TERM = f"C({IS_INBRED})"
ACADEMIC_AGE_MODEL_TERM = ACADEMIC_AGE
ACADEMIC_TITLE_MODEL_TERM = f"C({TITLE})"
ACADEMIC_AGE_SQUARED_MODEL_TERM = f"I({ACADEMIC_AGE} ** 2)"
INBREEDING_COEFFICIENT_TERM = f"{INBREEDING_MODEL_TERM}[T.True]"
COVARIATE_INFLUENCE_DIRECTORY_NAME = "covariate_influence"
COVARIATE_INFLUENCE_EFFECTS_FILENAME = "inbreeding_effects.csv"
COVARIATE_INFLUENCE_RANKINGS_FILENAME = "influence_rankings.csv"
COVARIATE_INFLUENCE_METADATA_FILENAME = "analysis_metadata.json"
CORRELATION_ANALYSIS_DIRECTORY_NAME = "correlation_analysis"
N_COAUTHORS_50 = "n_coauthors_50"
COAUTHORS_50_REACHABLE = "coauthors_50_reachable"
LOG1P_N_COAUTHORS_50 = "log1p_n_coauthors_50"
LOG1P_MEDIAN_COAUTHORS_PER_PUBLICATION = "log1p_median_coauthors_per_publication"
DOMESTIC_MOBILITY_PER_INCLUSIVE_YEAR = "domestic_mobility_per_inclusive_year"
INTERNATIONAL_MOBILITY_PER_INCLUSIVE_YEAR = "international_mobility_per_inclusive_year"
MOBILITY_RATIO_TERMS = (
    DOMESTIC_MOBILITY_PER_INCLUSIVE_YEAR,
    INTERNATIONAL_MOBILITY_PER_INCLUSIVE_YEAR,
)
DOMESTIC_MOBILITY_SHARE = "domestic_mobility_share"
INTERNATIONAL_MOBILITY_SHARE = "international_mobility_share"
MOBILITY_SHARE_TERMS = (DOMESTIC_MOBILITY_SHARE, INTERNATIONAL_MOBILITY_SHARE)

REGRESSION_TITLE_EXCLUSIONS: tuple[str, ...] = ()

# Regression-specific fields and preserved input/output projections.
N_PUBLIC_IMPACT = "n_public_impact"
PUBLICATION_RATE = "publication_rate"
LOG_PUBLICATION_RATE = "log_publication_rate"
LOG_N_PUBLIC = "log_n_public"
LOG_N_AFFILIATIONS = "log_n_affiliations"
PRIMARY_FIELD_SHARE = "primary_field_share"
PUBLIC_PROD = "public_prod"
PUBLIC_PROD_IMPACT = "public_prod_impact"
PUBLICATION_MOBILITY = "publication_mobility"
CLASS_NAME = "class_name"
PUBYEAR = "pubyear"
CITED_BY_COUNT = "citedby_count"
IMPACT_ASJC_FIELD_COLUMN = "impact_asjc_subject_area"
LEIDEN_P_TOP_1 = "leiden_p_top_1"
LEIDEN_P_TOP_5 = "leiden_p_top_5"
LEIDEN_P_TOP_10 = "leiden_p_top_10"
PTOP_1_FRACTION = "ptop1_frac"
PTOP_5_FRACTION = "ptop5_frac"
PTOP_10_FRACTION = "ptop10_frac"
DI1 = "di1"
DI5 = "di5"
ARTICLE_IMPACT_ID = "item_id"
FOCAL_EID = "focal_eid"
AUTHOR_ARTICLE_COLUMNS = (
    EID,
    ARTICLE_SUBTYPE,
    DOI,
    COVER_DATE,
    PUBYEAR,
    CITED_BY_COUNT,
    AUTHOR_IDS,
    HAZEN_PERCENTILE,
    PP_TOP_1,
    PP_TOP_5,
    PP_TOP_10,
    LEIDEN_P_TOP_1,
    LEIDEN_P_TOP_5,
    LEIDEN_P_TOP_10,
    P_TOP_1,
    P_TOP_5,
    P_TOP_10,
    PTOP_1_FRACTION,
    PTOP_5_FRACTION,
    PTOP_10_FRACTION,
    CLASS_NAME,
    IMPACT_ASJC_FIELD_COLUMN,
    SUBJECT_AREAS,
    ARTICLE_ASJC_FIELD_COLUMN,
    DI1,
    DI5,
)
ARTICLE_IMPACT_COLUMN_ALIASES: dict[str, tuple[str, ...]] = {
    HAZEN_PERCENTILE: (HAZEN_PERCENTILE,),
    PP_TOP_1: (PP_TOP_1, LEIDEN_P_TOP_1, P_TOP_1, PTOP_1_FRACTION),
    PP_TOP_5: (PP_TOP_5, LEIDEN_P_TOP_5, P_TOP_5, PTOP_5_FRACTION),
    PP_TOP_10: (PP_TOP_10, LEIDEN_P_TOP_10, P_TOP_10, PTOP_10_FRACTION),
}
FRACTIONAL_TOP_COLUMNS = (PTOP_10_FRACTION, PTOP_5_FRACTION, PTOP_1_FRACTION)
IMPACT_PUBLICATION_YEAR_RANGE = (1996, 2023)
SANDWICH_COVARIANCE_LABEL = "HC0-type"
ARTICLE_IMPACT_PASSTHROUGH_COLUMNS = (CLASS_NAME, PUBYEAR, *FRACTIONAL_TOP_COLUMNS)
AUTHORSHIP_POSITIONS = "authorship_positions"

PROFESSOR_ARTICLE_OUTPUT_COLUMNS = (
    EID,
    DOI,
    COVER_DATE,
    PUBYEAR,
    AUTHOR_IDS,
    SELECTED_CLUSTER_ID,
    RESEARCHER_ID,
    PERSON_TITLE,
    TITLE,
    IS_INBREEDING_PROXY,
    IS_INBRED,
    HAZEN_PERCENTILE,
    PP_TOP_1,
    PP_TOP_5,
    PP_TOP_10,
    *FRACTIONAL_TOP_COLUMNS,
    CLASS_NAME,
    IMPACT_ASJC_FIELD_COLUMN,
    ARTICLE_ASJC_FIELD_COLUMN,
    CITED_BY_COUNT,
    ACADEMIC_AGE_YEARS,
    N_UNIQUE,
    PRIMARY_FIELD,
    FIRST_YEAR,
    AUTHORSHIP_POSITIONS,
)

BROAD_ASJC_DESCRIPTIONS: dict[int, str] = {
    10: "Multidisciplinary",
    11: "Agricultural and Biological Sciences",
    12: "Arts and Humanities",
    13: "Biochemistry",
    14: "Business",
    15: "Chemical Engineering",
    16: "Chemistry",
    17: "Computer Science",
    18: "Decision Sciences",
    19: "Earth and Planetary Sciences",
    20: "Economics",
    21: "Energy",
    22: "Engineering",
    23: "Environmental Science",
    24: "Immunology and Microbiology",
    25: "Materials Science",
    26: "Mathematics",
    27: "Medicine",
    28: "Neuroscience",
    29: "Nursing",
    30: "Pharmacology",
    31: "Physics and Astronomy",
    32: "Psychology",
    33: "Social Sciences",
    34: "Veterinary",
    35: "Dentistry",
    36: "Health Professions",
}
