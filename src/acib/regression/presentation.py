# Copyright © 2026 TU Wien

"""Shared manuscript labels and references for regression tables."""

ACADEMIC_INBREEDING_LABEL = "Academic inbreeding"
COAFFILIATION_SHARE_LABEL = "Co-affiliation share"
MEDIAN_COAUTHORS_LABEL = "Median coauthors"
LOG1P_MEDIAN_COAUTHORS_LABEL = r"$\ln(1+\text{Median coauthors})$"
LOG1P_MEDIAN_COAUTHORS_NOTE = (
    "Median coauthors is the professor-specific median number of coauthors per publication, "
    "calculated before log transformation."
)
COAUTHOR_CORE_LABEL = r"Coauthor core size ($>50\%$)"
COAUTHOR_COVERAGE_LABEL = "Coauthor majority coverage"
DOMESTIC_MOBILITY_LABEL = "Domestic mobility"
INTERNATIONAL_MOBILITY_LABEL = "International mobility"
VARIABLE_DEFINITIONS_NOTE = (
    r"Definitions and calculations of the dependent variables and academic inbreeding are "
    r"provided in Table~\ref{tab:main_variables}, and those of the additional covariates in "
    r"Table~\ref{tab:covariates}."
)
