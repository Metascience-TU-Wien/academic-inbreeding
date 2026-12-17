# Copyright © 2026 TU Wien

"""Shared manuscript labels and references for regression tables."""

from acib.regression.constants import SANDWICH_COVARIANCE_LABEL

SANDWICH_COVARIANCE_DESCRIPTION = (
    f"heteroskedasticity-robust sandwich covariance ({SANDWICH_COVARIANCE_LABEL})"
)
AME_SANDWICH_SE_NOTE = (
    "AME standard errors are calculated using the delta method based on the "
    f"{SANDWICH_COVARIANCE_DESCRIPTION} matrix. "
)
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
PROFESSOR_TITLES_TABLE = "Table~1"
VARIABLE_DEFINITIONS_NOTE = (
    "Definitions and calculations of the dependent variables and academic inbreeding are "
    "provided in Table~3, and those of the additional covariates in Table~4."
)
