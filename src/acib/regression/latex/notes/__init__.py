# Copyright © 2026 TU Wien

"""Expose the existing regression table-note interfaces."""

from . import context as _context, inference as _inference
from .context import table_context_note
from .inference import (
    estimator_description,
    model_inference_note,
    table_estimator_note,
    table_inference_note,
)
from .outcomes import (
    absolute_performance_note,
    outcome_description,
    relative_performance_note,
    table_units_note,
)
from .performance import (
    is_nb_publications_with_ols_percentile_counts,
    negative_binomial_publication_note,
    performance_table_note,
)

# Preserve the existing private imports used by neighboring LaTeX renderers.
_NORMAL_TESTS = _inference._NORMAL_TESTS
_transformation_note = _context._transformation_note

__all__ = [
    "absolute_performance_note",
    "estimator_description",
    "is_nb_publications_with_ols_percentile_counts",
    "model_inference_note",
    "negative_binomial_publication_note",
    "outcome_description",
    "performance_table_note",
    "relative_performance_note",
    "table_context_note",
    "table_estimator_note",
    "table_inference_note",
    "table_units_note",
]
