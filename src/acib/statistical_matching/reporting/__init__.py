# Copyright © 2026 TU Wien

"""Render statistical matching results in the console, LaTeX, and plots."""

from .console import (
    ConsoleColumn,
    format_cell,
    format_number,
    format_p_value,
    formatted_cells,
    header_row,
    method_row,
    methods_for_table,
    outcomes_for_table,
    separator,
    statistical_matching_console_table,
    table_columns,
)

__all__ = [
    "ConsoleColumn",
    "format_cell",
    "format_number",
    "format_p_value",
    "formatted_cells",
    "header_row",
    "method_row",
    "methods_for_table",
    "outcomes_for_table",
    "separator",
    "statistical_matching_console_table",
    "table_columns",
]
