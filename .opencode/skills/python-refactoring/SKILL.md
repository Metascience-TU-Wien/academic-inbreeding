---
name: python-refactoring
description: Use when refactoring or migrating Python pipeline code, adding type annotations and Sphinx docstrings, deduplicating implementations, or extracting shared utilities.
---

# Python refactoring

Apply these standards when changing migrated Python implementation code. Improve structure without changing the research pipeline's behavior.

## Behavior preservation

- Before refactoring, inspect the complete relevant codebase, project architecture,
  and established module conventions. Review implementations and call sites, not
  only filenames or imports.
- Search for duplicate functionality and reuse opportunities before creating
  utilities. Reuse or consolidate only when semantics, inputs, outputs, and
  side effects match; keep domain-specific behavior in its package.
- Preserve algorithms, thresholds, classification rules, statistical methods, ordering, side effects, and output semantics exactly unless the user explicitly approves a behavior change.
- Preserve the semantics of TOML configuration, including defaults and interpretation.
- Compare related implementations before deduplicating. Reuse an existing target function only when its semantics match. Similar-looking functions with different behavior must remain distinct.
- Avoid speculative abstractions. Extract shared utilities only for genuinely shared behavior; document who uses them and consider dependencies with future stages.
- Keep stage-specific code in its stage package and avoid circular imports.
- Separate input/output, in-memory computation, scientific classification, and
  workflow orchestration where those responsibilities are distinct.
- Preserve public interfaces and downstream compatibility when moving code;
  account for monkeypatches, serialization/pickling, and other runtime contracts.
- Establish a behavioral baseline before changing behavior-sensitive code, then
  compare exact DataFrame schemas, values, ordering, dtypes, and serialized
  outputs where the contract requires exact equivalence.

## Module cohesion and size

- Prefer focused modules of approximately 200–300 lines; treat 500 lines as a
  soft review limit and strongly prioritize modules exceeding 1,000 lines.
- Treat line counts as review signals, not hard limits. Do not split cohesive
  functionality arbitrarily just to meet a target; document a clear reason for
  larger modules.
- During repository-level reviews, record oversized modules and prioritize
  follow-up work without restructuring unrelated packages in a focused task.

## Python style and documentation

- Add useful Python type annotations to functions, methods, and public attributes where appropriate. Keep annotations consistent with runtime behavior and project conventions.
- Write docstrings in American English using Sphinx/reStructuredText conventions.
- Every public function, class, and method requires a docstring. Complex private functions require one; trivial private helpers may omit it.
- Include a concise description and applicable `:param name:`, `:return:`, and `:raises ExceptionType:` fields. Document parameters, return values, or exceptions only when applicable; do not add empty fields.
- Do not repeat type information already expressed by annotations in docstring text.
- Prefer clear names and small cohesive functions. Avoid unrelated cleanup that expands migration scope.

## Constants and DataFrame schemas

- Follow PEP 8 naming conventions. Define named constants at module scope after imports. Use `UPPER_SNAKE_CASE` for public constants and `_UPPER_SNAKE_CASE` for private module-level constants. Use `snake_case` for ordinary local variables.
- Define named constants for stable input and output DataFrame schema column names. Use those constants consistently for indexing, assignment, selection, filtering, merge/join keys, grouping, aggregation, renaming, and dropping columns—not only where a column first appears.
- Before adding a column-name constant, search for an existing constant and reuse it when it denotes the same column. Give schema constants descriptive names that match their actual column values, and preserve the literal values, column order, and schema.
- Put stage-level schema constants used across modules in that stage's `constants.py` (for example, `acib/name_matching/constants.py`). Put genuinely shared constants used by multiple stages in `src/acib/constants.py`, and import them directly from `acib.constants`. In particular, share DataFrame column names only when both value and field semantics are identical. Never duplicate a shared field constant in multiple stage-specific `constants.py` modules.
- During each stage migration, inspect both already-migrated and not-yet-migrated stages for constants representing the same field. Consolidate only confirmed cross-stage reuse, update all affected imports, and avoid dependencies on unmigrated stage packages. If future reuse is uncertain, keep the constant stage-specific until reuse is established.
- Revisit existing constant definitions when migrating a new stage and consolidate any newly confirmed shared constants. Do not create a global module for unrelated constants or consolidate fields based only on similar names or string values.
- Keep implementation-only constants in the module where they are used, at module scope after imports, using a private `_UPPER_SNAKE_CASE` name. This includes named DataFrame helper-column names even when only one function uses them; do not define named constants inside function bodies. For example, define `_NORMALIZED_NAME_COLUMN = "norm_name"` at module scope if a function uses that temporary merge key. Reserve stage `constants.py` modules for schema names and values reused across modules. Do not create constants for arbitrary strings such as log/error messages or file extensions.
- During migration/refactoring, update all affected imports and references. Preserve existing behavior, scientific methods, thresholds, and calculations; then run Ruff and mypy.

Example of naming schema columns and a schema tuple:

```python
AFFILIATION_ID = "affiliation_id"
AFFILIATION_ID_PARENT = "affiliation_id_parent"
AFFILIATION_ID_PARENT_CHATGPT = "affiliation_id_parent_chatgpt"
AFFILIATION_ID_PARENT_SPLINK_CHATGPT = "affiliation_id_parent_splink_chatgpt"
AFFILIATION_NAME = "affiliation_name"

AUTHOR_COLUMNS = (
    AFFILIATION_ID,
    AFFILIATION_ID_PARENT,
    AFFILIATION_ID_PARENT_CHATGPT,
    AFFILIATION_ID_PARENT_SPLINK_CHATGPT,
    AFFILIATION_NAME,
)

def select_affiliations(frame: pd.DataFrame) -> pd.DataFrame:
    """Select the affiliation schema columns present in a frame.

    :param frame: Input affiliation records.
    :return: A frame containing available schema columns in declared order.
    """
    return frame.loc[:, [column for column in AUTHOR_COLUMNS if column in frame.columns]]
```

Example of a confirmed cross-stage constant and its direct import:

```python
# src/acib/constants.py
AUTHOR_ID = "author_id"
AFFILIATION_ID = "affiliation_id"
RESEARCHER_ID = "sc_id"

# src/acib/name_matching/matching.py
from acib.constants import AUTHOR_ID, AFFILIATION_ID, RESEARCHER_ID
```

Keep schema constants used by multiple modules within one stage in that
stage's `constants.py`; do not add a shared definition until another stage
uses the same field with the same meaning. Keep module-only implementation
constants private in the implementation module.

Example of a private module constant alongside ordinary local names:

```python
_DEFAULT_BATCH_SIZE = 500

def process_records(records: list[Record]) -> list[Record]:
    """Process records in the standard batch size.

    :param records: Records to process.
    :return: Processed records.
    """
    return transform(records, batch_size=_DEFAULT_BATCH_SIZE)
```

## Checks

Run Ruff and mypy using the target repository's configured commands and scope after implementation changes. Report commands, results, and any pre-existing or environment-related failures accurately. Static-analysis success does not replace the approval-gated behavioral tests described by the testing skill.

Before considering Python changes complete, run the repository's applicable
pre-commit hooks against **all changed files** (for example,
`pre-commit run --files <changed paths>`), not only Ruff, Black, or mypy
individually. In this repository Flake8 enforces a 100-character line limit;
Black formatting and Ruff success do not guarantee Flake8 passes. Treat a
passing full pre-commit run as the final hook gate. If any hook reformats files,
rerun the relevant tests and static checks after formatting, then rerun
pre-commit before reporting completion.
