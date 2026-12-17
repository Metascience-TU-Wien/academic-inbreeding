# Copyright © 2026 TU Wien

"""Generate fictional regression inputs for the example notebooks."""

from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import pandas as pd

from acib.constants import (
    ABSOLUTE_P_TOP_1,
    ABSOLUTE_P_TOP_5,
    ABSOLUTE_P_TOP_10,
    ACADEMIC_AGE,
    DOMAIN_SHARE_COLUMNS,
    FIELD_SHARE_COLUMNS,
    FIRST_YEAR,
    HAZEN_PERCENTILE,
    IS_INBRED,
    N_PUBLIC,
    PP_TOP_1,
    PP_TOP_5,
    PP_TOP_10,
    TITLE,
)
from acib.mobility.constants import (
    COAFFILIATION_PUBLICATION_SHARE,
    MEDIAN_COAUTHORS_PER_PUBLICATION,
    N_AUTHOR_AWAY_YEARS_ABROAD,
    N_AUTHOR_AWAY_YEARS_ABROAD_PERIOD,
    N_AUTHOR_AWAY_YEARS_DOMESTIC,
    N_AUTHOR_AWAY_YEARS_DOMESTIC_PERIOD,
    N_AWAY_YEARS,
    N_AWAY_YEARS_ABROAD,
    N_AWAY_YEARS_ABROAD_PERIOD,
    N_AWAY_YEARS_DOMESTIC,
    N_AWAY_YEARS_DOMESTIC_PERIOD,
    PUBLICATION_HISTORY_YEARS,
)
from acib.pipeline.config import load_regression_config
from acib.regression.constants import COAUTHORS_50_REACHABLE, N_COAUTHORS_50
from acib.regression.fields import ASJC_DOMAIN_CODES, ASJC_FIELD_NAMES

_SEED = 49013
_ROW_COUNT = 720
_TITLES = ("Full Prof.", "Ao. Prof.", "Ass. Prof.", "FH-Prof.", "FH-Ass. Prof.")
_SYNTHETIC_CONFIG = Path("config/pipeline_synthetic.toml")


def build_synthetic_regression_input() -> pd.DataFrame:
    """Draw independent fictional records using hand-specified distributions.

    :return: Model inputs without identifiers, names, locations, or institutions.
    """
    rng = np.random.default_rng(_SEED)
    n = _ROW_COUNT
    age = rng.integers(6, 32, n)
    first_year = rng.integers(1990, 1996, n)
    inbred = rng.random(n) < 0.5
    mean_publications = np.exp(2.5 + 0.045 * age + 0.12 * inbred)
    publications = rng.negative_binomial(3, 3 / (3 + mean_publications), n)
    publications = publications.clip(min=1)
    top_10 = rng.beta(3, 18, n)
    top_5 = top_10 * rng.beta(4, 5, n)
    top_1 = top_5 * rng.beta(2, 8, n)
    domestic = rng.binomial(age, 0.16)
    abroad = rng.binomial(age - domestic, 0.22)
    domestic_period = domestic + rng.binomial(age - domestic - abroad, 0.1)
    abroad_period = abroad + rng.binomial(age - domestic_period - abroad, 0.1)
    core_reachable = rng.random(n) < 0.8
    data = pd.DataFrame(
        {
            HAZEN_PERCENTILE: rng.normal(53, 12, n).clip(0, 100),
            PP_TOP_10: top_10,
            PP_TOP_5: top_5,
            PP_TOP_1: top_1,
            ABSOLUTE_P_TOP_10: publications * top_10,
            ABSOLUTE_P_TOP_5: publications * top_5,
            ABSOLUTE_P_TOP_1: publications * top_1,
            N_PUBLIC: publications,
            IS_INBRED: inbred,
            TITLE: rng.choice(_TITLES, n),
            ACADEMIC_AGE: age,
            PUBLICATION_HISTORY_YEARS: age,
            FIRST_YEAR: first_year,
            COAFFILIATION_PUBLICATION_SHARE: rng.beta(2, 8, n),
            MEDIAN_COAUTHORS_PER_PUBLICATION: rng.integers(0, 25, n) / 2,
            N_COAUTHORS_50: rng.integers(1, 13, n) * core_reachable,
            COAUTHORS_50_REACHABLE: core_reachable.astype(int),
            N_AWAY_YEARS: domestic + abroad,
            N_AWAY_YEARS_DOMESTIC: domestic,
            N_AWAY_YEARS_ABROAD: abroad,
            N_AWAY_YEARS_DOMESTIC_PERIOD: domestic_period,
            N_AWAY_YEARS_ABROAD_PERIOD: abroad_period,
            N_AUTHOR_AWAY_YEARS_DOMESTIC: domestic,
            N_AUTHOR_AWAY_YEARS_ABROAD: abroad,
            N_AUTHOR_AWAY_YEARS_DOMESTIC_PERIOD: domestic_period,
            N_AUTHOR_AWAY_YEARS_ABROAD_PERIOD: abroad_period,
        }
    )
    concentrations = [3 if field == "med_share" else 0.8 for field in FIELD_SHARE_COLUMNS]
    shares = pd.DataFrame(rng.dirichlet(concentrations, n), columns=list(FIELD_SHARE_COLUMNS))
    for domain, codes in ASJC_DOMAIN_CODES.items():
        shares[f"{domain}_share"] = shares[
            [f"{ASJC_FIELD_NAMES[code]}_share" for code in codes]
        ].sum(axis=1)
    return data.join(shares.loc[:, [*FIELD_SHARE_COLUMNS, *DOMAIN_SHARE_COLUMNS]])


def ensure_synthetic_regression_input(regression_input_path: Path, repo_root: Path) -> None:
    """Generate the notebook fixture only if the synthetic profile's CSV is absent.

    :param regression_input_path: Regression output path from the synthetic profile.
    :param repo_root: Repository root containing the synthetic profile.
    :raises ValueError: If the requested destination is not the synthetic output path.
    :raises OSError: If the fixture cannot be written.
    """
    config = load_regression_config(repo_root / _SYNTHETIC_CONFIG)
    if regression_input_path.resolve() != config.outputs.regression_input.resolve():
        raise ValueError("Synthetic generation is restricted to the synthetic regression profile.")

    if regression_input_path.is_file():
        return

    regression_input_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path: Path | None = None
    try:
        with NamedTemporaryFile(
            mode="w", encoding="utf-8", newline="", dir=regression_input_path.parent, delete=False
        ) as temporary_file:
            temporary_path = Path(temporary_file.name)
            build_synthetic_regression_input().to_csv(
                temporary_file, index=False, float_format="%.10g", lineterminator="\n"
            )
        try:
            # A second notebook may have generated the fixture in the meantime.
            regression_input_path.hardlink_to(temporary_path)
        except FileExistsError:
            if not regression_input_path.is_file():
                raise
    finally:
        if temporary_path is not None:
            temporary_path.unlink()
