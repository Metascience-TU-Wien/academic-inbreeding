# Copyright © 2026 TU Wien

"""Link predictor correlations to independent adjustment and omission diagnostics."""

from __future__ import annotations

import json

import pandas as pd

from acib.constants import HAZEN_PERCENTILE
from acib.regression.config import RegressionOutputs
from acib.regression.constants import INBREEDING_COEFFICIENT_TERM
from acib.regression.correlation_analysis import INTERCEPT, MODEL_ID, CorrelationDesign
from acib.regression.covariate_influence import LEAVE_ONE_OUT, SINGLE_ADJUSTMENT

INFLUENCE_LINK_FILENAME = "correlation_covariate_influence.csv"


def link_covariate_influence(
    design: CorrelationDesign,
    pearson: pd.DataFrame,
    outputs: RegressionOutputs,
    *,
    input_digest: str,
) -> tuple[pd.DataFrame | None, str]:
    """Relate saved matched-cohort influence contrasts to correlations of their blocks.

    :param design: Fitted M9 design used in the current diagnostic.
    :param pearson: Full Pearson matrix on fitted title coding.
    :param outputs: Existing covariate-influence outputs, never modified.
    :param input_digest: SHA-256 of the current canonical regression input.
    :return: Linked effects if provenance matches, and a status for the summary.
    """
    paths = (
        outputs.covariate_influence_metadata,
        outputs.covariate_influence_rankings,
        outputs.model_coefficients,
        outputs.covariate_influence_effects,
    )
    if not all(path.is_file() for path in paths):
        return None, "Covariate-influence outputs are absent or incomplete; no comparison was made."
    meta = json.loads(paths[0].read_text(encoding="utf-8"))
    if meta["regression_input_sha256"] != input_digest:
        return None, "Covariate-influence input checksum differs; no comparison was made."
    ranking = pd.read_csv(paths[1])
    coefficients = pd.read_csv(paths[2])
    effects = pd.read_csv(paths[3])
    n = len(design.fitted)
    if meta["observations_per_model"] != n or not effects["n_obs"].eq(n).all():
        return None, "Covariate-influence rows use a different sample size; no comparison was made."
    mwpr = coefficients.loc[coefficients["dependent_variable"].eq(HAZEN_PERCENTILE)]
    terms = mwpr.groupby("model_id")["term"].agg(frozenset)
    exact = frozenset([INTERCEPT, *design.fitted.columns])
    if terms.get(MODEL_ID) != exact:
        return None, "Saved covariate-influence M9 terms differ; no comparison was made."
    m9_effect = effects.loc[
        effects["model_id"].eq(MODEL_ID) & effects["dependent_variable"].eq(HAZEN_PERCENTILE),
        "estimate",
    ]
    estimate = float(design.fit.fit.params[INBREEDING_COEFFICIENT_TERM])
    if m9_effect.empty or not m9_effect.sub(estimate).abs().le(1e-8).all():
        return None, "Saved covariate-influence M9 estimate differs; no comparison was made."

    def eligible(analysis: str) -> pd.DataFrame:
        data = effects.loc[effects["analysis"].eq(analysis)]
        data = data.loc[~data["model_id"].isin(["unadjusted", MODEL_ID])]
        ranks = ranking.loc[
            ranking["analysis"].eq(analysis), ["dependent_variable", "model_id", "rank"]
        ]
        return data.merge(ranks, on=["dependent_variable", "model_id"], how="left")

    single = eligible(SINGLE_ADJUSTMENT)
    omissions = eligible(LEAVE_ONE_OUT)
    blocks = {}
    for model_id in single["model_id"].unique():
        block = terms[model_id] - {INTERCEPT, INBREEDING_COEFFICIENT_TERM}
        omitted = [mid for mid in omissions["model_id"].unique() if exact - terms[mid] == block]
        if not block or len(omitted) != 1 or not block <= set(pearson.columns):
            return None, "Saved adjustment and omission terms do not match one-to-one."
        block_columns = [name for name in pearson.columns if name in block]
        external = [
            name for name in pearson.columns if name not in {*block, INBREEDING_COEFFICIENT_TERM}
        ]
        pairs = pearson.loc[block_columns, external].stack().dropna()
        if len(pairs):
            strongest = pairs.abs().idxmax()
            strongest_pair = (strongest[0], strongest[1], pairs.loc[strongest])
        else:
            strongest_pair = (None, None, None)
        blocks[model_id] = (omitted[0], strongest_pair)

    omitted_effects = omissions.set_index(["dependent_variable", "model_id"])
    rows = []
    for row in single.itertuples(index=False):
        omitted_id, (predictor, other, correlation) = blocks[row.model_id]
        omission = omitted_effects.loc[(row.dependent_variable, omitted_id)]
        rows.append(
            {
                "dependent_variable": row.dependent_variable,
                "adjustment": row.adjustment,
                "single_model_id": row.model_id,
                "attenuation_pct": row.attenuation_pct,
                "attenuation_status": row.attenuation_status,
                "single_rank": row.rank,
                "omission_model_id": omitted_id,
                "difference_from_m9": omission["difference_from_m9"],
                "omission_rank": omission["rank"],
                "block_predictor": predictor,
                "strongest_other_adjusting_predictor": other,
                "pearson": correlation,
            }
        )
    return (
        pd.DataFrame(rows),
        "Covariate-influence results matched the input checksum and M9 design.",
    )
