# Copyright © 2026 TU Wien

"""Public configuration entry points for the research pipeline."""

from acib.mobility.config import (
    MobilityConfig,
    MobilityOutputs,
)
from acib.name_disambiguation.config import (
    NameDisambiguationConfig,
    NameDisambiguationOutputs,
)
from acib.name_disambiguation.scoring_config import (
    PairScoringRules,
    PairScoringWeights,
)
from acib.name_matching.config import (
    NameMatchingConfig,
    NameMatchingOutputs,
)
from acib.regression.config import (
    LoadedRegressionInputs,
    RegressionConfig,
    RegressionModelConfig,
    RegressionModelType,
    RegressionOutcomeMetadata,
    RegressionOutcomeType,
    RegressionOutputs,
)
from acib.statistical_matching.config import (
    StatisticalMatchingConfig,
    StatisticalMatchingOutputs,
)

from .assembly import (
    DataConfig,
    PipelineConfig,
    load_pipeline_config,
)
from .disambiguation import load_name_disambiguation_config
from .mobility import load_mobility_config
from .name_matching import load_name_matching_config
from .paths import (
    PROJECT_ROOT,
    resolve_config_path,
)
from .regression import (
    load_regression_config,
    load_regression_data,
)
from .statistical_matching import load_statistical_matching_config

__all__ = [
    "PROJECT_ROOT",
    "DataConfig",
    "LoadedRegressionInputs",
    "MobilityConfig",
    "MobilityOutputs",
    "NameDisambiguationConfig",
    "NameDisambiguationOutputs",
    "NameMatchingConfig",
    "NameMatchingOutputs",
    "PairScoringRules",
    "PairScoringWeights",
    "PipelineConfig",
    "RegressionConfig",
    "RegressionModelConfig",
    "RegressionModelType",
    "RegressionOutcomeMetadata",
    "RegressionOutcomeType",
    "RegressionOutputs",
    "StatisticalMatchingConfig",
    "StatisticalMatchingOutputs",
    "load_mobility_config",
    "load_name_disambiguation_config",
    "load_name_matching_config",
    "load_pipeline_config",
    "load_regression_config",
    "load_regression_data",
    "load_statistical_matching_config",
    "resolve_config_path",
]
