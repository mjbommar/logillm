from .parameter_tuner import (
    GridParameterTuner,
    ParameterTuner,
    RandomParameterTuner,
    LHSParameterTuner,
    BayesianParameterTuner,
)

# Backward-compatible aliases
ParamTuner = ParameterTuner
GridParamTuner = GridParameterTuner
RandomParamTuner = RandomParameterTuner
LHSParamTuner = LHSParameterTuner
BayesianParamTuner = BayesianParameterTuner

__all__ = [
    "ParameterTuner",
    "GridParameterTuner",
    "RandomParameterTuner",
    "LHSParameterTuner",
    "BayesianParameterTuner",
    # Aliases
    "ParamTuner",
    "GridParamTuner",
    "RandomParamTuner",
    "LHSParamTuner",
    "BayesianParamTuner",
]
