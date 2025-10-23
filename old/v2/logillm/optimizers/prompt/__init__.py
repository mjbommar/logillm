from .prompt_candidate_tuner import PromptCandidateTuner
from .prompt_template_tuner import PromptTemplateTuner

# Backward-compatible aliases
PromptTuner = PromptCandidateTuner
TemplateTuner = PromptTemplateTuner

__all__ = [
    "PromptTemplateTuner",
    "PromptCandidateTuner",
    # Aliases
    "TemplateTuner",
    "PromptTuner",
]
