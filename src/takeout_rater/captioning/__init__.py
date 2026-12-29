"""Auto-captioning (Florence-2) and shared prompt resolution for AI scorers."""

from takeout_rater.captioning.engine import (
    AVAILABLE_MODELS,
    AVAILABLE_TASKS,
    DEFAULT_MODEL_ID,
    DEFAULT_TASK,
    CaptionEngine,
    cuda_available,
    florence2_available,
)
from takeout_rater.captioning.prompts import (
    extract_embedded_prompt_from_metadata,
    list_promptable_asset_ids,
    resolve_asset_prompts,
)

__all__ = [
    "AVAILABLE_MODELS",
    "AVAILABLE_TASKS",
    "DEFAULT_MODEL_ID",
    "DEFAULT_TASK",
    "CaptionEngine",
    "cuda_available",
    "extract_embedded_prompt_from_metadata",
    "florence2_available",
    "list_promptable_asset_ids",
    "resolve_asset_prompts",
]
