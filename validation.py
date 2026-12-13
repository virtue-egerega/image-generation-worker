"""Input validation for generation jobs. Pure Python: no torch import."""

from __future__ import annotations

import secrets
from dataclasses import asdict, dataclass
from typing import Any

from config import Settings

MAX_SEED = 2**32 - 1
# QwenImage latents are 8x downsampled by the VAE and packed in 2x2 patches.
DIMENSION_MULTIPLE = 16

ALLOWED_KEYS = {
    "prompt",
    "negative_prompt",
    "width",
    "height",
    "num_inference_steps",
    "seed",
    "true_cfg_scale",
}


class ValidationError(ValueError):
    """Raised when job input is invalid. The message is safe to return to clients."""


@dataclass(frozen=True)
class GenerationRequest:
    prompt: str
    negative_prompt: str
    width: int
    height: int
    num_inference_steps: int
    seed: int
    true_cfg_scale: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _require_int(name: str, value: Any) -> int:
    # bool is a subclass of int; reject it explicitly.
    if isinstance(value, bool):
        raise ValidationError(f"'{name}' must be an integer, not a boolean")
    if isinstance(value, float) and value.is_integer():
        return int(value)
    if not isinstance(value, int):
        raise ValidationError(f"'{name}' must be an integer")
    return value


def _require_number(name: str, value: Any) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValidationError(f"'{name}' must be a number")
    return float(value)


def validate_input(job_input: Any, settings: Settings) -> GenerationRequest:
    if not isinstance(job_input, dict):
        raise ValidationError("Job 'input' must be a JSON object")

    unknown = sorted(set(job_input) - ALLOWED_KEYS)
    if unknown:
        raise ValidationError(
            f"Unknown input field(s): {', '.join(unknown)}. Allowed: {', '.join(sorted(ALLOWED_KEYS))}"
        )

    # prompt -----------------------------------------------------------------
    prompt = job_input.get("prompt")
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValidationError("'prompt' is required and must be a non-empty string")
    prompt = prompt.strip()
    if len(prompt) > settings.max_prompt_chars:
        raise ValidationError(f"'prompt' must be at most {settings.max_prompt_chars} characters")

    # negative_prompt ----------------------------------------------------------
    negative_prompt = job_input.get("negative_prompt")
    if negative_prompt is None or (isinstance(negative_prompt, str) and not negative_prompt.strip()):
        negative_prompt = settings.default_negative_prompt
    elif not isinstance(negative_prompt, str):
        raise ValidationError("'negative_prompt' must be a string")
    elif len(negative_prompt) > settings.max_prompt_chars:
        raise ValidationError(f"'negative_prompt' must be at most {settings.max_prompt_chars} characters")

    # width / height -----------------------------------------------------------
    width = job_input.get("width", settings.default_width)
    height = job_input.get("height", settings.default_height)
    width = _require_int("width", width)
    height = _require_int("height", height)
    for name, value in (("width", width), ("height", height)):
        if not settings.min_dimension <= value <= settings.max_dimension:
            raise ValidationError(
                f"'{name}' must be between {settings.min_dimension} and {settings.max_dimension}"
            )
        if value % DIMENSION_MULTIPLE != 0:
            raise ValidationError(f"'{name}' must be a multiple of {DIMENSION_MULTIPLE}")
    if width * height > settings.max_pixels:
        raise ValidationError(
            f"width*height must be at most {settings.max_pixels} pixels (got {width * height})"
        )

    # num_inference_steps ------------------------------------------------------
    steps = _require_int("num_inference_steps", job_input.get("num_inference_steps", settings.default_steps))
    if not 1 <= steps <= settings.max_steps:
        raise ValidationError(f"'num_inference_steps' must be between 1 and {settings.max_steps}")

    # true_cfg_scale -----------------------------------------------------------
    cfg = _require_number("true_cfg_scale", job_input.get("true_cfg_scale", settings.default_true_cfg_scale))
    if not 1.0 <= cfg <= 20.0:
        raise ValidationError("'true_cfg_scale' must be between 1.0 and 20.0")

    # seed -------------------------------------------------------------------
    seed = job_input.get("seed")
    if seed is None:
        seed = secrets.randbelow(MAX_SEED + 1)
    else:
        seed = _require_int("seed", seed)
        if not 0 <= seed <= MAX_SEED:
            raise ValidationError(f"'seed' must be between 0 and {MAX_SEED}")

    return GenerationRequest(
        prompt=prompt,
        negative_prompt=negative_prompt,
        width=width,
        height=height,
        num_inference_steps=steps,
        seed=seed,
        true_cfg_scale=cfg,
    )
