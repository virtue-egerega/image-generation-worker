"""Worker configuration, read once from environment variables.

Nothing secret has a default here; tokens and storage keys must come from the
RunPod endpoint's environment variables (or a local, untracked .env file).
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field


def _env_bool(name: str, default: bool = False) -> bool:
    value = os.environ.get(name)
    if value is None or value.strip() == "":
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def _env_int(name: str, default: int) -> int:
    value = os.environ.get(name)
    if value is None or value.strip() == "":
        return default
    try:
        return int(value)
    except ValueError as exc:
        raise ValueError(f"Environment variable {name} must be an integer, got {value!r}") from exc


def _env_float(name: str, default: float) -> float:
    value = os.environ.get(name)
    if value is None or value.strip() == "":
        return default
    try:
        return float(value)
    except ValueError as exc:
        raise ValueError(f"Environment variable {name} must be a number, got {value!r}") from exc


def _env_str(name: str, default: str | None = None) -> str | None:
    value = os.environ.get(name)
    if value is None or value.strip() == "":
        return default
    return value.strip()


# Resolutions published on the official Qwen-Image-2512 model card.
RECOMMENDED_RESOLUTIONS: dict[str, tuple[int, int]] = {
    "1:1": (1328, 1328),
    "16:9": (1664, 928),
    "9:16": (928, 1664),
    "4:3": (1472, 1104),
    "3:4": (1104, 1472),
    "3:2": (1584, 1056),
    "2:3": (1056, 1584),
}


@dataclass(frozen=True)
class Settings:
    # --- Model -------------------------------------------------------------
    model_id: str = "Qwen/Qwen-Image-2512"
    # Pin a specific commit of the HF repo for reproducibility (optional).
    model_revision: str | None = None
    # Optional: the model is not gated, but a token avoids anonymous rate limits.
    hf_token: str | None = None
    # Where weights are downloaded. Must be on the worker's container disk.
    model_cache_dir: str = "/models/hf"
    # none | model | sequential  (see README: GPU sizing)
    cpu_offload: str = "none"

    # --- Generation defaults (from the official model card) ---------------
    default_width: int = 1328
    default_height: int = 1328
    default_steps: int = 50
    default_true_cfg_scale: float = 4.0
    # diffusers only enables true CFG when a negative prompt is provided, so a
    # single space is used by default (as in the Qwen-Image reference code).
    default_negative_prompt: str = " "

    # --- Validation limits --------------------------------------------------
    min_dimension: int = 256
    max_dimension: int = 2048
    max_pixels: int = 1664 * 1664
    max_steps: int = 100
    max_prompt_chars: int = 4000

    # --- Output / storage ---------------------------------------------------
    # s3 | base64 | local
    storage_backend: str = "s3"
    output_format: str = "png"  # png | jpeg | webp
    s3_bucket: str | None = None
    s3_endpoint_url: str | None = None  # e.g. Cloudflare R2 / Backblaze B2 endpoint
    s3_region: str | None = None
    s3_access_key_id: str | None = None
    s3_secret_access_key: str | None = None
    s3_prefix: str = "qwen-image/"
    # If set, URLs are built as f"{public_base_url}/{key}" instead of presigned.
    s3_public_base_url: str | None = None
    s3_presign_expiry_seconds: int = 7 * 24 * 3600
    local_output_dir: str = "./outputs"

    # --- Testing ------------------------------------------------------------
    # MOCK_MODE=1 skips torch/diffusers entirely and returns a placeholder image.
    mock_mode: bool = False

    log_level: str = "INFO"

    allowed_output_formats: tuple[str, ...] = field(default=("png", "jpeg", "webp"))

    @classmethod
    def from_env(cls) -> "Settings":
        settings = cls(
            model_id=_env_str("MODEL_ID", cls.model_id),
            model_revision=_env_str("MODEL_REVISION"),
            hf_token=_env_str("HF_TOKEN"),
            model_cache_dir=_env_str("MODEL_CACHE_DIR", cls.model_cache_dir),
            cpu_offload=(_env_str("CPU_OFFLOAD", cls.cpu_offload) or "none").lower(),
            default_width=_env_int("DEFAULT_WIDTH", cls.default_width),
            default_height=_env_int("DEFAULT_HEIGHT", cls.default_height),
            default_steps=_env_int("DEFAULT_STEPS", cls.default_steps),
            default_true_cfg_scale=_env_float("DEFAULT_TRUE_CFG_SCALE", cls.default_true_cfg_scale),
            max_dimension=_env_int("MAX_DIMENSION", cls.max_dimension),
            max_pixels=_env_int("MAX_PIXELS", cls.max_pixels),
            max_steps=_env_int("MAX_STEPS", cls.max_steps),
            storage_backend=(_env_str("STORAGE_BACKEND", cls.storage_backend) or "s3").lower(),
            output_format=(_env_str("OUTPUT_FORMAT", cls.output_format) or "png").lower(),
            s3_bucket=_env_str("S3_BUCKET"),
            s3_endpoint_url=_env_str("S3_ENDPOINT_URL"),
            s3_region=_env_str("S3_REGION"),
            s3_access_key_id=_env_str("S3_ACCESS_KEY_ID"),
            s3_secret_access_key=_env_str("S3_SECRET_ACCESS_KEY"),
            s3_prefix=_env_str("S3_PREFIX", cls.s3_prefix) or "",
            s3_public_base_url=_env_str("S3_PUBLIC_BASE_URL"),
            s3_presign_expiry_seconds=_env_int("S3_PRESIGN_EXPIRY_SECONDS", cls.s3_presign_expiry_seconds),
            local_output_dir=_env_str("LOCAL_OUTPUT_DIR", cls.local_output_dir),
            mock_mode=_env_bool("MOCK_MODE", False),
            log_level=(_env_str("LOG_LEVEL", cls.log_level) or "INFO").upper(),
        )
        settings.validate()
        return settings

    def validate(self) -> None:
        """Fail fast at worker startup on misconfiguration."""
        if self.cpu_offload not in {"none", "model", "sequential"}:
            raise ValueError("CPU_OFFLOAD must be one of: none, model, sequential")
        if self.storage_backend not in {"s3", "base64", "local"}:
            raise ValueError("STORAGE_BACKEND must be one of: s3, base64, local")
        if self.output_format not in self.allowed_output_formats:
            raise ValueError(f"OUTPUT_FORMAT must be one of: {', '.join(self.allowed_output_formats)}")
        if self.storage_backend == "s3":
            missing = [
                name
                for name, value in (
                    ("S3_BUCKET", self.s3_bucket),
                    ("S3_ACCESS_KEY_ID", self.s3_access_key_id),
                    ("S3_SECRET_ACCESS_KEY", self.s3_secret_access_key),
                )
                if not value
            ]
            if missing:
                raise ValueError(
                    "STORAGE_BACKEND=s3 requires these environment variables: " + ", ".join(missing)
                )
