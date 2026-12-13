"""RunPod Serverless entry point for Qwen-Image-2512 text-to-image.

The model is loaded once at import time (worker start), before
runpod.serverless.start() begins pulling jobs, so every queued job served by
this worker process reuses the same pipeline.
"""

from __future__ import annotations

import logging
import sys
import time
import traceback
from typing import Any

import runpod

from config import Settings
from inference import Generator, build_generator
from storage import Storage
from validation import ValidationError, validate_input

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    stream=sys.stdout,
)
logger = logging.getLogger("worker.handler")

# --------------------------------------------------------------------------
# One-time worker initialisation.
# If it fails, the worker still starts so each job gets a clear error message
# rather than RunPod restarting the container (and re-downloading 58 GB) in a loop.
# --------------------------------------------------------------------------
SETTINGS: Settings | None = None
GENERATOR: Generator | None = None
STORAGE: Storage | None = None
INIT_ERROR: str | None = None


def init_worker() -> None:
    global SETTINGS, GENERATOR, STORAGE, INIT_ERROR
    t0 = time.perf_counter()
    try:
        SETTINGS = Settings.from_env()
        logging.getLogger().setLevel(SETTINGS.log_level)
        logger.info(
            "Initialising worker: model=%s mock=%s storage=%s offload=%s",
            SETTINGS.model_id,
            SETTINGS.mock_mode,
            SETTINGS.storage_backend,
            SETTINGS.cpu_offload,
        )
        STORAGE = Storage(SETTINGS)
        generator = build_generator(SETTINGS)
        generator.load()
        GENERATOR = generator
        INIT_ERROR = None
        logger.info("Worker ready in %.1fs", time.perf_counter() - t0)
    except Exception as exc:  # noqa: BLE001 - we want to report any startup failure
        INIT_ERROR = f"{type(exc).__name__}: {exc}"
        logger.error("Worker initialisation failed after %.1fs: %s", time.perf_counter() - t0, INIT_ERROR)
        logger.debug(traceback.format_exc())


def handler(job: dict[str, Any]) -> dict[str, Any]:
    job_id = str(job.get("id", "local"))

    if INIT_ERROR is not None or GENERATOR is None or SETTINGS is None or STORAGE is None:
        return {"error": f"Worker failed to initialise: {INIT_ERROR or 'unknown error'}"}

    try:
        request = validate_input(job.get("input"), SETTINGS)
    except ValidationError as exc:
        logger.warning("Job %s rejected: %s", job_id, exc)
        return {"error": f"Invalid input: {exc}"}

    logger.info(
        "Job %s: %dx%d, steps=%d, cfg=%.1f, seed=%d, prompt_chars=%d",
        job_id,
        request.width,
        request.height,
        request.num_inference_steps,
        request.true_cfg_scale,
        request.seed,
        len(request.prompt),
    )

    try:
        t0 = time.perf_counter()
        image = GENERATOR.generate(request)
        generation_seconds = time.perf_counter() - t0
        logger.info("Job %s: generated in %.2fs", job_id, generation_seconds)
    except Exception as exc:  # noqa: BLE001
        logger.error("Job %s: generation failed: %s\n%s", job_id, exc, traceback.format_exc())
        message = f"Generation failed: {type(exc).__name__}: {exc}"
        if "OutOfMemoryError" in type(exc).__name__:
            message += " (GPU out of memory: try a smaller width/height, or a GPU with more VRAM)"
        return {"error": message}

    try:
        t0 = time.perf_counter()
        stored = STORAGE.save(image, job_id)
        upload_seconds = time.perf_counter() - t0
    except Exception as exc:  # noqa: BLE001
        logger.error("Job %s: storing image failed: %s\n%s", job_id, exc, traceback.format_exc())
        return {"error": f"Image was generated but could not be stored: {type(exc).__name__}: {exc}"}

    return {
        **stored,
        "model": SETTINGS.model_id,
        "mock": SETTINGS.mock_mode,
        "parameters": {k: v for k, v in request.to_dict().items() if k != "prompt"},
        "timings": {
            "generation_seconds": round(generation_seconds, 3),
            "upload_seconds": round(upload_seconds, 3),
        },
    }


if __name__ == "__main__":
    init_worker()
    runpod.serverless.start({"handler": handler})
