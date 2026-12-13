"""Model download, loading and image generation.

torch / diffusers are imported lazily inside QwenImageGenerator so that
MOCK_MODE (and the unit tests) run on a machine without a GPU or those packages.
"""

from __future__ import annotations

import logging
import os
import random
import time
from typing import Protocol

from PIL import Image, ImageDraw

from config import Settings
from validation import GenerationRequest

logger = logging.getLogger("worker.inference")


class Generator(Protocol):
    def load(self) -> None: ...

    def generate(self, request: GenerationRequest) -> Image.Image: ...


class QwenImageGenerator:
    """Wraps diffusers' QwenImagePipeline. Load once, generate many times."""

    def __init__(self, settings: Settings):
        self.settings = settings
        self.pipe = None
        self._torch = None

    def load(self) -> None:
        if self.pipe is not None:
            return

        import torch
        from diffusers import QwenImagePipeline
        from huggingface_hub import snapshot_download

        self._torch = torch
        s = self.settings

        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is not available in this worker; Qwen-Image-2512 requires a GPU.")
        props = torch.cuda.get_device_properties(0)
        logger.info(
            "GPU: %s, %.1f GiB VRAM, torch %s, CUDA %s",
            props.name,
            props.total_memory / 1024**3,
            torch.__version__,
            torch.version.cuda,
        )

        # 1) Download weights to local container disk (no Network Volume).
        os.makedirs(s.model_cache_dir, exist_ok=True)
        logger.info("Downloading %s (revision=%s) to %s ...", s.model_id, s.model_revision or "main", s.model_cache_dir)
        t0 = time.perf_counter()
        local_path = snapshot_download(
            repo_id=s.model_id,
            revision=s.model_revision,
            cache_dir=s.model_cache_dir,
            token=s.hf_token,
        )
        logger.info("Download finished in %.1fs: %s", time.perf_counter() - t0, local_path)

        # 2) Load the pipeline in bfloat16, as in the official quick start.
        t0 = time.perf_counter()
        pipe = QwenImagePipeline.from_pretrained(local_path, torch_dtype=torch.bfloat16)
        if s.cpu_offload == "model":
            pipe.enable_model_cpu_offload()
        elif s.cpu_offload == "sequential":
            pipe.enable_sequential_cpu_offload()
        else:
            pipe = pipe.to("cuda")
        pipe.set_progress_bar_config(disable=True)
        self.pipe = pipe
        logger.info(
            "Pipeline loaded in %.1fs (cpu_offload=%s, GPU memory allocated %.1f GiB)",
            time.perf_counter() - t0,
            s.cpu_offload,
            torch.cuda.memory_allocated() / 1024**3,
        )

    def generate(self, request: GenerationRequest) -> Image.Image:
        if self.pipe is None:
            raise RuntimeError("Model is not loaded")
        torch = self._torch
        generator = torch.Generator(device="cuda").manual_seed(request.seed)
        try:
            with torch.inference_mode():
                result = self.pipe(
                    prompt=request.prompt,
                    negative_prompt=request.negative_prompt,
                    width=request.width,
                    height=request.height,
                    num_inference_steps=request.num_inference_steps,
                    true_cfg_scale=request.true_cfg_scale,
                    generator=generator,
                )
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            raise
        return result.images[0]


class MockGenerator:
    """Returns a deterministic placeholder image. No model, no GPU, no downloads."""

    def __init__(self, settings: Settings):
        self.settings = settings
        self.loaded = False

    def load(self) -> None:
        logger.info("MOCK_MODE enabled: skipping model download and load")
        self.loaded = True

    def generate(self, request: GenerationRequest) -> Image.Image:
        rng = random.Random(request.seed)
        color = tuple(rng.randrange(256) for _ in range(3))
        image = Image.new("RGB", (request.width, request.height), color)
        draw = ImageDraw.Draw(image)
        text = f"MOCK  seed={request.seed}  {request.width}x{request.height}\n{request.prompt[:80]}"
        draw.multiline_text((16, 16), text, fill=(255, 255, 255))
        return image


def build_generator(settings: Settings) -> Generator:
    return MockGenerator(settings) if settings.mock_mode else QwenImageGenerator(settings)
