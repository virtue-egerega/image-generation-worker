"""Mock-mode tests: exercise validation, the handler and storage without torch or a GPU."""

import base64
import io

import pytest
from PIL import Image

import handler as worker
from config import Settings
from validation import MAX_SEED, ValidationError, validate_input


@pytest.fixture
def settings():
    return Settings(mock_mode=True, storage_backend="base64")


@pytest.fixture
def ready_worker(monkeypatch):
    monkeypatch.setenv("MOCK_MODE", "1")
    monkeypatch.setenv("STORAGE_BACKEND", "base64")
    worker.init_worker()
    assert worker.INIT_ERROR is None
    yield worker


# --- validation ------------------------------------------------------------

def test_defaults_applied(settings):
    req = validate_input({"prompt": "  a cat  "}, settings)
    assert req.prompt == "a cat"
    assert (req.width, req.height) == (1328, 1328)
    assert req.num_inference_steps == 50
    assert req.true_cfg_scale == 4.0
    assert req.negative_prompt == " "
    assert 0 <= req.seed <= MAX_SEED


@pytest.mark.parametrize(
    "payload, message",
    [
        (None, "JSON object"),
        ({}, "'prompt' is required"),
        ({"prompt": "   "}, "'prompt' is required"),
        ({"prompt": 5}, "'prompt' is required"),
        ({"prompt": "x", "width": 1000}, "multiple of 16"),
        ({"prompt": "x", "width": 4096}, "between"),
        ({"prompt": "x", "width": "1024"}, "integer"),
        ({"prompt": "x", "width": True}, "boolean"),
        ({"prompt": "x", "width": 2048, "height": 2048}, "pixels"),
        ({"prompt": "x", "num_inference_steps": 0}, "num_inference_steps"),
        ({"prompt": "x", "seed": -1}, "seed"),
        ({"prompt": "x", "seed": 1.5}, "integer"),
        ({"prompt": "x", "negative_prompt": 3}, "negative_prompt"),
        ({"prompt": "x", "true_cfg_scale": 0.5}, "true_cfg_scale"),
        ({"prompt": "x", "guidance": 3}, "Unknown input field"),
    ],
)
def test_invalid_inputs(settings, payload, message):
    with pytest.raises(ValidationError, match=message):
        validate_input(payload, settings)


def test_official_resolutions_accepted(settings):
    from config import RECOMMENDED_RESOLUTIONS

    for width, height in RECOMMENDED_RESOLUTIONS.values():
        req = validate_input({"prompt": "x", "width": width, "height": height}, settings)
        assert (req.width, req.height) == (width, height)


# --- handler ---------------------------------------------------------------

def test_handler_success_base64(ready_worker):
    out = ready_worker.handler({"id": "job-1", "input": {"prompt": "a cat", "width": 512, "height": 768, "seed": 7}})
    assert "error" not in out
    assert out["mock"] is True
    assert out["parameters"]["seed"] == 7
    image = Image.open(io.BytesIO(base64.b64decode(out["image_base64"])))
    assert image.size == (512, 768)


def test_handler_reuses_loaded_generator(ready_worker):
    generator = ready_worker.GENERATOR
    for i in range(3):
        out = ready_worker.handler({"id": f"job-{i}", "input": {"prompt": f"prompt {i}", "width": 256, "height": 256}})
        assert "error" not in out
    assert ready_worker.GENERATOR is generator


def test_handler_same_seed_is_deterministic(ready_worker):
    job = {"id": "j", "input": {"prompt": "a", "width": 256, "height": 256, "seed": 123}}
    assert ready_worker.handler(job)["image_base64"] == ready_worker.handler(job)["image_base64"]


def test_handler_returns_validation_error(ready_worker):
    out = ready_worker.handler({"id": "bad", "input": {"width": 512}})
    assert out["error"].startswith("Invalid input:")


def test_handler_reports_generation_failure(ready_worker, monkeypatch):
    def boom(_request):
        raise RuntimeError("kaboom")

    monkeypatch.setattr(ready_worker.GENERATOR, "generate", boom)
    out = ready_worker.handler({"id": "x", "input": {"prompt": "a"}})
    assert "kaboom" in out["error"]


def test_local_storage(monkeypatch, tmp_path):
    monkeypatch.setenv("MOCK_MODE", "1")
    monkeypatch.setenv("STORAGE_BACKEND", "local")
    monkeypatch.setenv("LOCAL_OUTPUT_DIR", str(tmp_path))
    worker.init_worker()
    out = worker.handler({"id": "loc", "input": {"prompt": "a", "width": 256, "height": 256}})
    assert Image.open(out["image_path"]).size == (256, 256)


def test_init_error_when_s3_credentials_missing(monkeypatch):
    monkeypatch.setenv("MOCK_MODE", "1")
    monkeypatch.setenv("STORAGE_BACKEND", "s3")
    for name in ("S3_BUCKET", "S3_ACCESS_KEY_ID", "S3_SECRET_ACCESS_KEY"):
        monkeypatch.delenv(name, raising=False)
    worker.init_worker()
    out = worker.handler({"id": "x", "input": {"prompt": "a"}})
    assert "S3_BUCKET" in out["error"]
