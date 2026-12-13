# Qwen-Image-2512 RunPod Serverless worker

A RunPod Serverless (queue-based) worker that runs
[`Qwen/Qwen-Image-2512`](https://huggingface.co/Qwen/Qwen-Image-2512) text-to-image
with Hugging Face Diffusers (`QwenImagePipeline`). The worker uploads each image to
S3-compatible storage and returns its URL.

> **Status:** request handling, validation, storage and the Docker build have been
> tested locally in mock mode. **Real GPU inference has not been tested yet.** The first run
> on RunPod is the first real test.

## Files

| File | Purpose |
|---|---|
| `handler.py` | RunPod entry point. Loads the model once at worker start, then serves jobs |
| `inference.py` | Downloads the weights, loads `QwenImagePipeline` and generates. Also holds `MockGenerator` |
| `validation.py` | Input validation and defaults (pure Python) |
| `storage.py` | Output backends: `s3`, `base64`, `local` |
| `config.py` | All settings, read from environment variables |
| `tests/` | Mock-mode tests (no torch, no GPU) |
| `test_input.json` | Sample job, picked up automatically by `python handler.py` |

## Verified model facts (checked 2026-12-13)

- **Pipeline:** `QwenImagePipeline`. The components are a 20B `QwenImageTransformer2DModel`,
  a `Qwen2_5_VLForConditionalGeneration` text encoder, `AutoencoderKLQwenImage` and
  `FlowMatchEulerDiscreteScheduler`. Weights are BF16, **57.7 GB** in total.
- **License:** Apache-2.0. The model is not gated, so `HF_TOKEN` is optional.
- **Official settings:** bf16, 50 steps, `true_cfg_scale=4.0`.
  The official resolutions are 1328×1328, 1664×928, 928×1664, 1472×1104, 1104×1472, 1584×1056 and 1056×1584.
- **Dependencies:** the model card says to install diffusers from git main. That instruction
  was written when diffusers was at 0.36.0.dev0. Qwen-Image has been in released versions since 0.35.0,
  and this worker pins **diffusers 0.43.0, transformers 5.27.1 and torch 2.11.0+cu128**. The pipeline's
  call signature was checked against these exact versions on CPU, without weights.
- **Negative prompt:** diffusers applies true CFG only when a negative prompt is given
  (`do_true_cfg = true_cfg_scale > 1 and has_neg_prompt`). The worker therefore defaults
  `negative_prompt` to `" "`.

## GPU sizing (estimate, not from official docs)

The model card gives no VRAM figure. The bf16 weights alone take about 58 GB (transformer about
41 GB plus text encoder about 16.6 GB). With activations, plan for about 60–65 GB.

| GPU | Setting |
|---|---|
| 80 GB (A100 80GB, H100, H100 NVL), H200, or 96 GB RTX PRO 6000 | `CPU_OFFLOAD=none` (default, fastest) |
| 48 GB (L40S, A6000) | `CPU_OFFLOAD=model`. Slower and untested; may still run out of memory at high resolutions |
| < 48 GB | Not recommended (`CPU_OFFLOAD=sequential` is very slow) |

The image uses CUDA 12.8 wheels, so in the endpoint's CUDA filter, allow **12.8 and newer**.

## Job input

```json
{
  "input": {
    "prompt": "required, non-empty string (max 4000 chars)",
    "negative_prompt": "optional, default \" \"",
    "width": 1328,
    "height": 1328,
    "num_inference_steps": 50,
    "seed": 42,
    "true_cfg_scale": 4.0
  }
}
```

- `width`/`height`: 256–2048, multiples of 16, at most `MAX_PIXELS` (default 1664²).
- `num_inference_steps`: 1–100. `seed`: 0–4294967295; if omitted, a random seed is used and returned.
- Unknown fields are rejected, so typos (for example `steps`) don't pass silently.

## Job output

Success with `STORAGE_BACKEND=s3`:

```json
{
  "image_url": "https://...",
  "bucket": "my-bucket",
  "key": "qwen-image/2026/12/13/<job-id>-ab12cd34.png",
  "content_type": "image/png",
  "size_bytes": 2873211,
  "model": "Qwen/Qwen-Image-2512",
  "mock": false,
  "parameters": {"negative_prompt": " ", "width": 1328, "height": 1328, "num_inference_steps": 50, "seed": 42, "true_cfg_scale": 4.0},
  "timings": {"generation_seconds": 31.2, "upload_seconds": 0.8}
}
```

On failure the worker returns `{"error": "..."}`. Examples are `Invalid input: ...`, `Generation failed: ...`
and `Worker failed to initialise: ...`. RunPod marks such jobs `FAILED`.

## Configuration (environment variables)

See `.env.example` for the full list. The main ones:

| Variable | Default | Notes |
|---|---|---|
| `MODEL_ID` | `Qwen/Qwen-Image-2512` | |
| `MODEL_REVISION` | (main) | Pin an HF commit for reproducibility |
| `HF_TOKEN` | — | Optional. Use a read-only token |
| `MODEL_CACHE_DIR` | `/models/hf` | On the container disk |
| `CPU_OFFLOAD` | `none` | `none` / `model` / `sequential` |
| `STORAGE_BACKEND` | `s3` | `s3` / `base64` / `local` |
| `OUTPUT_FORMAT` | `png` | `png` / `jpeg` / `webp` |
| `MOCK_MODE` | `0` | `1` = no model, returns a placeholder image |

### Storage credentials (`STORAGE_BACKEND=s3`)

Any S3-compatible service works.

| Variable | Required | AWS S3 | Cloudflare R2 |
|---|---|---|---|
| `S3_BUCKET` | yes | bucket name | bucket name |
| `S3_ACCESS_KEY_ID` | yes | IAM access key | R2 API token access key |
| `S3_SECRET_ACCESS_KEY` | yes | IAM secret | R2 API token secret |
| `S3_ENDPOINT_URL` | R2/B2/MinIO | omit | `https://<account_id>.r2.cloudflarestorage.com` |
| `S3_REGION` | AWS | e.g. `us-east-1` | `auto` |
| `S3_PUBLIC_BASE_URL` | no | CDN/public URL | R2 public bucket / custom domain |

- The credentials need only `PutObject` and `GetObject` on the bucket (or prefix).
- Without `S3_PUBLIC_BASE_URL`, the worker returns a presigned URL valid for `S3_PRESIGN_EXPIRY_SECONDS`
  (default 7 days, which is the SigV4 maximum).
- Store the keys as **RunPod Secrets** and reference them in the endpoint's environment variables.
- `STORAGE_BACKEND=base64` needs no credentials. The image comes back inline: about 2–4 MB for a 1328² PNG.
  RunPod caps results at 10 MB for `/run` and 20 MB for `/runsync`.

## Local testing (no GPU, no model download)

```bash
uv venv --python 3.11 .venv && source .venv/bin/activate   # or: python3.11 -m venv .venv
uv pip install -r requirements-dev.txt                      # or: pip install -r requirements-dev.txt

python -m pytest -q                                         # unit tests in mock mode

# Run the real handler through the RunPod SDK with test_input.json:
MOCK_MODE=1 STORAGE_BACKEND=local python handler.py
MOCK_MODE=1 STORAGE_BACKEND=base64 python handler.py --test_input '{"input": {"prompt": "a cat", "width": 512, "height": 512}}'

# Local HTTP API (use /runsync; locally /run only returns a fake job id):
MOCK_MODE=1 STORAGE_BACKEND=local python handler.py --rp_serve_api
curl -s -X POST http://localhost:8000/runsync -H 'Content-Type: application/json' \
     -d '{"input": {"prompt": "a cat", "width": 512, "height": 512}}'
```

The Docker image can also be tested in mock mode (no GPU needed):

```bash
docker run --rm -e MOCK_MODE=1 -e STORAGE_BACKEND=base64 qwen-image-worker:local-test \
  python -u /app/handler.py --test_input '{"input": {"prompt": "a cat", "width": 256, "height": 256}}'
```

## Build and push to Docker Hub

```bash
docker login                                   # Docker Hub username + access token

export DOCKERHUB_USER=<your-dockerhub-username>
export IMAGE=$DOCKERHUB_USER/qwen-image-2512-worker
export TAG=v0.1.0                              # always use an explicit version tag, not :latest

docker build --platform linux/amd64 -t $IMAGE:$TAG .
docker push $IMAGE:$TAG
```

The image is about 9–10 GB, almost all of it PyTorch and CUDA libraries. It contains no weights and no secrets.
Bump `TAG` for every change, and update the endpoint to the new tag.

## Configure the RunPod Serverless endpoint

In the console, go to Serverless → New Endpoint → Import from Docker Registry,
and enter `docker.io/<user>/qwen-image-2512-worker:v0.1.0`.

| Setting | Value | Why |
|---|---|---|
| Endpoint type | Queue | `/run` + `/status` |
| GPU | 80 GB class (H100 / A100 80GB / H200) | Full bf16 residency |
| Active (min) workers | **0** | Flex only, no idle cost |
| Max workers | 1–2 to start | Each cold worker downloads 58 GB |
| Container disk | **≥ 100 GB** | 57.7 GB of weights plus headroom |
| Initialization timeout | **raise to about 1800 s** | The default of 420 s is too short to download 58 GB and load the model |
| Execution timeout | about 600 s | One 50-step 1328² image should take well under this |
| Idle timeout | 60–300 s | Longer keeps the warm model for follow-up jobs but bills idle time |
| FlashBoot | on | Can make restarts faster |
| CUDA versions | 12.8+ | Matches the torch cu128 wheels |
| Network volume | none | |
| Environment variables | `STORAGE_BACKEND`, `S3_*` (as secrets), optional `HF_TOKEN` | |

Call it:

```bash
curl -s -X POST https://api.runpod.ai/v2/<ENDPOINT_ID>/run \
  -H "Authorization: Bearer $RUNPOD_API_KEY" -H 'Content-Type: application/json' \
  -d '{"input": {"prompt": "a watercolor fox in a misty forest", "seed": 42}}'

curl -s https://api.runpod.ai/v2/<ENDPOINT_ID>/status/<JOB_ID> \
  -H "Authorization: Bearer $RUNPOD_API_KEY"
```

### Cold-start cost warning

With min workers at 0 and no Network Volume, **every cold worker re-downloads about 58 GB
from Hugging Face**, and that time is billed. Depending on the data centre's bandwidth this can take
several minutes, and loading 58 GB into the GPU adds more. Ways to reduce it later, none required now:

- a longer idle timeout, so bursts of jobs reuse a warm worker;
- RunPod's endpoint **Model caching** option (listed in the endpoint configuration docs), which may cache
  HF models on the host without a Network Volume. Check its current terms before relying on it;
- a Network Volume, which is currently out of scope by decision.

## Known limitations

- Real GPU inference, VRAM use and timings have **not** been measured.
- `CPU_OFFLOAD=model` for 48 GB GPUs is untested.
- A worker whose startup fails stays up and returns `Worker failed to initialise: ...` for every job, rather than
  restart-looping (each restart would re-download 58 GB). Check the worker logs.
