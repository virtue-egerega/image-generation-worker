"""Where generated images go.

- s3:     upload to any S3-compatible bucket (AWS S3, Cloudflare R2, Backblaze B2,
          MinIO, ...) and return a URL. Recommended for production.
- base64: return the encoded image inline. Fine for tests; a 1328x1328 PNG is
          ~2-4 MB of base64, and RunPod caps /run results at 10 MB.
- local:  write to LOCAL_OUTPUT_DIR. Only useful for local mock testing.
"""

from __future__ import annotations

import base64
import io
import logging
import os
import uuid
from datetime import datetime, timezone
from typing import Any

from PIL import Image

from config import Settings

logger = logging.getLogger("worker.storage")

CONTENT_TYPES = {"png": "image/png", "jpeg": "image/jpeg", "webp": "image/webp"}
PIL_FORMATS = {"png": "PNG", "jpeg": "JPEG", "webp": "WEBP"}


def encode_image(image: Image.Image, fmt: str) -> bytes:
    buffer = io.BytesIO()
    save_kwargs: dict[str, Any] = {}
    if fmt in {"jpeg", "webp"}:
        save_kwargs["quality"] = 95
    image.save(buffer, format=PIL_FORMATS[fmt], **save_kwargs)
    return buffer.getvalue()


class Storage:
    def __init__(self, settings: Settings):
        self.settings = settings
        self._s3 = None
        if settings.storage_backend == "s3":
            import boto3
            from botocore.config import Config

            self._s3 = boto3.client(
                "s3",
                endpoint_url=settings.s3_endpoint_url,
                region_name=settings.s3_region,
                aws_access_key_id=settings.s3_access_key_id,
                aws_secret_access_key=settings.s3_secret_access_key,
                config=Config(signature_version="s3v4", retries={"max_attempts": 3, "mode": "standard"}),
            )

    def save(self, image: Image.Image, job_id: str) -> dict[str, Any]:
        fmt = self.settings.output_format
        data = encode_image(image, fmt)
        backend = self.settings.storage_backend

        if backend == "base64":
            return {
                "image_base64": base64.b64encode(data).decode("ascii"),
                "content_type": CONTENT_TYPES[fmt],
                "size_bytes": len(data),
            }

        date_prefix = datetime.now(timezone.utc).strftime("%Y/%m/%d")
        filename = f"{job_id}-{uuid.uuid4().hex[:8]}.{fmt}"

        if backend == "local":
            directory = os.path.join(self.settings.local_output_dir, date_prefix)
            os.makedirs(directory, exist_ok=True)
            path = os.path.abspath(os.path.join(directory, filename))
            with open(path, "wb") as f:
                f.write(data)
            return {"image_path": path, "content_type": CONTENT_TYPES[fmt], "size_bytes": len(data)}

        key = f"{self.settings.s3_prefix}{date_prefix}/{filename}"
        self._s3.put_object(
            Bucket=self.settings.s3_bucket,
            Key=key,
            Body=data,
            ContentType=CONTENT_TYPES[fmt],
        )
        if self.settings.s3_public_base_url:
            url = f"{self.settings.s3_public_base_url.rstrip('/')}/{key}"
        else:
            url = self._s3.generate_presigned_url(
                "get_object",
                Params={"Bucket": self.settings.s3_bucket, "Key": key},
                ExpiresIn=self.settings.s3_presign_expiry_seconds,
            )
        logger.info("Uploaded %d bytes to s3://%s/%s", len(data), self.settings.s3_bucket, key)
        return {
            "image_url": url,
            "bucket": self.settings.s3_bucket,
            "key": key,
            "content_type": CONTENT_TYPES[fmt],
            "size_bytes": len(data),
        }
