"""Input validation, safe file storage, and hashing utilities."""

from __future__ import annotations

import hashlib
import re
import uuid
from pathlib import Path
from typing import Tuple

from config.settings import settings


def compute_sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def generate_observation_id(prefix: str = "OBS") -> str:
    return f"{prefix}-{uuid.uuid4().hex[:10].upper()}"


def sanitize_filename(name: str) -> str:
    base = Path(name).name
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", base).strip("._")
    return cleaned[:100] or "upload.bin"


def validate_upload(
    file_name: str,
    file_bytes: bytes,
    allowed_extensions: Tuple[str, ...],
    max_mb: int | None = None,
) -> Tuple[bool, str]:
    if not file_name:
        return False, "Missing file name."
    if not file_bytes:
        return False, "Uploaded file is empty."
    ext = Path(file_name).suffix.lower()
    if ext not in allowed_extensions:
        return False, f"Unsupported format '{ext}'. Supported: {', '.join(allowed_extensions)}"
    limit_mb = max_mb if max_mb is not None else settings.max_upload_mb
    if len(file_bytes) > limit_mb * 1024 * 1024:
        return False, f"File exceeds maximum allowed size of {limit_mb} MB."
    return True, "OK"


def save_upload_bytes(file_name: str, file_bytes: bytes, subdir: str = "misc") -> Path:
    settings.ensure_directories()
    target_dir = settings.uploads_dir / subdir
    target_dir.mkdir(parents=True, exist_ok=True)
    digest = compute_sha256(file_bytes)[:12]
    safe_name = sanitize_filename(file_name)
    out_path = target_dir / f"{digest}_{safe_name}"
    if not out_path.exists():
        out_path.write_bytes(file_bytes)
    return out_path
