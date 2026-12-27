from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from typing import Any

DEFAULT_AUDIT_PATH = Path(__file__).resolve().parent.parent / "logs" / "inference_audit.jsonl"


def sha256_bytes(data: bytes | None) -> str | None:
    if not data:
        return None
    return hashlib.sha256(data).hexdigest()


def append_inference_audit(
    *,
    modality: str,
    model_id: str,
    label: str | None,
    confidence: float | None,
    input_bytes: bytes | None = None,
    params: dict[str, Any] | None = None,
    warnings: list[str] | None = None,
    audit_path: Path = DEFAULT_AUDIT_PATH,
) -> dict[str, Any]:
    audit_path.parent.mkdir(parents=True, exist_ok=True)
    record = {
        "ts_utc": datetime.now(timezone.utc).isoformat(),
        "modality": modality,
        "model_id": model_id,
        "input_sha256": sha256_bytes(input_bytes),
        "input_bytes_len": len(input_bytes) if input_bytes else 0,
        "params": params or {},
        "label": label,
        "confidence": confidence,
        "warnings": warnings or [],
    }
    with audit_path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")
    return record
