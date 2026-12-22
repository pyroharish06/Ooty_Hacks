"""Metadata synchronization checks for photo + audio pairs."""

from __future__ import annotations

from datetime import datetime
from typing import Dict, Optional, Tuple


def _parse_iso(ts: Optional[str]) -> Optional[datetime]:
    if not ts:
        return None
    try:
        return datetime.fromisoformat(ts.replace("Z", "+00:00"))
    except Exception:
        return None


def check_temporal_alignment(
    photo_ts: Optional[str],
    audio_ts: Optional[str],
    tolerance_seconds: float = 120.0,
) -> Tuple[Optional[bool], str]:
    """Compare capture timestamps only when both are explicitly supplied."""
    p = _parse_iso(photo_ts)
    a = _parse_iso(audio_ts)
    if p is None or a is None:
        return None, "Timestamp metadata missing for one or both files; temporal alignment not evaluated."
    diff = abs((p - a).total_seconds())
    if diff <= tolerance_seconds:
        return True, f"Timestamps are within {diff:.0f}s (tolerance {tolerance_seconds:.0f}s)."
    return False, f"Timestamps differ by {diff:.0f}s (exceeds tolerance {tolerance_seconds:.0f}s)."


def summarize_shared_metadata(metadata: Optional[Dict[str, object]]) -> Dict[str, object]:
    if not metadata:
        return {}
    return {k: v for k, v in metadata.items() if v not in (None, "", "Unknown")}
