"""Optional BirdNET integration boundary.

Clearly reports capability status without installing heavy TensorFlow/PyTorch
dependencies or fabricating bird species predictions.
"""

from __future__ import annotations

from typing import Dict


def get_birdnet_status() -> Dict[str, object]:
    try:
        import birdnetlib  # type: ignore # noqa: F401

        return {
            "available": True,
            "backend": "birdnetlib",
            "message": "BirdNET library detected.",
        }
    except Exception:
        return {
            "available": False,
            "backend": None,
            "message": (
                "BirdNET is not installed in this lightweight CPU environment. "
                "Bird calls will be analyzed as tonal acoustic events (UNKNOWN species) "
                "until BirdNET is explicitly installed."
            ),
        }
