"""Reproducible wildlife validation benchmark for WILD EXPLORER AI.

Downloads a small set of real public Wikimedia Commons wildlife photos (only if
missing), evaluates daytime, dark/night, and IR/monochrome variants through the
real ONNX Runtime CPU pipeline, and records honest ground-truth metrics:
  - ground_truth, predicted_label, status, correct, model_used, raw_score,
    preprocessing, inference_ms

Does NOT invent images, labels, or success rates.
"""

from __future__ import annotations

import json
import time
from io import BytesIO
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np
import requests
from PIL import Image

from image.pipeline import analyze_image

ROOT = Path(__file__).resolve().parent.parent
SAMPLE_DIR = ROOT / "data" / "validation_samples"
REPORT_PATH = ROOT / "docs" / "VALIDATION_REPORT.json"

# Public Wikimedia Commons file titles queried via the MediaWiki API (CC/Public Domain)
WIKI_QUERIES: List[Tuple[str, str]] = [
    ("tiger", "Bengal tiger"),
    ("lion", "Panthera leo"),
    ("leopard", "Panthera pardus"),
    ("elephant", "African bush elephant"),
    ("deer", "Chital deer"),
    ("bird", "Indian peafowl"),
    ("reptile", "Nile crocodile"),
    ("amphibian", "Red-eyed tree frog"),
    ("insect", "Monarch butterfly"),
]

MATCH_ALIASES: Dict[str, Tuple[str, ...]] = {
    "tiger": ("tiger",),
    "lion": ("lion", "lioness"),
    "leopard": ("leopard", "jaguar", "cheetah"),
    "elephant": ("elephant",),
    "deer": ("deer", "chital", "sambar", "antelope", "gazelle"),
    "bird": ("peacock", "bird", "eagle", "hawk", "owl", "flamingo", "parrot", "heron", "kingfisher", "hornbill"),
    "reptile": ("crocodile", "alligator", "snake", "lizard", "turtle", "tortoise", "chameleon"),
    "amphibian": ("frog", "toad"),
    "insect": ("butterfly", "beetle", "dragonfly", "bee", "praying mantis"),
}


def _fetch_commons_image(query: str, out_path: Path) -> bool:
    if out_path.exists() and out_path.stat().st_size > 5_000:
        return True
    try:
        headers = {"User-Agent": "WildExplorerAI-OotyHacks/1.0 (educational benchmark)"}
        r = requests.get(
            "https://commons.wikimedia.org/w/api.php",
            params={
                "action": "query",
                "generator": "search",
                "gsrsearch": f"filetype:bitmap {query}",
                "gsrnamespace": 6,
                "gsrlimit": 5,
                "prop": "imageinfo",
                "iiprop": "url|mime|size",
                "iiurlwidth": 640,
                "format": "json",
            },
            headers=headers,
            timeout=15,
        )
        r.raise_for_status()
        pages = r.json().get("query", {}).get("pages", {})
        for page in pages.values():
            infos = page.get("imageinfo") or []
            if not infos:
                continue
            info = infos[0]
            mime = info.get("mime", "")
            if mime not in ("image/jpeg", "image/png"):
                continue
            url = info.get("thumburl") or info.get("url")
            if not url:
                continue
            img_resp = requests.get(url, headers=headers, timeout=20)
            if img_resp.status_code == 429:
                time.sleep(4.0)
                img_resp = requests.get(url, headers=headers, timeout=20)
            if img_resp.status_code == 200 and len(img_resp.content) > 5_000:
                out_path.write_bytes(img_resp.content)
                time.sleep(1.8)
                return True
            time.sleep(1.0)
    except Exception as exc:
        print(f"  [SKIP] {query}: {exc}")
    return False


def _make_night_variant(bgr: np.ndarray) -> bytes:
    """Create a realistic darkened low-light test variant (gamma 0.30 + light noise)."""
    arr = bgr.astype(np.float32) / 255.0
    dark = np.power(np.clip(arr, 0.0, 1.0), 1.0 / 0.30) * 255.0
    rng = np.random.default_rng(7)
    dark = np.clip(dark + rng.normal(0, 2.5, dark.shape), 0, 255).astype(np.uint8)
    buf = BytesIO()
    Image.fromarray(cv2.cvtColor(dark, cv2.COLOR_BGR2RGB)).save(buf, format="JPEG", quality=88)
    return buf.getvalue()


def _make_ir_variant(bgr: np.ndarray) -> bytes:
    """Create a monochrome IR camera-trap test variant."""
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    ir = np.zeros_like(bgr)
    ir[:, :, 0] = np.clip(gray.astype(np.float32) * 0.88, 0, 255).astype(np.uint8)
    ir[:, :, 1] = np.clip(gray.astype(np.float32) * 1.00, 0, 255).astype(np.uint8)
    ir[:, :, 2] = np.clip(gray.astype(np.float32) * 0.78, 0, 255).astype(np.uint8)
    buf = BytesIO()
    Image.fromarray(cv2.cvtColor(ir, cv2.COLOR_BGR2RGB)).save(buf, format="JPEG", quality=88)
    return buf.getvalue()


def _matches_truth(truth: str, pred_text: str) -> bool:
    p = pred_text.lower()
    return any(alias in p for alias in MATCH_ALIASES.get(truth, (truth,)))


def main() -> None:
    SAMPLE_DIR.mkdir(parents=True, exist_ok=True)
    results: List[Dict[str, object]] = []

    for label, query in WIKI_QUERIES:
        img_path = SAMPLE_DIR / f"{label}.jpg"
        ok = _fetch_commons_image(query, img_path)
        if not ok:
            print(f"[UNAVAILABLE] {label}")
            continue

        day_bytes = img_path.read_bytes()
        bgr = cv2.imdecode(np.frombuffer(day_bytes, np.uint8), cv2.IMREAD_COLOR)
        if bgr is None:
            continue

        variants = [
            ("day", day_bytes),
            ("night_dark", _make_night_variant(bgr)),
            ("ir_monochrome", _make_ir_variant(bgr)),
        ]
        for condition, raw_bytes in variants:
            t0 = time.perf_counter()
            res = analyze_image(f"{label}_{condition}.jpg", raw_bytes)
            elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)

            clip_cands = [c for c in res.species_candidates if c.score_type == "clip_cosine_similarity"]
            pred_label = clip_cands[0].common_name if clip_cands else res.identification_status
            raw_score = clip_cands[0].raw_score if clip_cands else None
            is_top1_correct = _matches_truth(label, pred_label)
            is_top5_correct = any(_matches_truth(label, c.common_name) for c in clip_cands[:5])

            row = {
                "ground_truth": label,
                "condition": condition,
                "predicted_top1": pred_label,
                "id_status": res.identification_status,
                "top1_correct": bool(is_top1_correct),
                "top5_correct": bool(is_top5_correct),
                "regions_detected": res.detected_regions_count,
                "model_used": f"{res.model_name} + clip_vision_int8.onnx",
                "raw_clip_score": raw_score,
                "preprocessing": res.metadata.get("inference_source", "original"),
                "inference_ms": elapsed_ms,
            }
            results.append(row)
            mark = "OK" if is_top1_correct else ("TOP5" if is_top5_correct else "MISS")
            print(f"[{mark:4s}] {label:10s} ({condition:13s}) -> {pred_label:24s} | status={res.identification_status} | {elapsed_ms} ms")

    summary: Dict[str, object] = {"total_evaluated": len(results), "by_condition": {}}
    for cond in ("day", "night_dark", "ir_monochrome"):
        sub = [r for r in results if r["condition"] == cond]
        if sub:
            summary["by_condition"][cond] = {
                "n": len(sub),
                "top1_correct": sum(1 for r in sub if r["top1_correct"]),
                "top5_correct": sum(1 for r in sub if r["top5_correct"]),
                "top1_accuracy": round(sum(1 for r in sub if r["top1_correct"]) / len(sub), 3),
                "top5_accuracy": round(sum(1 for r in sub if r["top5_correct"]) / len(sub), 3),
                "mean_inference_ms": round(sum(float(r["inference_ms"]) for r in sub) / len(sub), 1),
            }

    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(json.dumps({"summary": summary, "results": results}, indent=2), encoding="utf-8")
    print("\n=== SUMMARY ===")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
