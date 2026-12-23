"""Comprehensive Stage A/B/C wildlife vision validation benchmark.

Evaluates the actual current pipeline (`MDv6 + SpeciesNet v4.0.3b + CLIP`) across:
  - day, night_dark, ir_monochrome, thermal_style, blurry, haze_fog_rain
  - Multi-animal counting (`USER_ELEPHANTS`, `USER_IR_LIONESSES`, 4-species collage)
Records honest measured metrics directly to `docs/VALIDATION_REPORT.json`.
"""

from __future__ import annotations

import json
import time
from io import BytesIO
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np
from PIL import Image

from image.pipeline import analyze_image

ROOT = Path(__file__).resolve().parent.parent
SAMPLE_DIR = ROOT / "data" / "validation_samples"
REPORT_PATH = ROOT / "docs" / "VALIDATION_REPORT.json"

MATCH_ALIASES: Dict[str, Tuple[str, ...]] = {
    "lion": ("lion", "panthera leo"),
    "tiger": ("tiger", "panthera tigris"),
    "leopard": ("leopard", "panthera pardus"),
    "deer": ("deer", "chital", "cervidae", "sambar", "axis axis"),
    "bird": ("peafowl", "peacock", "monal", "pheasant", "bird", "aves", "heron", "kingfisher", "crow"),
    "amphibian": ("frog", "toad", "anura"),
    "elephant": ("elephant", "loxodonta", "elephas"),
    "zebra": ("zebra", "equus quagga", "equus"),
    "reptile": ("reptile", "reptilia", "monitor", "varanus", "lizard", "iguana", "snake"),
    "insect": ("insect", "insecta", "butterfly", "lepidoptera", "danaus", "beetle", "bee", "dragonfly"),
}


def _to_jpg(bgr: np.ndarray, quality: int = 90) -> bytes:
    buf = BytesIO()
    Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)).save(buf, format="JPEG", quality=quality)
    return buf.getvalue()


def _make_variants(bgr: np.ndarray) -> List[Tuple[str, bytes]]:
    rng = np.random.default_rng(7)
    arr = bgr.astype(np.float32) / 255.0

    # Night dark
    night = np.clip(np.power(np.clip(arr, 0, 1), 1.0 / 0.30) * 255.0 + rng.normal(0, 2.5, arr.shape), 0, 255).astype(np.uint8)

    # Green-tinted IR camera-trap monochrome
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    ir = np.zeros_like(bgr)
    ir[:, :, 0] = np.clip(gray.astype(np.float32) * 0.88, 0, 255).astype(np.uint8)
    ir[:, :, 1] = np.clip(gray.astype(np.float32) * 1.00, 0, 255).astype(np.uint8)
    ir[:, :, 2] = np.clip(gray.astype(np.float32) * 0.78, 0, 255).astype(np.uint8)

    # False-color thermal style
    thermal = cv2.applyColorMap(gray, cv2.COLORMAP_INFERNO)

    # Motion blur
    blur = cv2.GaussianBlur(bgr, (15, 15), 5.0)

    # Fog / rain haze (lifted dark floor + reduced contrast)
    fog = np.clip(bgr.astype(np.float32) * 0.55 + 110.0, 0, 255).astype(np.uint8)

    return [
        ("day", _to_jpg(bgr)),
        ("night_dark", _to_jpg(night)),
        ("ir_monochrome", _to_jpg(ir)),
        ("thermal_style", _to_jpg(thermal)),
        ("blurry", _to_jpg(blur)),
        ("haze_fog_rain", _to_jpg(fog)),
    ]


def _matches(truth: str, text: str) -> bool:
    t = text.lower()
    return any(a in t for a in MATCH_ALIASES.get(truth, (truth,)))


def main() -> None:
    results: List[Dict[str, object]] = []
    for p in sorted(SAMPLE_DIR.glob("*.jpg")):
        truth = p.stem.lower()
        bgr = cv2.imread(str(p))
        if bgr is None:
            continue
        for condition, raw_bytes in _make_variants(bgr):
            t0 = time.perf_counter()
            res = analyze_image(f"{truth}_{condition}.jpg", raw_bytes)
            ms = round((time.perf_counter() - t0) * 1000.0, 1)

            pred = res.detections[0].label if res.detections else (
                res.species_candidates[0].common_name if res.species_candidates else res.identification_status
            )
            correct_top1 = _matches(truth, pred)
            correct_top5 = any(_matches(truth, c.common_name + " " + (c.scientific_name or "")) for c in res.species_candidates[:5])
            det_found = res.detected_regions_count >= 1
            results.append({
                "ground_truth": truth,
                "condition": condition,
                "detected": det_found,
                "detected_count": res.detected_regions_count,
                "lighting_tags": res.lighting_condition,
                "predicted_top1": pred,
                "id_status": res.identification_status,
                "top1_correct": bool(correct_top1),
                "top5_correct": bool(correct_top5),
                "model_used": res.model_name,
                "preprocessing": res.metadata.get("inference_source", "original"),
                "inference_ms": ms,
            })
            tag = "OK" if correct_top1 else ("TOP5" if correct_top5 else "MISS")
            print(f"[{tag:4s}] {truth:10s} ({condition:13s}) det={res.detected_regions_count} -> {pred:22s} | {ms} ms")

    # Multi-animal / counting cases using real uploaded images + real composite layout
    multi_cases: List[Dict[str, object]] = []
    user_ele = Path("/home/antigravity/upload/4cb2329c-fed6-4a83-9843-5f082e8165fa/image.png")
    user_lions = Path("/home/antigravity/upload/74a4dc1a-ecac-4c66-9b5a-ea1345516a9a/image.png")
    if user_ele.exists():
        img = cv2.imread(str(user_ele))[100:530, 50:620]
        res = analyze_image("user_elephants.jpg", _to_jpg(img))
        multi_cases.append({
            "case": "User Elephants (mother + calf)",
            "expected_count": 2,
            "detected_count": res.detected_regions_count,
            "count_exact": res.detected_regions_count == 2,
            "species_counts": res.species_counts,
            "lighting": res.lighting_condition,
        })
    if user_lions.exists():
        img = cv2.imread(str(user_lions))[100:425, 55:650]
        res = analyze_image("user_ir_lionesses.jpg", _to_jpg(img))
        multi_cases.append({
            "case": "User Night-Vision IR Lionesses",
            "expected_count": 3,
            "detected_count": res.detected_regions_count,
            "count_exact": res.detected_regions_count == 3,
            "species_counts": res.species_counts,
            "lighting": res.lighting_condition,
        })
    # Composite real-sample layout: 2 elephants + 1 tiger + 3 deer (2x3 grid of cached field photos)
    ele_p, tig_p, dee_p = SAMPLE_DIR / "elephant.jpg", SAMPLE_DIR / "tiger.jpg", SAMPLE_DIR / "deer.jpg"
    if ele_p.exists() and tig_p.exists() and dee_p.exists():
        cell_w, cell_h = 320, 240
        e_img = cv2.resize(cv2.imread(str(ele_p)), (cell_w, cell_h))
        t_img = cv2.resize(cv2.imread(str(tig_p)), (cell_w, cell_h))
        d_img = cv2.resize(cv2.imread(str(dee_p)), (cell_w, cell_h))
        row1 = np.hstack([e_img, e_img, t_img])
        row2 = np.hstack([d_img, d_img, d_img])
        grid_img = np.vstack([row1, row2])
        res = analyze_image("multi_species_2ele_1tig_3deer.jpg", _to_jpg(grid_img))
        multi_cases.append({
            "case": "Composite Multi-Species Layout (2 Elephants + 1 Tiger + 3 Deer)",
            "expected_count": 6,
            "detected_count": res.detected_regions_count,
            "count_exact": res.detected_regions_count == 6,
            "species_counts": res.species_counts,
            "lighting": res.lighting_condition,
        })

    by_condition: Dict[str, Dict[str, object]] = {}
    for cond in ("day", "night_dark", "ir_monochrome", "thermal_style", "blurry", "haze_fog_rain"):
        sub = [r for r in results if r["condition"] == cond]
        if sub:
            by_condition[cond] = {
                "n": len(sub),
                "detection_recall": round(sum(1 for r in sub if r["detected"]) / len(sub), 3),
                "top1_correct": sum(1 for r in sub if r["top1_correct"]),
                "top5_correct": sum(1 for r in sub if r["top5_correct"]),
                "top1_accuracy": round(sum(1 for r in sub if r["top1_correct"]) / len(sub), 3),
                "top5_accuracy": round(sum(1 for r in sub if r["top5_correct"]) / len(sub), 3),
                "mean_inference_ms": round(sum(float(r["inference_ms"]) for r in sub) / len(sub), 1),
            }

    payload = {
        "pipeline": "MDV6-yolov10-e (megadetector_v6.onnx) + SpeciesNet-v4.0.3b + CLIP-ViT-B/32-INT8 fallback",
        "summary": {
            "total_evaluated": len(results),
            "by_condition": by_condition,
            "overall_detection_recall": round(sum(1 for r in results if r["detected"]) / max(1, len(results)), 3),
            "overall_top1_accuracy": round(sum(1 for r in results if r["top1_correct"]) / max(1, len(results)), 3),
            "overall_top5_accuracy": round(sum(1 for r in results if r["top5_correct"]) / max(1, len(results)), 3),
        },
        "multi_animal_cases": multi_cases,
        "results": results,
    }
    REPORT_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print("\n=== SUMMARY ===")
    print(json.dumps(payload["summary"], indent=2))
    print("\n=== MULTI-ANIMAL ===")
    print(json.dumps(multi_cases, indent=2))


if __name__ == "__main__":
    main()
