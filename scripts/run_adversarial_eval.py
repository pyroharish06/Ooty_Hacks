"""Repeatable adversarial evaluation harness for WILD EXPLORER AI.

Records for every stress-test case:
  - input_id, category, expected_behavior, actual_output, model_version,
    processing_ms, error, passed, uncertainty_note

Writes results to `docs/ADVERSARIAL_EVAL_REPORT.json`. Zero hardcoded predictions.
"""

from __future__ import annotations

import json
import time
from io import BytesIO
from pathlib import Path
from typing import Any, Callable, Dict, List

import cv2
import numpy as np
import soundfile as sf
from PIL import Image, PngImagePlugin

from adaption.client import AdaptionClient
from adaption.research_intelligence import run_research_workflow
from audio.sound_detection import analyze_audio
from core.contracts import (
    AnimalDetection,
    AudioAnalysisResult,
    BoundingBox,
    EvidenceMatchStatus,
    IdentificationStatus,
    ImageAnalysisResult,
    SoundEvent,
)
from core.evidence_matching import compare_photo_and_audio_evidence
from image.pipeline import analyze_image

ROOT = Path(__file__).resolve().parent.parent
OUT_PATH = ROOT / "docs" / "ADVERSARIAL_EVAL_REPORT.json"


def _jpg(arr: np.ndarray) -> bytes:
    buf = BytesIO()
    Image.fromarray(cv2.cvtColor(arr, cv2.COLOR_BGR2RGB)).save(buf, format="JPEG", quality=85)
    return buf.getvalue()


def _wav(y: np.ndarray, sr: int = 16000) -> bytes:
    buf = BytesIO()
    sf.write(buf, y, sr, format="WAV")
    return buf.getvalue()


def _run_case(
    input_id: str,
    category: str,
    expected: str,
    fn: Callable[[], Dict[str, Any]],
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    try:
        out = fn()
        ms = round((time.perf_counter() - t0) * 1000.0, 1)
        return {
            "input_id": input_id,
            "category": category,
            "expected_behavior": expected,
            "actual_output": out.get("actual"),
            "model_version": out.get("model", "n/a"),
            "processing_ms": ms,
            "error": out.get("error"),
            "uncertainty_note": out.get("uncertainty", ""),
            "passed": bool(out.get("passed", False)),
        }
    except Exception as exc:
        ms = round((time.perf_counter() - t0) * 1000.0, 1)
        return {
            "input_id": input_id,
            "category": category,
            "expected_behavior": expected,
            "actual_output": f"UNCAUGHT_EXCEPTION: {type(exc).__name__}",
            "model_version": "n/a",
            "processing_ms": ms,
            "error": str(exc),
            "uncertainty_note": "",
            "passed": False,
        }


def main() -> None:
    cases: List[Dict[str, Any]] = []

    # 1. Ordinary real wildlife image (held-out Wikimedia sample)
    lion_path = ROOT / "data" / "validation_samples" / "lion.jpg"
    if lion_path.exists():
        def _c_lion():
            r = analyze_image("lion.jpg", lion_path.read_bytes())
            ok = r.detected_regions_count >= 1 and "LION" in r.identification_status.upper()
            return {"actual": f"det={r.detected_regions_count}, status={r.identification_status}", "model": r.model_name, "error": "; ".join(r.errors) or None, "passed": ok, "uncertainty": r.uncertainty_explanation[:140]}
        cases.append(_run_case("ADV-01", "ordinary_wildlife", "Detect >=1 region and identify Lion", _c_lion))

    # 2. Pitch-black image
    def _c_black():
        r = analyze_image("black.jpg", _jpg(np.zeros((320, 480, 3), dtype=np.uint8)))
        ok = r.detected_regions_count == 0 and "extremely_dark" in r.lighting_condition
        return {"actual": f"det={r.detected_regions_count}, lighting={r.lighting_condition}", "model": r.model_name, "error": None, "passed": ok, "uncertainty": r.uncertainty_explanation[:140]}
    cases.append(_run_case("ADV-02", "extremely_dark", "Abstain with 0 detections and extremely_dark tag", _c_black))

    # 3. Cartoon rejection
    def _c_cartoon():
        c = np.zeros((320, 320, 3), dtype=np.uint8)
        c[:, :160] = (0, 220, 255)
        c[:, 160:] = (255, 60, 20)
        c[80:240, 80:240] = (20, 20, 250)
        r = analyze_image("cartoon.jpg", _jpg(c))
        ok = r.model_status == "REJECTED_CARTOON" and r.detected_regions_count == 0
        return {"actual": r.identification_status, "model": r.model_name, "error": "; ".join(r.errors) or None, "passed": ok, "uncertainty": "Rejected before Stage A/B detection"}
    cases.append(_run_case("ADV-03", "cartoon_rejection", "Reject CARTOON_OR_ILLUSTRATION before detection", _c_cartoon))

    # 4. AI-generated metadata marker
    def _c_ai_meta():
        img = Image.new("RGB", (256, 256), (120, 140, 100))
        meta = PngImagePlugin.PngInfo()
        meta.add_text("Software", "Stable Diffusion")
        buf = BytesIO()
        img.save(buf, format="PNG", pnginfo=meta)
        r = analyze_image("ai_marked.png", buf.getvalue())
        ok = r.authenticity is not None and r.authenticity.status == "AI_GENERATED_POSSIBLE" and not r.authenticity.should_count_as_verified_observation
        return {"actual": r.authenticity.status if r.authenticity else "none", "model": r.model_name, "error": None, "passed": ok, "uncertainty": "Flagged non-verified"}
    cases.append(_run_case("ADV-04", "ai_generated_flag", "Flag AI_GENERATED_POSSIBLE and exclude from verified counts", _c_ai_meta))

    # 5. Edited photo metadata
    def _c_edited():
        img = Image.fromarray(np.random.default_rng(1).integers(0, 255, (256, 256, 3), dtype=np.uint8))
        meta = PngImagePlugin.PngInfo()
        meta.add_text("Software", "Adobe Photoshop")
        buf = BytesIO()
        img.save(buf, format="PNG", pnginfo=meta)
        r = analyze_image("edited.png", buf.getvalue())
        ok = r.authenticity is not None and r.authenticity.status == "HEAVILY_MANIPULATED_POSSIBLE"
        return {"actual": r.authenticity.status if r.authenticity else "none", "model": r.model_name, "error": None, "passed": ok, "uncertainty": "Manual review recommended"}
    cases.append(_run_case("ADV-05", "edited_photo_flag", "Flag HEAVILY_MANIPULATED_POSSIBLE", _c_edited))

    # 6. Corrupted JPEG bytes
    def _c_corrupt_img():
        r = analyze_image("corrupt.jpg", b"not_a_jpeg")
        ok = r.model_status == "INVALID_IMAGE" and len(r.errors) >= 1
        return {"actual": r.identification_status, "model": r.model_name, "error": "; ".join(r.errors), "passed": ok, "uncertainty": "Graceful structured error"}
    cases.append(_run_case("ADV-06", "corrupted_image", "Return structured INVALID_IMAGE without crash", _c_corrupt_img))

    # 7. Corrupted WAV bytes
    def _c_corrupt_aud():
        r = analyze_audio("corrupt.wav", b"RIFF0000WAVEbroken")
        ok = r.model_status == "UNAVAILABLE" and len(r.errors) >= 1
        return {"actual": r.model_status, "model": r.model_name, "error": "; ".join(r.errors), "passed": ok, "uncertainty": "Graceful structured error"}
    cases.append(_run_case("ADV-07", "corrupted_audio", "Return structured error without crash", _c_corrupt_aud))

    # 8. Mixed tone + heavy noise audio
    def _c_noisy_aud():
        sr = 16000
        t = np.linspace(0, 2.0, sr * 2, endpoint=False)
        rng = np.random.default_rng(7)
        mix = (0.25 * np.sin(2 * np.pi * 2200 * t) + 0.35 * rng.standard_normal(len(t))).astype(np.float32)
        r = analyze_audio("noisy_mix.wav", _wav(mix, sr))
        ok = len(r.errors) == 0 and r.model_status == "READY"
        return {"actual": f"status={r.identification_status}, events={len(r.sound_events)}", "model": r.model_name, "error": None, "passed": ok, "uncertainty": r.uncertainty_explanation[:140]}
    cases.append(_run_case("ADV-08", "noisy_audio", "Decode, run YAMNet ONNX, keep honest status", _c_noisy_aud))

    # 9. Photo/audio mismatch (Elephant photo + Bird audio)
    def _c_mismatch():
        p = ImageAnalysisResult("IMG-X", "ele.jpg", "a", "2026-12-23T00:00:00+00:00", "MDv6+SN", "READY", "Apache-2.0", 1, detections=[AnimalDetection(1, 0, "African Elephant", 0.96, BoundingBox(0, 0, 100, 100))])
        a = AudioAnalysisResult("AUD-X", "bird.wav", "b", "2026-12-23T00:00:00+00:00", 2.0, 16000, 1, "yamnet.onnx", "READY", IdentificationStatus.UNKNOWN.value, sound_events=[SoundEvent("Bird call [bird:general_bird]", "biological", 0.0, 1.5, 0.7, "yamnet.onnx")])
        comp = compare_photo_and_audio_evidence(p, a)
        ok = comp.status == EvidenceMatchStatus.POSSIBLE_NEARBY_ANIMAL.value and "not fake" in comp.explanation.lower()
        return {"actual": comp.status, "model": "evidence_matching", "error": None, "passed": ok, "uncertainty": comp.explanation[:140]}
    cases.append(_run_case("ADV-09", "photo_audio_mismatch", "Return POSSIBLE NEARBY ANIMAL (not fake)", _c_mismatch))

    # 10. Adaption API unreachable fallback
    def _c_api_fail():
        cli = AdaptionClient(api_key="bad-key", base_url="http://127.0.0.1:9", timeout_sec=1)
        out = run_research_workflow("EVIDENCE VERIFIER", {"photo_analysis": {"file_name": "x.jpg"}}, client=cli)
        ok = out["status"] == "API_ERROR_FALLBACK" and out["credits_consumed"] == 0
        return {"actual": out["status"], "model": "adaption_responses_fallback", "error": out["error"], "passed": ok, "uncertainty": "Zero-credit offline fallback"}
    cases.append(_run_case("ADV-10", "api_failure", "Fall back gracefully with 0 credits consumed", _c_api_fail))

    passed = sum(1 for c in cases if c["passed"])
    report = {
        "summary": {
            "total_cases": len(cases),
            "passed": passed,
            "failed": len(cases) - passed,
            "pass_rate": round(passed / max(1, len(cases)), 3),
        },
        "cases": cases,
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    for c in cases:
        tag = "PASS" if c["passed"] else "FAIL"
        print(f"[{tag}] {c['input_id']} {c['category']:22s} -> {c['actual_output']} ({c['processing_ms']} ms)")
    print(f"\nSUMMARY: {passed}/{len(cases)} passed -> {OUT_PATH}")


if __name__ == "__main__":
    main()
