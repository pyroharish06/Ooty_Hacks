"""Build precomputed multi-prompt CLIP text embeddings for the Media Authenticity Gate.

Categories (all 9 required by WILD EXPLORER AI):
  - REAL_PHOTOGRAPH
  - CARTOON
  - ANIME
  - DIGITAL_ILLUSTRATION
  - DIGITAL_PAINTING
  - 3D_ANIMATION
  - AI_GENERATED_POSSIBLE
  - HEAVILY_MANIPULATED_POSSIBLE
  - UNCERTAIN

Note: Output is saved as a tiny (~45 KB) `data/authenticity_clip_catalog.npz` file so
runtime needs only the already-cached `models/clip_vision_int8.onnx` — no PyTorch,
no text encoder, no tokenizers required during inference.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

AUTH_PROMPTS: Dict[str, List[str]] = {
    "REAL_PHOTOGRAPH": [
        "a real wildlife photograph taken with a camera in nature",
        "an authentic DSLR photograph of a wild animal outdoors",
        "a genuine camera trap photo of a real animal in the forest",
        "a natural candid wildlife photograph with realistic fur and lighting",
        "a real night vision infrared wildlife camera trap photograph",
        "a grainy low-light photograph of a real animal in the wild",
    ],
    "CARTOON": [
        "a cartoon drawing of an animal",
        "a colorful flat cartoon character with black outlines",
        "a cute kids cartoon illustration of an animal",
        "a vector clip art cartoon animal",
        "a comic book style drawing of an animal",
    ],
    "ANIME": [
        "an anime drawing of an animal",
        "japanese anime style illustration of a creature",
        "manga style hand-drawn animal artwork",
        "cel-shaded anime character art",
    ],
    "DIGITAL_ILLUSTRATION": [
        "a digital illustration of an animal",
        "a children's book illustration of an animal",
        "a stylized vector illustration graphic of wildlife",
        "flat design digital artwork of an animal",
        "a hand-drawn colored pencil or ink illustration of an animal",
    ],
    "DIGITAL_PAINTING": [
        "a digital painting of an animal with visible brush strokes",
        "fantasy concept art painting of a wild animal",
        "an oil painting or watercolor painting of wildlife",
        "artistic painterly rendering of an animal",
    ],
    "3D_ANIMATION": [
        "a 3D animated movie character animal render",
        "a Pixar or Disney style 3D animated animal",
        "a CGI video game 3D model render of an animal",
        "a stylized plastic toy-like 3D rendered creature",
    ],
    "AI_GENERATED_POSSIBLE": [
        "an AI generated hyperrealistic image with overly smooth glowing fur",
        "a synthetic Midjourney style fantasy wildlife render",
        "an artificially glowing dramatic AI art portrait of an animal",
    ],
    "HEAVILY_MANIPULATED_POSSIBLE": [
        "a heavily photoshopped composite image of an animal",
        "a surreal digitally manipulated collage with unnatural colors",
    ],
    "UNCERTAIN": [
        "an ambiguous blurry abstract texture image",
    ],
}

ILLUSTRATION_CATEGORIES = {
    "CARTOON",
    "ANIME",
    "DIGITAL_ILLUSTRATION",
    "DIGITAL_PAINTING",
    "3D_ANIMATION",
}


def _pad77(ids: List[int]) -> List[int]:
    return (ids[:77] + [49407] * 77)[:77]


def main(text_model_path: Path, tokenizer_path: Path) -> None:
    root = Path(__file__).resolve().parent.parent
    out_path = root / "data" / "authenticity_clip_catalog.npz"

    tok = Tokenizer.from_file(str(tokenizer_path)).compile()
    sess = ort.InferenceSession(str(text_model_path), providers=["CPUExecutionProvider"])

    labels: List[str] = []
    embs: List[np.ndarray] = []
    for cat, prompts in AUTH_PROMPTS.items():
        ids = np.array([_pad77(tok.encode(p).ids) for p in prompts], dtype=np.int64)
        out = sess.run(["text_embeds"], {"input_ids": ids})[0]
        out = out / (np.linalg.norm(out, axis=-1, keepdims=True) + 1e-8)
        avg = out.mean(axis=0)
        avg = avg / (np.linalg.norm(avg) + 1e-8)
        labels.append(cat)
        embs.append(avg.astype(np.float32))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_path,
        embeddings=np.stack(embs, axis=0),
        labels=np.array(labels),
    )
    print(f"Saved {len(labels)} authenticity category embeddings to {out_path} ({out_path.stat().st_size // 1024} KB)")


if __name__ == "__main__":
    import sys

    t_path = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("/tmp/clip_text_int8.onnx")
    tok_path = Path(sys.argv[2]) if len(sys.argv) > 2 else Path("/tmp/clip_tokenizer.json")
    main(t_path, tok_path)
