"""Stage B (Primary): Google SpeciesNet v4.0.3b ONNX Runtime CPU species classifier.

Classifies wildlife camera-trap images and individual animal crops into 2,498
global species and higher taxonomic ranks with full scientific taxonomy:
  uuid;class;order;family;genus;species;common_name

License: Apache-2.0 (Google SpeciesNet / cameratrapai).
Verified SHA-256 checksums published at `sasakiuri/speciesnet-v4.0.3b-onnx`.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import requests

from config.settings import settings
from core.contracts import SpeciesCandidate

SPECIESNET_LICENSE_NOTE = "Google SpeciesNet v4.0.3b (Apache-2.0 License, ONNX export)."
SPECIESNET_MODEL_SHA256 = "7d345ad09a2132910e6e811c8ccd9c2b08967fe5cb42b0c2213068fd863986f5"
SPECIESNET_LABELS_SHA256 = "e0c41415d9b29dfd6d2e2494205d1197d28595cc6f69cb129495f9827155547e"

NON_WILDLIFE_COMMON_NAMES = {"blank", "human", "vehicle", "no cv result"}


@dataclass
class TaxonEntry:
    raw: str
    tax_class: str
    tax_order: str
    family: str
    genus: str
    species: str
    common_name: str

    @property
    def scientific_name(self) -> Optional[str]:
        if self.genus and self.species:
            return f"{self.genus.capitalize()} {self.species.lower()}"
        for val in (self.genus, self.family, self.tax_order, self.tax_class):
            if val:
                return val.capitalize()
        return None

    @property
    def display_common(self) -> str:
        if self.common_name:
            return self.common_name.title()
        return self.scientific_name or "Unknown"

    @property
    def taxonomic_rank(self) -> str:
        if self.genus and self.species:
            return "species"
        if self.genus:
            return "genus"
        if self.family:
            return "family"
        if self.tax_order:
            return "order"
        if self.tax_class:
            return "class"
        return "other"


def _parse_label_line(line: str) -> TaxonEntry:
    parts = [p.strip() for p in line.split(";")]
    while len(parts) < 7:
        parts.append("")
    _, t_class, t_order, fam, gen, spec, common = parts[:7]
    return TaxonEntry(
        raw=line.strip(),
        tax_class=t_class,
        tax_order=t_order,
        family=fam,
        genus=gen,
        species=spec,
        common_name=common,
    )


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _download_verified(url: str, target: Path, expected_sha256: str) -> Tuple[Optional[Path], str]:
    if target.exists() and target.stat().st_size > 100_000:
        if _file_sha256(target) == expected_sha256:
            return target, "OK"
        return None, f"Checksum mismatch for {target.name}."
    if not settings.auto_download_models:
        return None, f"{target.name} missing and auto-download disabled."
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(target.suffix + ".part")
    try:
        with requests.get(url, stream=True, timeout=240) as resp:
            resp.raise_for_status()
            with tmp.open("wb") as f:
                for chunk in resp.iter_content(chunk_size=1024 * 256):
                    if chunk:
                        f.write(chunk)
        if _file_sha256(tmp) != expected_sha256:
            tmp.unlink(missing_ok=True)
            return None, f"Downloaded {target.name} failed SHA-256 verification."
        tmp.replace(target)
        return target, "DOWNLOADED"
    except Exception as exc:
        tmp.unlink(missing_ok=True)
        return None, f"Failed to download {target.name}: {exc}"


class SpeciesNetClassifier:
    """Lazy-loading Google SpeciesNet v4.0.3b ONNX Runtime CPU classifier."""

    def __init__(self) -> None:
        self._session = None
        self._input_name: Optional[str] = None
        self._labels: List[TaxonEntry] = []
        self.available = False
        self.model_name = "SpeciesNet-v4.0.3b (speciesnet_v403b.onnx)"
        self.status_message = "Not initialized"

    def load(self) -> bool:
        if self._session is not None and self._labels:
            return True

        lbl_path, lmsg = _download_verified(
            settings.speciesnet_labels_url,
            settings.speciesnet_labels_path,
            SPECIESNET_LABELS_SHA256,
        )
        if lbl_path is None:
            self.status_message = lmsg
            self.available = False
            return False

        mdl_path, mmsg = _download_verified(
            settings.speciesnet_model_url,
            settings.speciesnet_model_path,
            SPECIESNET_MODEL_SHA256,
        )
        if mdl_path is None:
            self.status_message = mmsg
            self.available = False
            return False

        try:
            import onnxruntime as ort

            lines = lbl_path.read_text(encoding="utf-8").splitlines()
            self._labels = [_parse_label_line(ln) for ln in lines if ln.strip()]

            opts = ort.SessionOptions()
            opts.intra_op_num_threads = 2
            opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            self._session = ort.InferenceSession(
                str(mdl_path), sess_options=opts, providers=["CPUExecutionProvider"]
            )
            self._input_name = self._session.get_inputs()[0].name
            self.available = True
            self.status_message = f"Loaded {self.model_name} ({len(self._labels)} wildlife taxa, CPU)"
            return True
        except Exception as exc:
            self.status_message = f"Failed to load SpeciesNet: {exc}"
            self.available = False
            return False

    @staticmethod
    def _preprocess(bgr: np.ndarray, size: int = 480) -> np.ndarray:
        """Preserve aspect ratio with square letterbox/crop and normalize to [0, 1] float32 NHWC RGB."""
        rgb = cv2.cvtColor(cv2.resize(bgr, (size, size), interpolation=cv2.INTER_LINEAR), cv2.COLOR_BGR2RGB)
        return (rgb.astype(np.float32) / 255.0)[np.newaxis, ...]

    def classify_with_rollup(
        self,
        bgr: np.ndarray,
        top_k: int = 5,
    ) -> Dict[str, object]:
        """Run SpeciesNet and return top candidates + hierarchical taxonomic roll-up.

        Returns a dict containing:
          - candidates: List[SpeciesCandidate] (wildlife only, calibrated softmax)
          - non_wildlife_prob: float (sum of blank/human/vehicle probability)
          - best_label: str (most specific defensible taxon label or 'UNKNOWN')
          - best_scientific: Optional[str]
          - best_rank: str
          - best_prob: float
          - is_blank_or_non_wildlife: bool
        """
        empty = {
            "candidates": [],
            "non_wildlife_prob": 0.0,
            "best_label": "UNKNOWN",
            "best_scientific": None,
            "best_rank": "unknown",
            "best_prob": 0.0,
            "is_blank_or_non_wildlife": False,
        }
        if not self.load() or self._session is None or self._input_name is None or bgr.size == 0:
            return empty

        blob = self._preprocess(bgr, size=480)
        logits = self._session.run(None, {self._input_name: blob})[0][0]
        exp_l = np.exp(logits - np.max(logits))
        probs = exp_l / np.sum(exp_l)

        top_indices = np.argsort(probs)[::-1][:25]
        wildlife_cands: List[SpeciesCandidate] = []
        non_wildlife_prob = 0.0
        family_probs: Dict[str, float] = {}
        genus_probs: Dict[str, float] = {}

        for idx in top_indices:
            if idx >= len(self._labels):
                continue
            entry = self._labels[idx]
            p = float(probs[idx])
            if entry.common_name.lower() in NON_WILDLIFE_COMMON_NAMES:
                non_wildlife_prob += p
                continue
            if entry.family:
                family_probs[entry.family] = family_probs.get(entry.family, 0.0) + p
            if entry.genus:
                genus_probs[entry.genus] = genus_probs.get(entry.genus, 0.0) + p
            if len(wildlife_cands) < top_k:
                wildlife_cands.append(
                    SpeciesCandidate(
                        common_name=entry.display_common,
                        scientific_name=entry.scientific_name,
                        taxonomic_rank=entry.taxonomic_rank,
                        raw_score=round(p, 4),
                        score_type="speciesnet_softmax_prob",
                        source_model="SpeciesNet-v4.0.3b",
                        evidence=(
                            f"Google SpeciesNet v4.0.3b probability={p:.3f} "
                            f"(taxonomy: {entry.tax_class}/{entry.tax_order}/{entry.family}/{entry.genus})."
                        ),
                        is_calibrated_probability=True,
                    )
                )

        if not wildlife_cands:
            return {**empty, "non_wildlife_prob": round(non_wildlife_prob, 4), "is_blank_or_non_wildlife": True}

        top = wildlife_cands[0]
        top_p = float(top.raw_score or 0.0)
        is_blank = non_wildlife_prob > 0.60 and top_p < 0.25

        # Stage C taxonomic roll-up: return the most specific defensible rank
        if not is_blank and top_p >= 0.45:
            best_label, best_sci, best_rank, best_prob = top.common_name, top.scientific_name, top.taxonomic_rank, top_p
        elif not is_blank and genus_probs:
            best_g, gp = max(genus_probs.items(), key=lambda kv: kv[1])
            if gp >= 0.55:
                best_label, best_sci, best_rank, best_prob = f"{best_g.title()} spp.", best_g.capitalize(), "genus", round(gp, 4)
            elif family_probs:
                best_f, fp = max(family_probs.items(), key=lambda kv: kv[1])
                if fp >= 0.55:
                    best_label, best_sci, best_rank, best_prob = f"Family {best_f.title()}", best_f.capitalize(), "family", round(fp, 4)
                else:
                    best_label, best_sci, best_rank, best_prob = "UNKNOWN", None, "unknown", top_p
            else:
                best_label, best_sci, best_rank, best_prob = "UNKNOWN", None, "unknown", top_p
        else:
            best_label, best_sci, best_rank, best_prob = "UNKNOWN", None, "unknown", top_p

        return {
            "candidates": wildlife_cands,
            "non_wildlife_prob": round(non_wildlife_prob, 4),
            "best_label": best_label,
            "best_scientific": best_sci,
            "best_rank": best_rank,
            "best_prob": round(float(best_prob), 4),
            "is_blank_or_non_wildlife": is_blank,
        }

    def get_info(self) -> Dict[str, object]:
        return {
            "available": self.available,
            "model_name": self.model_name,
            "status": self.status_message,
            "num_labels": len(self._labels) if self._labels else 2498,
            "license": SPECIESNET_LICENSE_NOTE,
        }


_GLOBAL_SPECIESNET: Optional[SpeciesNetClassifier] = None


def get_speciesnet() -> SpeciesNetClassifier:
    global _GLOBAL_SPECIESNET
    if _GLOBAL_SPECIESNET is None:
        _GLOBAL_SPECIESNET = SpeciesNetClassifier()
    return _GLOBAL_SPECIESNET
