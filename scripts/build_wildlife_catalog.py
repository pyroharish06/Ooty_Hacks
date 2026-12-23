"""Build a compact precomputed CLIP text-embedding catalog for 75+ common wildlife taxa.

Run this script once when updating the wildlife label list. At runtime, WILD EXPLORER AI
only needs the 84 MB `models/clip_vision_int8.onnx` + this ~200 KB `.npz` file —
no PyTorch, no `transformers`, and no text encoder required during inference.
"""

from __future__ import annotations

from pathlib import Path
from typing import List, Tuple

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

# (common_name, scientific_group, taxonomic_group)
WILDLIFE_CATALOG: List[Tuple[str, str, str]] = [
    # Big cats & wild carnivores
    ("lion", "Panthera leo", "mammal"),
    ("lioness", "Panthera leo", "mammal"),
    ("tiger", "Panthera tigris", "mammal"),
    ("leopard", "Panthera pardus", "mammal"),
    ("snow leopard", "Panthera uncia", "mammal"),
    ("jaguar", "Panthera onca", "mammal"),
    ("cheetah", "Acinonyx jubatus", "mammal"),
    ("cougar", "Puma concolor", "mammal"),
    ("lynx", "Lynx spp.", "mammal"),
    ("wild cat", "Felis silvestris / Felidae", "mammal"),
    ("domestic cat", "Felis catus", "mammal"),
    ("wolf", "Canis lupus", "mammal"),
    ("fox", "Vulpes spp.", "mammal"),
    ("jackal", "Canis aureus / Lupulella", "mammal"),
    ("hyena", "Hyaenidae", "mammal"),
    ("dhole (wild dog)", "Cuon alpinus", "mammal"),
    ("domestic dog", "Canis lupus familiaris", "mammal"),
    ("brown bear", "Ursus arctos", "mammal"),
    ("black bear", "Ursus americanus / thibetanus", "mammal"),
    ("sloth bear", "Melursus ursinus", "mammal"),
    ("polar bear", "Ursus maritimus", "mammal"),
    ("giant panda", "Ailuropoda melanoleuca", "mammal"),
    ("red panda", "Ailurus fulgens", "mammal"),
    ("otter", "Lutrinae", "mammal"),
    ("mongoose", "Herpestidae", "mammal"),
    # Ungulates & large herbivores
    ("elephant", "Elephantidae", "mammal"),
    ("rhinoceros", "Rhinocerotidae", "mammal"),
    ("hippopotamus", "Hippopotamus amphibius", "mammal"),
    ("giraffe", "Giraffa spp.", "mammal"),
    ("zebra", "Equus (Hippotigris)", "mammal"),
    ("deer", "Cervidae", "mammal"),
    ("spotted deer (chital)", "Axis axis", "mammal"),
    ("sambar deer", "Rusa unicolor", "mammal"),
    ("nilgiri tahr", "Nilgiritragus hylocrius", "mammal"),
    ("gaur (Indian bison)", "Bos gaurus", "mammal"),
    ("water buffalo", "Bubalus arnee / bubalis", "mammal"),
    ("wild boar", "Sus scrofa", "mammal"),
    ("antelope", "Bovidae", "mammal"),
    ("gazelle", "Gazella spp.", "mammal"),
    ("mountain goat", "Caprinae", "mammal"),
    ("sheep", "Ovis spp.", "mammal"),
    ("cow", "Bos taurus", "mammal"),
    ("horse", "Equus caballus", "mammal"),
    # Primates & other mammals
    ("monkey", "Cercopithecidae / Cebidae", "mammal"),
    ("macaque", "Macaca spp.", "mammal"),
    ("langur", "Semnopithecus spp.", "mammal"),
    ("baboon", "Papio spp.", "mammal"),
    ("gorilla", "Gorilla spp.", "mammal"),
    ("chimpanzee", "Pan troglodytes", "mammal"),
    ("orangutan", "Pongo spp.", "mammal"),
    ("kangaroo", "Macropus spp.", "mammal"),
    ("koala", "Phascolarctos cinereus", "mammal"),
    ("squirrel", "Sciuridae", "mammal"),
    ("bat", "Chiroptera", "mammal"),
    ("porcupine", "Hystricidae / Erethizontidae", "mammal"),
    ("rabbit", "Leporidae", "mammal"),
    # Birds
    ("eagle", "Accipitridae", "bird"),
    ("hawk", "Accipitridae", "bird"),
    ("owl", "Strigiformes", "bird"),
    ("peacock", "Pavo cristatus", "bird"),
    ("hornbill", "Bucerotidae", "bird"),
    ("kingfisher", "Alcedinidae", "bird"),
    ("flamingo", "Phoenicopteridae", "bird"),
    ("parrot", "Psittaciformes", "bird"),
    ("crow", "Corvus spp.", "bird"),
    ("pigeon", "Columbidae", "bird"),
    ("duck", "Anatidae", "bird"),
    ("swan", "Cygnus spp.", "bird"),
    ("penguin", "Spheniscidae", "bird"),
    ("heron", "Ardeidae", "bird"),
    ("vulture", "Accipitridae / Cathartidae", "bird"),
    # Reptiles & amphibians
    ("crocodile", "Crocodylidae", "reptile"),
    ("alligator", "Alligatoridae", "reptile"),
    ("snake", "Serpentes", "reptile"),
    ("cobra", "Elapidae (Naja)", "reptile"),
    ("python", "Pythonidae", "reptile"),
    ("turtle", "Testudines", "reptile"),
    ("tortoise", "Testudinidae", "reptile"),
    ("lizard", "Lacertilia", "reptile"),
    ("chameleon", "Chamaeleonidae", "reptile"),
    ("frog", "Anura", "amphibian"),
    ("toad", "Bufonidae", "amphibian"),
    # Insects & invertebrates
    ("butterfly", "Lepidoptera", "insect"),
    ("beetle", "Coleoptera", "insect"),
    ("dragonfly", "Anisoptera", "insect"),
    ("praying mantis", "Mantodea", "insect"),
    ("spider", "Araneae", "arachnid"),
    ("bee", "Anthophila", "insect"),
]

TEMPLATES = [
    "a photo of a {}",
    "a wildlife photograph of a {}",
    "a night vision infrared camera trap photo of a {}",
    "a photo of a {} in nature",
    "a {} standing in the wild",
]


def _pad77(ids: List[int]) -> List[int]:
    return (ids[:77] + [49407] * 77)[:77]


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    tok_path = root / "models" / "clip_tokenizer.json"
    text_model = root / "models" / "clip_text_int8.onnx"
    out_path = root / "data" / "wildlife_clip_catalog.npz"

    tok = Tokenizer.from_file(str(tok_path)).compile()
    sess = ort.InferenceSession(str(text_model), providers=["CPUExecutionProvider"])

    embs = []
    for name, _, _ in WILDLIFE_CATALOG:
        prompts = [tpl.format(name) for tpl in TEMPLATES]
        input_ids = np.array([_pad77(tok.encode(p).ids) for p in prompts], dtype=np.int64)
        out = sess.run(["text_embeds"], {"input_ids": input_ids})[0]
        out = out / (np.linalg.norm(out, axis=-1, keepdims=True) + 1e-8)
        avg = out.mean(axis=0)
        avg = avg / (np.linalg.norm(avg) + 1e-8)
        embs.append(avg.astype(np.float32))

    mat = np.stack(embs, axis=0)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_path,
        embeddings=mat,
        labels=np.array([x[0] for x in WILDLIFE_CATALOG]),
        scientific_names=np.array([x[1] for x in WILDLIFE_CATALOG]),
        groups=np.array([x[2] for x in WILDLIFE_CATALOG]),
    )
    print(f"Saved {len(WILDLIFE_CATALOG)} wildlife embeddings to {out_path} ({out_path.stat().st_size // 1024} KB)")


if __name__ == "__main__":
    main()
