# WILD EXPLORER AI — Dataset Documentation

## 1. Mission 02 Bonus Mission: THE GHOST POPULATION (`data/ghost_population/`)
Organizer-provided **synthetic** ecological monitoring benchmark datasets (2.3 MB total, 6 CSV files). Explicitly tagged `is_synthetic=True` in [`adaption/adaptive_data.py`](adaption/adaptive_data.py) and **never** treated as independent real-world photographic evidence.

| File | Rows | Key Columns | Known Inconsistencies Handled |
|---|---:|---|---|
| `sites.csv` | 120 | `site_id`, `region`, `elevation_m`, `initial_canopy`, `initial_isolation`, `audit_cost` | 3 regions (40 each: `CENTRAL`, `NORTH`, `SOUTH`); region/ID normalization |
| `species.csv` | 10 | `species_id`, `guild`, `audio_suitability`, `camera_suitability`, `conservation_weight` | Whitespace/casing normalization |
| `habitat_by_wave.csv` | 492 raw → 480 clean | `site_id`, `wave`, `canopy_fraction`, `fragmentation`, `disturbance_index`, `water_availability` | **12 duplicates removed**, out-of-range values (`-0.25..1.27`) clipped to `[0, 1]`, median imputation |
| `surveys.csv` | 5,864 raw → 5,760 clean | `survey_id`, `site_id`, `wave`, `modality`, `scheduled_minutes`, `active_minutes`, `noise_index`, `obstruction_index`, `rain_index`, `firmware` | **104 duplicates removed**, casing/whitespace normalized, 16 `active_minutes > scheduled_minutes` capped, **451 offline sensors** (`active_minutes == 0`) excluded from absence counts |
| `detector_outputs.csv` | 58,637 raw → 57,600 clean | `survey_id`, `species_id`, `reported_detection`, `model_score`, `event_count` | **1,037 duplicates removed**, `%` strings parsed to `[0, 1]`, `true`/`false` normalized to `1`/`0`, missing flags preserved as `NaN` |
| `reference_occupancy.csv` | 2,400 | `site_id`, `species_id`, `wave`, `occupied` | **60 `CAL` sites only** (used strictly for training & 5-fold `GroupKFold` CV; **60 `BLIND` sites** have zero hidden labels) |

### Leakage Prevention
- `BLIND` sites are strictly excluded from model fitting, cross-validation, and tuning.
- Optimization uses `BLIND` predicted probabilities, binary entropy, and decline risk only (budget ≤ `30` resource units, ≥ `2` sites per region).

---

## 2. Tracked Precomputed Embedding Catalogs
- `data/wildlife_clip_catalog.npz` (166 KB): 88 prompt-ensembled text embeddings covering mammals, birds, reptiles, amphibians, and insects (reproducible via `scripts/build_wildlife_catalog.py`).
- `data/authenticity_clip_catalog.npz` (17 KB): 9 prompt-ensembled visual-style/authenticity category embeddings (reproducible via `scripts/build_authenticity_catalog.py`).

---

## 3. Adaption AI Training Draft (`data/adaption_training_examples.jsonl`)
- 10 curated instruction/completion scenarios covering correct IDs, incorrect predictions, conflicting models, unknown species, photo/audio mismatch, nearby animal sounds, cartoon rejection, AI-generated warnings, authenticity uncertainty, and poor nighttime images.
- Honestly flagged `"expert_reviewed": false` (`source: "template_draft"`).

---

## 4. Runtime & Validation Directories (Gitignored)
- `data/wildwatch.db` — Local SQLite database created at runtime (filename preserved for backward compatibility). Zero preloaded fake observations.
- `data/uploads/` — Uploaded media, annotated images, and saved unknown crops (`data/uploads/unknown_crops/`).
- `data/validation_samples/` — Public Wikimedia Commons wildlife photos fetched by `scripts/run_validation_benchmark.py`.
