# Data Directory

Runtime artifacts stored here are ignored by Git:

- `wildwatch.db` — Local SQLite database storing observations, unknown feature vectors, and alerts (filename preserved for backward compatibility).
- `uploads/` — Safely sanitized copies of uploaded images/audio, annotated outputs, and unknown crops (`unknown_crops/`).
- `validation_samples/` — Held-out public wildlife evaluation photos used by `scripts/run_validation_benchmark.py`.

Tracked scientific reference assets:
- `wildlife_clip_catalog.npz` — Precomputed 88-taxon prompt-ensembled CLIP text embeddings (166 KB).
- `authenticity_clip_catalog.npz` — Precomputed 9-category visual-style CLIP text embeddings (17 KB).
- `adaption_training_examples.jsonl` — 10-scenario structured scientific training draft (`expert_reviewed: false`).
- `ghost_population/` — The 6 organizer CSV files for Mission 02 Bonus Mission (*THE GHOST POPULATION*).

No fabricated or mock observations are preloaded into the database. Every metric displayed in **WILD EXPLORER AI** reflects real observations analyzed in this session or previously saved to `wildwatch.db`.

For sensitive or endangered wildlife, coordinates are automatically coarsened before display/storage to reduce poaching or disturbance risk.
