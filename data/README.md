# Data Directory

Runtime artifacts stored here are ignored by Git:

- `wildwatch.db` — Local SQLite database storing observations, unknown feature vectors, and alerts (filename preserved for backward compatibility).
- `uploads/` — Safely sanitized copies of uploaded images/audio and annotated outputs.

Tracked scientific reference assets:
- `wildlife_clip_catalog.npz` — Precomputed 88-taxon prompt-ensembled CLIP text embeddings (166 KB).
- `ghost_population/` — The 6 organizer CSV files for Mission 02 Bonus Mission (*THE GHOST POPULATION*).

No fabricated or mock observations are preloaded into the database. Every metric displayed in **WILD EXPLORER AI** reflects real observations analyzed in this session or previously saved to `wildwatch.db`.

For sensitive or endangered wildlife, coordinates are automatically coarsened before display/storage to reduce poaching or disturbance risk.
