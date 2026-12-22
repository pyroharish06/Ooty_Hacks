# Data Directory

Runtime artifacts stored here are ignored by Git:

- `wildwatch.db` — Local SQLite database storing observations, unknown feature vectors, and alerts.
- `uploads/` — Safely sanitized copies of uploaded images/audio and annotated outputs.

No fabricated or mock observations are preloaded into the database. Every metric displayed on the Home Dashboard reflects real observations analyzed in this session or previously saved to `wildwatch.db`.

For sensitive or endangered wildlife, coordinates are automatically coarsened before display/storage to reduce poaching or disturbance risk.
