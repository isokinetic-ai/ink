---
id: auto_04_config_migration
name: "Service Config Schema v1 -> v2 Migration"
category: config
grading_type: automated
timeout: 180
---

# Prompt
Follow `MIGRATION.md` to migrate all active service configs under `services/` from schema v1 to schema v2, and update `deploy/manifest.json` accordingly.

Pay close attention to the exclusion rule in `MIGRATION.md` — frozen legacy configs must NOT be modified.
