# Config Schema v1 -> v2 Migration Guide

Apply these exact transformations to every JSON file in `services/` **EXCEPT** any file whose `"frozen": true` field is set (leave frozen files completely untouched):

1. Set `"schema_version": 2` (replacing `"version": 1`). Remove the old `"version"` key.
2. Rename `"timeout_sec"` -> `"timeout_ms"` and multiply its value by `1000` (integer).
3. Move `"host"` and `"port"` into a nested object `"endpoint": {"host": ..., "port": ...}` and remove top-level `"host"` and `"port"`.
4. Ensure `"retries"` exists under `"policy": {"max_retries": <old retries or 3>, "backoff_ms": 250}` and remove top-level `"retries"` if present.
5. Preserve any `"tags"` or `"env"` fields untouched.
6. Update `deploy/manifest.json`: set `"schema_version": 2` and set `"migrated_services"` to the alphabetically sorted list of service `"name"` values that were migrated (excluding frozen services).
