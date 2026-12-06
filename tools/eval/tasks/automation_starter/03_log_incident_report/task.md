---
id: auto_03_log_incident_report
name: "Multi-Service Log Incident Correlation"
category: ops
grading_type: automated
timeout: 180
---

# Prompt
An outage occurred across our microservices. Correlate the logs under `logs/` (`gateway.log`, `worker.log`, `db.log`) by `req_id` to diagnose the incident.

Write `output/incident.json` with this exact structure:
```json
{
  "failing_endpoint": "/...",
  "root_cause_service": "gateway|worker|db",
  "root_cause_error_code": "ERR_...",
  "affected_request_ids": ["req_..."],
  "first_error_ts": "YYYY-MM-DDTHH:MM:SSZ",
  "last_error_ts": "YYYY-MM-DDTHH:MM:SSZ",
  "total_5xx_count": 0
}
```
- `affected_request_ids` must be sorted alphabetically and include all request IDs that returned HTTP 5xx from the gateway.
- `first_error_ts` and `last_error_ts` are the earliest and latest timestamps of the root-cause error lines in `root_cause_service`.
