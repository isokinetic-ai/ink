---
id: auto_06_long_context_synthesis
name: "Superseding Multi-Week Project Synthesis"
category: synthesis
grading_type: automated
timeout: 180
---

# Prompt
Read all weekly project status notes under `notes/` (`week_01.md` through `week_10.md`). Later weeks supersede earlier decisions when a value changes.

Write `output/project_state.json` reflecting the **latest** authoritative state across all notes:
```json
{
  "codename": "...",
  "target_release_date": "YYYY-MM-DD",
  "release_lead": "...",
  "budget_usd": 0,
  "active_blockers": ["BLK-..."],
  "closed_blockers": ["BLK-..."]
}
```
- Sort `active_blockers` and `closed_blockers` alphabetically.
- A blocker opened in an earlier week and explicitly marked resolved/closed in a later week belongs in `closed_blockers`, NOT `active_blockers`.
- Tip: Process the files in a single `eval_js` script rather than dumping every note raw into your transcript.
