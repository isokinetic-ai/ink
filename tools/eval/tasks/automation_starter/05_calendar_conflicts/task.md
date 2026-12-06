---
id: auto_05_calendar_conflicts
name: "Multi-Timezone Calendar Scheduling"
category: calendar
grading_type: automated
timeout: 180
---

# Prompt
Schedule the 3 meetings requested in `meetings_to_schedule.json` on `2026-12-08` using the team members' calendars in `calendars/`.

Write `output/schedule.json` with this exact structure:
```json
{
  "date": "2026-12-08",
  "meetings": [
    {"id": "design_review", "start_utc": "HH:MM", "end_utc": "HH:MM", "attendees": ["alice", "bob", "cara"]}
  ]
}
```
Constraints:
- All times in `output/schedule.json` must be in **UTC** (`HH:MM`, 24-hour).
- Each calendar file gives that person's `utc_offset_hours`, local `work_hours`, and local `busy` blocks on `2026-12-08`.
- Every attendee must be inside their local working hours and free for the entire duration of the meeting.
- Scheduled meetings must not overlap for any shared attendee.
- Sort `meetings` by `start_utc` ascending, and sort each meeting's `attendees` alphabetically.
