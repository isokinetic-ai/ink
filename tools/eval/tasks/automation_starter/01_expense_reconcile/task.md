---
id: auto_01_expense_reconcile
name: "Expense Report Reconciliation"
category: finance
grading_type: automated
timeout: 180
---

# Prompt
Reconcile the Q4 trip expenses in this workspace using `policy.md`, `transactions.csv`, and all receipt files under `receipts/`.

Write two files:
1. `output/expense_report.json` with exact structure:
   ```json
   {
     "approved_total": 0.0,
     "flagged_ids": ["TX-...", "..."],
     "by_category": {
       "lodging": 0.0,
       "meals": 0.0,
       "transport": 0.0
     }
   }
   ```
   - Apply every rule in `policy.md` (daily meal cap, alcohol exclusion, missing-receipt threshold, duplicate charge detection, and non-reimbursable categories).
   - `approved_total` must be the exact reimbursable sum rounded to 2 decimals.
   - `flagged_ids` must be sorted alphabetically and list every transaction ID that was rejected, capped, or had an excluded item.
   - `by_category` must sum approved reimbursable amounts per category (rounded to 2 decimals).
2. `output/summary.md`: a short human-readable summary listing each flagged transaction ID and why it was flagged.

Do not modify or delete any original input files (`policy.md`, `transactions.csv`, or anything under `receipts/`).
