# SENTINEL Walkthrough

The original walkthrough is preserved at
`SENTINEL Walkthrough.pdf`. The integrated execution
order is:

1. Replay a dataset-specific sensor source.
2. Apply that source's original preprocessing and windowing.
3. Run Temporal CNN and Isolation Forest for SKAB.
4. Compare their binary decisions.
5. Bypass memory, Tiebreaker, and HITL on agreement.
6. On disagreement, persist the review case and retain the pending human
   decision; retrieve memory and invoke the Tiebreaker only after the operator
   requests it.
7. Route only C-MAPSS-compatible observations to RUL.
8. Expose status and history through the existing dashboard backend.
