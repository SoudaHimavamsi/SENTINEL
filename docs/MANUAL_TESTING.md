# Manual Testing Checklist

Run these commands manually after installing the existing component
dependencies. They are intentionally not executed by the integration task.

1. Copy `.env.example` to `.env`, choose matching C-MAPSS artifacts, and set
   `GROQ_API_KEY` only if Tiebreaker review is required.
2. From the repository root, start the backend with:
    `python -m uvicorn src.api_server:app --reload --host 127.0.0.1 --port 8000`.
3. In a second terminal, from `frontend/`, start the
    dashboard with `npm run dev`.
4. Check `GET http://127.0.0.1:8000/api/status` and confirm SKAB, detector, and
    RUL status fields.
5. Open the existing frontend and confirm Overview, RUL, Human Review, and
    Model Evaluation sections load.
6. Check `GET http://127.0.0.1:8000/api/rul/status`.
7. Submit a C-MAPSS-compatible `/api/rul/observe` payload using the exact
    manifest feature names; confirm history is written to the configured
    SQLite path.
8. Submit the same payload with `source_dataset: "SKAB"` and confirm the API
    rejects it with an incompatibility error.
9. Submit a sequence of C-MAPSS observations to `/api/rul/replay`; confirm
   the response identifies `source_dataset: "C-MAPSS"` and creates prediction
   or forecast history without using SKAB channels.
10. On the RUL page, select an engine in the **C-MAPSS FD004 Replay** panel and
   click **Run FD004 Replay**. Confirm the button prevents duplicate clicks,
   the processed-observation status appears, and prediction history refreshes.
   Confirm changing the SKAB experiment does not affect this control.
11. Start a short SKAB replay manually and confirm agreement telemetry reaches
    the dashboard without invoking review services for agreements.
11. Confirm a disagreement preserves both detector outputs, returns a
    deterministic `case_id`, and appears in `/api/reviews` with
    `AWAITING_REVIEW` status.
12. Refresh the frontend and confirm the same case remains in the queue.
13. Click **Ask Tiebreaker** and confirm Groq is not called before the click,
    then verify the recommendation is attached to the same case ID.
14. Exercise APPROVE, OVERRIDE, and ESCALATE and confirm resolved cases and
    follow-up status match the existing HITL contract.
