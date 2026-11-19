"""
One-shot integration test for the Human Review resolve endpoint.
Verifies that URL-encoded case_ids (using encodeURIComponent-style encoding) are
correctly decoded and matched against pending_cases.

Run from repo root:
    .\.venv\Scripts\python.exe test_review_resolve.py
"""
import os, asyncio, urllib.parse, sys

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import httpx

async def main():
    # Import after env vars are set
    from src.api_server import app, get_engine

    e = get_engine()

    # Seed a known pending case using the raw key (slash format)
    raw_case_id = "valve1/1.csv:10"
    e.pending_cases[raw_case_id] = {
        "event": {"case_id": raw_case_id, "timestamp": "2026-01-01T00:00:00Z"},
        "tiebreaker": {"recommendation": "ANOMALY", "rationale": "test fixture"},
        "result": {"fault_memory_cases": []},
    }

    # Simulate what the frontend sends: encodeURIComponent(caseId)
    encoded = urllib.parse.quote(raw_case_id, safe="")  # valve1%2F1.csv%3A10
    print(f"Raw case_id:     {raw_case_id!r}")
    print(f"Encoded (URL):   {encoded!r}")
    print(f"Keys in pending: {list(e.pending_cases.keys())}")

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1:8000") as client:
        url = f"/api/reviews/{encoded}/resolve"
        print(f"\nPOST {url}")
        res = await client.post(url, json={"action": "APPROVE"})
        print(f"Status: {res.status_code}")
        print(f"Body:   {res.text}")

        if res.status_code == 200:
            print("\n✅ PASS: resolve endpoint handles URL-encoded case_ids correctly.")
        else:
            print("\n❌ FAIL: resolve endpoint returned non-200.")
            sys.exit(1)

asyncio.run(main())
