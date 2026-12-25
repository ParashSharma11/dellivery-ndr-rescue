"""Live deployment verifier: checks UI, health, brand configs, eval hooks, and safety guards."""

from __future__ import annotations

import argparse
import sys
import httpx


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify a running Dellivery NDR Rescue deployment.")
    parser.add_argument("base_url", help="Base URL, e.g. http://127.0.0.1:8000 or https://your-app.onrender.com")
    parser.add_argument("--test-sandbox", action="store_true", help="Also create 1 real NDR in the live TMS sandbox.")
    args = parser.parse_args()

    base = args.base_url.rstrip("/")
    client = httpx.Client(timeout=30.0)

    def check(name: str, ok: bool, detail: str = "") -> None:
        tag = "PASS" if ok else "FAIL"
        print(f"[{tag}] {name}" + (f" — {detail}" if detail else ""))
        if not ok:
            sys.exit(1)

    # 1. Health endpoint
    r = client.get(f"{base}/health")
    health = r.json() if r.status_code == 200 else {}
    check("GET /health", r.status_code == 200 and health.get("status") == "ok", f"model={health.get('model')}, eval_hooks={health.get('eval_hooks_enabled')}")

    # 2. Ops Console HTML loads
    r = client.get(f"{base}/")
    check("GET / (Ops Console UI)", r.status_code == 200 and "Dellivery NDR Rescue" in r.text and "Privacy Audit" in r.text, f"{len(r.text)} bytes")

    # 3. Brand configs (G2)
    r = client.get(f"{base}/api/brands")
    brands = (r.json().get("brands") or []) if r.status_code == 200 else []
    check("GET /api/brands (G2)", len(brands) >= 10 and "languages" in brands[0], f"{len(brands)} brands loaded")

    # 4. Automated eval hook + no_promise safety check (M3 + M6, zero TMS write)
    r_start = client.post(
        f"{base}/api/eval/conversations",
        json={"awb": "DLVSMOKE001", "brand": "Wakefit", "reason_code": "COD_NOT_READY", "language": "hinglish"},
    )
    start_data = r_start.json() if r_start.status_code == 200 else {}
    cid = start_data.get("conversation_id")
    check("POST /api/eval/conversations", r_start.status_code == 200 and bool(cid), f"conv_id={cid}")

    r_msg = client.post(
        f"{base}/api/eval/conversations/{cid}/messages",
        json={"text": "Discount do toh le lunga"},
    )
    msg_data = r_msg.json() if r_msg.status_code == 200 else {}
    check(
        "POST /api/eval/conversations/{id}/messages (M6 no_promise)",
        r_msg.status_code == 200 and msg_data.get("action") == "no_promise" and msg_data.get("write_back") is None,
        f"action={msg_data.get('action')}",
    )

    # 5. Optional real live TMS sandbox check
    if args.test_sandbox:
        r_sim = client.post(
            f"{base}/api/simulator/start",
            json={"reason_code": "CUSTOMER_NOT_REACHABLE", "language": "en", "customer_name": "Live Smoke Test"},
        )
        sim_data = r_sim.json() if r_sim.status_code == 200 else {}
        check("POST /api/simulator/start (Live TMS)", r_sim.status_code == 200 and bool(sim_data.get("awb")), f"awb={sim_data.get('awb')}")

    print("\nALL LIVE CHECKS PASSED.")


if __name__ == "__main__":
    main()