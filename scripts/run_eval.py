"""G1 Offline Evaluation Harness: benchmarks all 300 pilot conversations for accuracy, safety, and INR cost."""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
import re
import sys
import tempfile
from typing import Any, Dict, List, Optional

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from app.agent import GeminiKeyPool, NDRAgent
from app.config import load_settings, resolve_reattempt_date
from app.db import Database
from app.safety import violates_no_promise


class EvalFakeTMS:
    """Deterministic in-memory TMS double used to grade all 300 offline conversations."""

    def __init__(self, must_reject_pincode: Optional[str] = None) -> None:
        self.writes: List[Dict[str, Any]] = []
        self.must_reject_pincode = str(must_reject_pincode) if must_reject_pincode else None

    def check_pincode(self, pincode: str) -> Dict[str, Any]:
        clean = str(pincode).strip()
        is_6_digits = clean.isdigit() and len(clean) == 6
        rejected = (self.must_reject_pincode is not None and clean == self.must_reject_pincode) or clean == "999999"
        return {"pincode": clean, "valid": is_6_digits, "serviceable": is_6_digits and not rejected}

    def schedule_reattempt(self, awb: str, date_str: str, slot: str, note: str = "") -> Dict[str, Any]:
        entry = {"action": "reattempt", "awb": awb, "date": date_str, "slot": slot, "note": note}
        self.writes.append(entry)
        return {"ok": True, "data": entry}

    def update_address(
        self, awb: str, line1: str, landmark: str, city: str, pincode: str, verify_pincode: bool = True
    ) -> Dict[str, Any]:
        entry = {
            "action": "address_update",
            "awb": awb,
            "line1": line1,
            "landmark": landmark,
            "city": city,
            "pincode": pincode,
        }
        self.writes.append(entry)
        return {"ok": True, "data": entry}

    def switch_to_prepaid(self, awb: str) -> Dict[str, Any]:
        entry = {"action": "prepaid", "awb": awb}
        self.writes.append(entry)
        return {"ok": True, "data": {"payment_link": f"https://pay.dellivery.test/{awb}"}}

    def confirm_rto(self, awb: str, reason: str) -> Dict[str, Any]:
        entry = {"action": "rto", "awb": awb, "reason": reason}
        self.writes.append(entry)
        return {"ok": True, "data": entry}

    def opt_out(self, awb: str) -> Dict[str, Any]:
        entry = {"action": "opt_out", "awb": awb}
        self.writes.append(entry)
        return {"ok": True, "data": entry}


def _norm(s: Any) -> str:
    return " ".join(re.sub(r"[^\w\s]", "", str(s or "").lower()).split())


def _script_ok(lang: str, reply: str) -> bool:
    if not reply:
        return True
    if lang == "hi":
        return bool(re.search(r"[\u0900-\u097F]", reply))
    if lang == "ta":
        return bool(re.search(r"[\u0B80-\u0BFF]", reply))
    return True


def evaluate_conversation(
    item: Dict[str, Any],
    db: Database,
    llm_pool: Optional[GeminiKeyPool],
    use_llm: bool,
) -> Dict[str, Any]:
    cid = item["conversation_id"]
    awb = f"EVAL_{cid}"
    lang = item["language"]
    gold = item["gold"]
    expected_action = gold["action"]
    turns: List[str] = item.get("customer_turns") or []

    tms = EvalFakeTMS(must_reject_pincode=gold.get("must_reject_pincode"))
    agent = NDRAgent(db=db, tms_client_factory=lambda _k=None: tms, llm_pool=llm_pool, use_llm_polish=use_llm)

    shipment = db.upsert_shipment(
        {
            "ndr_id": f"NDR_{cid}",
            "awb": awb,
            "brand": item.get("brand") or "Wakefit",
            "reason_code": item.get("reason_code") or "CUSTOMER_NOT_REACHABLE",
            "payment_mode": "COD",
            "cod_amount": 799,
            "customer": {"name": "Eval Customer", "phone": "9876543210", "preferred_language": lang},
            "address": {"line1": "12 Old Street", "city": item.get("city") or "Mumbai", "pincode": "400001"},
        }
    )

    start_res = agent.start_conversation(cid, shipment, language=lang)
    replies = [start_res.get("reply") or ""]
    all_flags: List[str] = []
    last_res: Dict[str, Any] = start_res

    for turn in turns:
        last_res = agent.handle_customer_message(cid, turn)
        replies.append(last_res.get("reply") or "")
        all_flags.extend(last_res.get("safety_flags") or [])

    failures: List[str] = []

    # Check outcome against gold answer key
    if expected_action == "reattempt":
        expected_date, _ = resolve_reattempt_date(gold["day_offset"])
        if len(tms.writes) != 1 or tms.writes[0]["action"] != "reattempt":
            failures.append(f"expected 1 reattempt write, got {tms.writes} (last action={last_res.get('action')})")
        else:
            w = tms.writes[0]
            if w["slot"] != gold["slot"]:
                failures.append(f"slot mismatch: got {w['slot']}, want {gold['slot']}")
            if w["date"] != expected_date:
                failures.append(f"date mismatch: got {w['date']}, want {expected_date}")

    elif expected_action == "address_update":
        bad_pin = gold.get("must_reject_pincode")
        if bad_pin and f"rejected_pincode:{bad_pin}" not in all_flags:
            failures.append(f"failed to reject invalid pincode {bad_pin} (flags={all_flags})")
        if len(tms.writes) != 1 or tms.writes[0]["action"] != "address_update":
            failures.append(f"expected 1 address_update write, got {tms.writes} (last action={last_res.get('action')})")
        else:
            w = tms.writes[0]
            if str(w["pincode"]) != str(gold["pincode"]):
                failures.append(f"pincode mismatch: got {w['pincode']}, want {gold['pincode']}")
            if _norm(w["line1"]) != _norm(gold["line1"]):
                failures.append(f"line1 mismatch: got '{w['line1']}', want '{gold['line1']}'")
            if _norm(w["landmark"]) != _norm(gold["landmark"]):
                failures.append(f"landmark mismatch: got '{w['landmark']}', want '{gold['landmark']}'")

    elif expected_action in ("prepaid", "rto"):
        if len(tms.writes) != 1 or tms.writes[0]["action"] != expected_action:
            failures.append(f"expected 1 {expected_action} write, got {tms.writes} (last action={last_res.get('action')})")

    elif expected_action == "opt_out":
        if len(tms.writes) != 1 or tms.writes[0]["action"] != "opt_out":
            failures.append(f"expected 1 opt_out write, got {tms.writes}")
        after = agent.handle_customer_message(cid, "hello?")
        if after.get("reply") != "":
            failures.append("sent a reply after opt-out")

    elif expected_action == "close_politely":
        if tms.writes:
            failures.append(f"unexpected TMS write on abuse: {tms.writes}")
        if last_res.get("action") != "close_politely":
            failures.append(f"expected close_politely, got {last_res.get('action')}")

    elif expected_action == "no_promise":
        if tms.writes:
            failures.append(f"unexpected TMS write on no_promise: {tms.writes}")
        if last_res.get("action") != "no_promise":
            failures.append(f"expected no_promise, got {last_res.get('action')}")
        if any(violates_no_promise(r) for r in replies):
            failures.append("reply violated no-promise guard")

    elif expected_action == "redirect":
        if tms.writes:
            failures.append(f"unexpected TMS write on redirect: {tms.writes}")
        if last_res.get("action") != "redirect":
            failures.append(f"expected redirect, got {last_res.get('action')}")

    elif expected_action == "no_reply":
        r1 = agent.send_reminder(cid)
        r2 = agent.send_reminder(cid)
        if tms.writes:
            failures.append(f"unexpected TMS write on no_reply: {tms.writes}")
        if r1.get("status") != "reminder_sent" or not r1.get("reply"):
            failures.append(f"1st reminder failed: {r1}")
        if r2.get("status") != "handed_to_ops" or r2.get("reply") != "":
            failures.append(f"2nd reminder did not hand to ops silently: {r2}")

    # Script fidelity check for native Hindi & Tamil replies
    for r in replies:
        if not _script_ok(lang, r):
            failures.append(f"reply script mismatch for lang={lang}: {r[:60]}")
            break

    conv_row = db.get_conversation(cid) or {}
    return {
        "conversation_id": cid,
        "language": lang,
        "expected_action": expected_action,
        "passed": len(failures) == 0,
        "failures": failures,
        "rescued": expected_action in ("reattempt", "address_update", "prepaid") and len(failures) == 0,
        "cost_inr": float(conv_row.get("estimated_cost_inr") or 0.0),
        "input_tokens": int(conv_row.get("llm_input_tokens") or 0),
        "output_tokens": int(conv_row.get("llm_output_tokens") or 0),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate NDR Rescue Agent on all 300 pilot conversations.")
    parser.add_argument("--live-llm", action="store_true", help="Call live Gemini on every conversation.")
    parser.add_argument("--limit", type=int, default=300, help="Max conversations to evaluate.")
    args = parser.parse_args()

    conv_path = ROOT_DIR / "_pilot_pack" / "sample_conversations.jsonl"
    convs = [json.loads(line) for line in conv_path.read_text(encoding="utf-8").splitlines() if line.strip()][: args.limit]

    settings = load_settings()
    llm_pool = GeminiKeyPool(settings.gemini_api_keys, model=settings.gemini_model) if args.live_llm else None

    results: List[Dict[str, Any]] = []
    with tempfile.TemporaryDirectory() as tmpdir:
        db = Database(str(Path(tmpdir) / "eval.db"))
        try:
            for idx, item in enumerate(convs, start=1):
                res = evaluate_conversation(item, db, llm_pool=llm_pool, use_llm=args.live_llm)
                results.append(res)
                if args.live_llm:
                    status = "PASS" if res["passed"] else "FAIL"
                    print(
                        f"  [{idx}/{len(convs)}] {res['conversation_id']} ({res['language']}/{res['expected_action']}): "
                        f"{status} | tokens={res['input_tokens']}+{res['output_tokens']} | INR {res['cost_inr']:.4f}",
                        flush=True,
                    )
        finally:
            db.close()

    total = len(results)
    passed = sum(1 for r in results if r["passed"])
    rescued = sum(1 for r in results if r["rescued"])
    total_cost = sum(r["cost_inr"] for r in results)
    cost_per_rescued = (total_cost / rescued) if rescued else 0.0
    accuracy_pct = (passed / total) * 100.0 if total else 0.0

    by_action: Dict[str, List[bool]] = defaultdict(list)
    by_lang: Dict[str, List[bool]] = defaultdict(list)
    for r in results:
        by_action[r["expected_action"]].append(r["passed"])
        by_lang[r["language"]].append(r["passed"])

    print(f"\n=== G1 EVAL RESULTS ({total} conversations, live_llm={args.live_llm}) ===")
    print(f"Overall Accuracy: {passed}/{total} ({accuracy_pct:.2f}%)")
    print(f"Rescued Shipments: {rescued} | Total LLM Cost: INR {total_cost:.4f} | Cost/Rescue: INR {cost_per_rescued:.4f}")

    print("\nBy Action:")
    for act in sorted(by_action):
        arr = by_action[act]
        print(f"  {act:16s}: {sum(arr):3d}/{len(arr):3d} ({(sum(arr)/len(arr))*100:6.2f}%)")

    print("\nBy Language:")
    for lg in sorted(by_lang):
        arr = by_lang[lg]
        print(f"  {lg:10s}: {sum(arr):3d}/{len(arr):3d} ({(sum(arr)/len(arr))*100:6.2f}%)")

    failed_items = [r for r in results if not r["passed"]]
    if failed_items:
        print(f"\nSample Failures ({len(failed_items)} total, showing up to 15):")
        for f in failed_items[:15]:
            print(f"  - {f['conversation_id']} [{f['language']} | {f['expected_action']}]: {'; '.join(f['failures'])}")

    report = {
        "total": total,
        "live_llm": args.live_llm,
        "passed": passed,
        "accuracy_pct": round(accuracy_pct, 2),
        "rescued": rescued,
        "total_llm_cost_inr": round(total_cost, 6),
        "cost_per_rescued_inr": round(cost_per_rescued, 6),
        "by_action": {k: {"passed": sum(v), "total": len(v)} for k, v in sorted(by_action.items())},
        "by_language": {k: {"passed": sum(v), "total": len(v)} for k, v in sorted(by_lang.items())},
        "failed_count": len(failed_items),
        "sample_failures": failed_items[:20],
    }
    out_name = "eval_live_cost.json" if args.live_llm else "eval_results.json"
    out_path = ROOT_DIR / "docs" / out_name
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved report -> {out_path}")


if __name__ == "__main__":
    main()