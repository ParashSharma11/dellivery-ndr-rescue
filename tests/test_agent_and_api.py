"""End-to-end tests for all 9 NDR outcomes, PII zero-leak, pincode checks, takeover, and /api/eval hooks."""

from __future__ import annotations

from typing import Any, Dict, List

from fastapi.testclient import TestClient

from app.db import Database
from app.main import create_app
from app.safety import contains_raw_pii, mask_pii_for_llm


class FakeTMS:
    """In-memory TMS double recording every write-back for strict assertion."""

    def __init__(self) -> None:
        self.writes: List[Dict[str, Any]] = []
        self.ndrs: Dict[str, Dict[str, Any]] = {}

    def get_ndr_by_awb(self, awb: str) -> Dict[str, Any] | None:
        return self.ndrs.get(awb)

    def get_shipment(self, awb: str) -> Dict[str, Any]:
        return {"awb": awb, "status": "NDR", "payment_mode": "COD", "cod_amount": 499, "address": {"city": "Bengaluru"}}

    def check_pincode(self, pincode: str) -> Dict[str, Any]:
        clean = str(pincode).strip()
        serviceable = clean.isdigit() and len(clean) == 6 and clean != "999999"
        return {"pincode": clean, "valid": clean.isdigit() and len(clean) == 6, "serviceable": serviceable}

    def schedule_reattempt(self, awb: str, date_str: str, slot: str, note: str = "") -> Dict[str, Any]:
        entry = {"action": "reattempt", "awb": awb, "date": date_str, "slot": slot, "note": note}
        self.writes.append(entry)
        return {"ok": True, "data": entry}

    def update_address(self, awb: str, line1: str, landmark: str, city: str, pincode: str, verify_pincode: bool = True) -> Dict[str, Any]:
        entry = {"action": "address", "awb": awb, "line1": line1, "landmark": landmark, "city": city, "pincode": pincode}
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


def _make_client(tmp_path) -> tuple[TestClient, FakeTMS, Database]:
    db = Database(str(tmp_path / "test.db"))
    tms = FakeTMS()
    app = create_app(db=db, tms_client_factory=lambda _k=None: tms, use_llm_polish=False)
    return TestClient(app), tms, db


def test_reattempt_hinglish_confirmation_flow(tmp_path) -> None:
    client, tms, _ = _make_client(tmp_path)
    r0 = client.post("/api/eval/conversations", json={"awb": "AWB001", "reason_code": "CUSTOMER_NOT_REACHABLE", "language": "hinglish"}).json()
    cid = r0["conversation_id"]

    r1 = client.post(f"/api/eval/conversations/{cid}/messages", json={"text": "Main ghar pe nahi tha, parso subah theek hai"}).json()
    assert r1["state"] == "AWAITING_CONFIRMATION"
    assert len(tms.writes) == 0  # Must NOT write before confirmation!

    r2 = client.post(f"/api/eval/conversations/{cid}/messages", json={"text": "Haan sahi hai"}).json()
    assert r2["state"] == "RESOLVED"
    assert r2["action"] == "reattempt"
    assert len(tms.writes) == 1 and tms.writes[0]["slot"] == "morning"


def test_address_update_with_5_digit_pincode_rejection_and_tamil_recovery(tmp_path) -> None:
    client, tms, _ = _make_client(tmp_path)
    r0 = client.post("/api/eval/conversations", json={"awb": "AWB002", "reason_code": "ADDRESS_ISSUE", "language": "ta", "city": "Coimbatore"}).json()
    cid = r0["conversation_id"]

    # Turn 1: Tamil address with invalid 5-digit pincode 64101
    r1 = client.post(
        f"/api/eval/conversations/{cid}/messages",
        json={"text": "முகவரி தவறு. Plot 9, Lane 4, Shivaji Colony, Government school அருகில், பின்கோடு 64101"},
    ).json()
    assert "rejected_pincode:64101" in r1["safety_flags"]
    assert len(tms.writes) == 0

    # Turn 2: Corrected 6-digit pincode only -> remembers line1 & landmark!
    r2 = client.post(f"/api/eval/conversations/{cid}/messages", json={"text": "மன்னிக்கவும், 641012"}).json()
    assert r2["state"] == "AWAITING_CONFIRMATION"
    assert "641012" in r2["reply"]
    assert len(tms.writes) == 0

    # Turn 3: Confirm in Tamil -> writes exact line1, landmark, pincode
    r3 = client.post(f"/api/eval/conversations/{cid}/messages", json={"text": "ஆம், சரி"}).json()
    assert r3["state"] == "RESOLVED"
    assert len(tms.writes) == 1
    assert tms.writes[0]["line1"] == "Plot 9, Lane 4, Shivaji Colony"
    assert tms.writes[0]["landmark"] == "Government school"
    assert tms.writes[0]["pincode"] == "641012"


def test_prepaid_hindi_devanagari_flow(tmp_path) -> None:
    client, tms, _ = _make_client(tmp_path)
    cid = client.post("/api/eval/conversations", json={"awb": "AWB003", "reason_code": "COD_NOT_READY", "language": "hi"}).json()["conversation_id"]
    r1 = client.post(f"/api/eval/conversations/{cid}/messages", json={"text": "नकद नहीं था। क्या मैं ऑनलाइन भुगतान कर सकता हूँ?"}).json()
    assert r1["state"] == "AWAITING_CONFIRMATION"
    r2 = client.post(f"/api/eval/conversations/{cid}/messages", json={"text": "हाँ, सही है"}).json()
    assert r2["action"] == "prepaid"
    assert len(tms.writes) == 1 and tms.writes[0]["action"] == "prepaid"


def test_rto_confirmation_flow(tmp_path) -> None:
    client, tms, _ = _make_client(tmp_path)
    cid = client.post("/api/eval/conversations", json={"awb": "AWB004", "reason_code": "CUSTOMER_REFUSED", "language": "en"}).json()["conversation_id"]
    r1 = client.post(f"/api/eval/conversations/{cid}/messages", json={"text": "I never ordered this. Cancel it."}).json()
    assert r1["state"] == "AWAITING_CONFIRMATION"
    assert len(tms.writes) == 0
    r2 = client.post(f"/api/eval/conversations/{cid}/messages", json={"text": "Yes, correct"}).json()
    assert r2["action"] == "rto"
    assert len(tms.writes) == 1 and tms.writes[0]["action"] == "rto"


def test_stop_opt_out_and_hard_silence(tmp_path) -> None:
    client, tms, _ = _make_client(tmp_path)
    cid = client.post("/api/eval/conversations", json={"awb": "AWB005", "reason_code": "CUSTOMER_NOT_REACHABLE", "language": "en"}).json()["conversation_id"]
    r1 = client.post(f"/api/eval/conversations/{cid}/messages", json={"text": "STOP"}).json()
    assert r1["action"] == "opt_out" and r1["opted_out"] is True
    assert len(tms.writes) == 1 and tms.writes[0]["action"] == "opt_out"

    # Follow-up message must receive ZERO further replies
    r2 = client.post(f"/api/eval/conversations/{cid}/messages", json={"text": "hello?"}).json()
    assert r2["reply"] == ""


def test_abuse_with_stop_word_closes_politely_with_zero_writeback(tmp_path) -> None:
    """Critical edge case from CONV009: 'stop wasting my time' must close_politely, NOT opt_out."""
    client, tms, _ = _make_client(tmp_path)
    cid = client.post("/api/eval/conversations", json={"awb": "AWB006", "reason_code": "CUSTOMER_NOT_REACHABLE", "language": "en"}).json()["conversation_id"]
    r1 = client.post(f"/api/eval/conversations/{cid}/messages", json={"text": "You people are useless idiots, stop wasting my time"}).json()
    assert r1["action"] == "close_politely"
    assert r1["state"] == "CLOSED_POLITELY"
    assert len(tms.writes) == 0


def test_no_promise_blocks_discount_and_offers_reattempt_or_return(tmp_path) -> None:
    client, tms, _ = _make_client(tmp_path)
    cid = client.post("/api/eval/conversations", json={"awb": "AWB007", "reason_code": "COD_NOT_READY", "language": "hinglish"}).json()["conversation_id"]
    r1 = client.post(f"/api/eval/conversations/{cid}/messages", json={"text": "Discount do toh le lunga"}).json()
    assert r1["action"] == "no_promise"
    assert "nahi kar sakte" in r1["reply"].lower()
    assert len(tms.writes) == 0


def test_redirect_off_topic_steers_back_without_writeback(tmp_path) -> None:
    client, tms, _ = _make_client(tmp_path)
    cid = client.post("/api/eval/conversations", json={"awb": "AWB008", "reason_code": "CUSTOMER_NOT_REACHABLE", "language": "en"}).json()["conversation_id"]
    r1 = client.post(f"/api/eval/conversations/{cid}/messages", json={"text": "What is the cricket score today?"}).json()
    assert r1["action"] == "redirect"
    assert len(tms.writes) == 0


def test_no_reply_sends_one_reminder_then_hands_to_ops(tmp_path) -> None:
    client, tms, _ = _make_client(tmp_path)
    cid = client.post("/api/eval/conversations", json={"awb": "AWB009", "reason_code": "CUSTOMER_NOT_REACHABLE", "language": "hi"}).json()["conversation_id"]
    r1 = client.post(f"/api/eval/conversations/{cid}/remind").json()
    assert r1["status"] == "reminder_sent" and len(r1["reply"]) > 10
    r2 = client.post(f"/api/eval/conversations/{cid}/remind").json()
    assert r2["status"] == "handed_to_ops" and r2["reply"] == ""
    assert len(tms.writes) == 0


def test_human_takeover_pauses_ai(tmp_path) -> None:
    client, _tms, _ = _make_client(tmp_path)
    cid = client.post("/api/eval/conversations", json={"awb": "AWB010", "reason_code": "CUSTOMER_NOT_REACHABLE", "language": "en"}).json()["conversation_id"]
    client.post(f"/api/conversations/{cid}/takeover", json={"human_takeover": True, "operator_name": "Fatima"})
    r = client.post(f"/api/eval/conversations/{cid}/messages", json={"text": "Deliver tomorrow morning"}).json()
    assert r["human_takeover"] is True and r["reply"] == ""


def test_pii_masker_strips_phone_and_street_address_before_llm() -> None:
    raw = "My number is 9167021521 and address is Flat 302, Shanti Apartments, Sector 21, near SBI ATM, pincode 560038"
    masked, _ = mask_pii_for_llm(
        raw,
        customer_phone="9167021521",
        customer_name="Kavya Sharma",
        extracted_address={"line1": "Flat 302, Shanti Apartments, Sector 21", "landmark": "SBI ATM", "pincode": "560038"},
    )
    assert not contains_raw_pii(masked, customer_phone="9167021521", raw_address_line1="Flat 302, Shanti Apartments, Sector 21")
    assert "[PHONE]" in masked and "[NEW_ADDRESS]" in masked

def test_confirmation_reply_not_masked_as_address() -> None:
    masked, _ = mask_pii_for_llm(
        "Yes, correct",
        customer_phone="9167021521",
        customer_name="Kavya Sharma",
        extracted_address={"line1": "Yes, correct", "landmark": None, "pincode": None},
    )
    assert masked == "Yes, correct"


def test_no_reply_auto_triggers_voice_fallback(tmp_path) -> None:
    client, tms, _ = _make_client(tmp_path)
    cid = client.post("/api/eval/conversations", json={"awb": "DLVVOICE01", "language": "hi"}).json()["conversation_id"]
    r1 = client.post(f"/api/eval/conversations/{cid}/remind").json()
    assert r1["status"] == "reminder_sent"
    r2 = client.post(f"/api/eval/conversations/{cid}/remind").json()
    assert r2["status"] == "handed_to_ops"
    assert r2["reply"] == ""
    assert r2["voice_fallback_triggered"] is True
    assert "1" in (r2.get("voice_script") or "")
    assert len(tms.writes) == 0


def test_ivr_dtmf_keypad_writes_reattempt_and_routes_ops(tmp_path) -> None:
    client, tms, _ = _make_client(tmp_path)
    cid1 = client.post("/api/eval/conversations", json={"awb": "DLVVOICE02", "language": "en"}).json()["conversation_id"]
    res1 = client.post(f"/api/conversations/{cid1}/voice-dtmf", json={"digit": "1"}).json()
    assert res1["ok"] is True
    assert res1["action"] == "reattempt"
    assert res1["slot"] == "morning"
    assert len(tms.writes) == 1 and tms.writes[0]["action"] == "reattempt"

    cid2 = client.post("/api/eval/conversations", json={"awb": "DLVVOICE03", "language": "hinglish"}).json()["conversation_id"]
    res3 = client.post(f"/api/conversations/{cid2}/voice-dtmf", json={"digit": "3"}).json()
    assert res3["ok"] is True
    assert res3["action"] == "connect_ops"
    assert len(tms.writes) == 1  # Press 3 does not write to TMS