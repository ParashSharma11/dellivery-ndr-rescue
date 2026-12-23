"""SQLite persistence for shipments, conversations, messages, timelines, and idempotency."""

from __future__ import annotations

from datetime import datetime, timezone
import json
import sqlite3
import statistics
import threading
from typing import Any, Dict, List, Optional


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


class Database:
    """Thread-safe SQLite wrapper using WAL mode for concurrent API & ops access."""

    def __init__(self, db_path: str = "ndr_rescue.db") -> None:
        self.db_path = db_path
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(db_path, check_same_thread=False, timeout=15.0)
        self._conn.row_factory = sqlite3.Row
        with self._lock:
            self._conn.execute("PRAGMA journal_mode=WAL;")
            self._conn.execute("PRAGMA foreign_keys=ON;")
            self._init_schema()

    def _init_schema(self) -> None:
        self._conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS shipments (
                awb TEXT PRIMARY KEY,
                ndr_id TEXT,
                brand TEXT,
                reason_code TEXT,
                courier_remark TEXT,
                attempt_no INTEGER DEFAULT 1,
                attempted_at TEXT,
                payment_mode TEXT DEFAULT 'COD',
                cod_amount REAL DEFAULT 0,
                customer_name TEXT,
                customer_phone TEXT,
                preferred_language TEXT,
                address_line1 TEXT,
                address_landmark TEXT,
                address_city TEXT,
                address_pincode TEXT,
                items_json TEXT,
                status TEXT DEFAULT 'NDR_OPEN',
                outcome TEXT,
                opted_out INTEGER DEFAULT 0,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                resolved_at TEXT
            );

            CREATE TABLE IF NOT EXISTS conversations (
                conversation_id TEXT PRIMARY KEY,
                awb TEXT NOT NULL,
                tms_api_key TEXT,
                language TEXT DEFAULT 'en',
                state TEXT DEFAULT 'OPEN',
                pending_action_json TEXT,
                human_takeover INTEGER DEFAULT 0,
                reminder_sent INTEGER DEFAULT 0,
                voice_call_triggered INTEGER DEFAULT 0,
                abuse_count INTEGER DEFAULT 0,
                llm_input_tokens INTEGER DEFAULT 0,
                llm_output_tokens INTEGER DEFAULT 0,
                estimated_cost_inr REAL DEFAULT 0.0,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                FOREIGN KEY (awb) REFERENCES shipments(awb)
            );

            CREATE TABLE IF NOT EXISTS messages (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                conversation_id TEXT NOT NULL,
                awb TEXT NOT NULL,
                sender TEXT NOT NULL,
                text TEXT NOT NULL,
                masked_text TEXT,
                created_at TEXT NOT NULL,
                FOREIGN KEY (conversation_id) REFERENCES conversations(conversation_id)
            );

            CREATE TABLE IF NOT EXISTS timeline_events (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                awb TEXT NOT NULL,
                event_type TEXT NOT NULL,
                actor TEXT NOT NULL,
                detail_json TEXT,
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS idempotency_records (
                idempotency_key TEXT PRIMARY KEY,
                awb TEXT NOT NULL,
                action TEXT NOT NULL,
                payload_json TEXT NOT NULL,
                status TEXT NOT NULL,
                response_json TEXT,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );

            CREATE INDEX IF NOT EXISTS idx_timeline_awb ON timeline_events(awb, id);
            CREATE INDEX IF NOT EXISTS idx_messages_conv ON messages(conversation_id, id);
            CREATE INDEX IF NOT EXISTS idx_conv_awb ON conversations(awb);
            """
        )
        self._conn.commit()

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    # --- Shipments ---

    def upsert_shipment(self, ndr: Dict[str, Any]) -> Dict[str, Any]:
        now = utc_now_iso()
        customer = ndr.get("customer") or {}
        address = ndr.get("address") or {}
        awb = ndr["awb"]

        with self._lock:
            existing = self._conn.execute(
                "SELECT awb, status, outcome, opted_out, created_at, resolved_at FROM shipments WHERE awb = ?",
                (awb,),
            ).fetchone()

            if existing:
                self._conn.execute(
                    """
                    UPDATE shipments
                    SET ndr_id = COALESCE(?, ndr_id),
                        brand = COALESCE(?, brand),
                        reason_code = COALESCE(?, reason_code),
                        courier_remark = COALESCE(?, courier_remark),
                        attempt_no = COALESCE(?, attempt_no),
                        attempted_at = COALESCE(?, attempted_at),
                        payment_mode = COALESCE(?, payment_mode),
                        cod_amount = COALESCE(?, cod_amount),
                        customer_name = COALESCE(?, customer_name),
                        customer_phone = COALESCE(?, customer_phone),
                        preferred_language = COALESCE(?, preferred_language),
                        address_line1 = COALESCE(?, address_line1),
                        address_landmark = COALESCE(?, address_landmark),
                        address_city = COALESCE(?, address_city),
                        address_pincode = COALESCE(?, address_pincode),
                        items_json = COALESCE(?, items_json),
                        updated_at = ?
                    WHERE awb = ?
                    """,
                    (
                        ndr.get("ndr_id"),
                        ndr.get("brand"),
                        ndr.get("reason_code"),
                        ndr.get("courier_remark"),
                        ndr.get("attempt_no"),
                        ndr.get("attempted_at"),
                        ndr.get("payment_mode"),
                        ndr.get("cod_amount"),
                        customer.get("name"),
                        customer.get("phone"),
                        customer.get("preferred_language"),
                        address.get("line1"),
                        address.get("landmark"),
                        address.get("city"),
                        address.get("pincode"),
                        json.dumps(ndr.get("items")) if ndr.get("items") is not None else None,
                        now,
                        awb,
                    ),
                )
            else:
                self._conn.execute(
                    """
                    INSERT INTO shipments (
                        awb, ndr_id, brand, reason_code, courier_remark, attempt_no, attempted_at,
                        payment_mode, cod_amount, customer_name, customer_phone, preferred_language,
                        address_line1, address_landmark, address_city, address_pincode, items_json,
                        status, opted_out, created_at, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        awb,
                        ndr.get("ndr_id"),
                        ndr.get("brand"),
                        ndr.get("reason_code"),
                        ndr.get("courier_remark"),
                        ndr.get("attempt_no", 1),
                        ndr.get("attempted_at"),
                        ndr.get("payment_mode", "COD"),
                        ndr.get("cod_amount", 0),
                        customer.get("name"),
                        customer.get("phone"),
                        customer.get("preferred_language"),
                        address.get("line1"),
                        address.get("landmark"),
                        address.get("city"),
                        address.get("pincode"),
                        json.dumps(ndr.get("items") or []),
                        "NDR_OPEN",
                        1 if ndr.get("opted_out") else 0,
                        now,
                        now,
                    ),
                )
            self._conn.commit()
        return self.get_shipment(awb) or {}

    def update_shipment_outcome(
        self,
        awb: str,
        status: str,
        outcome: Optional[str] = None,
        opted_out: Optional[bool] = None,
        resolved: bool = False,
        address_patch: Optional[Dict[str, str]] = None,
        payment_mode: Optional[str] = None,
    ) -> None:
        now = utc_now_iso()
        with self._lock:
            fields = ["status = ?", "updated_at = ?"]
            params: List[Any] = [status, now]
            if outcome is not None:
                fields.append("outcome = ?")
                params.append(outcome)
            if opted_out is not None:
                fields.append("opted_out = ?")
                params.append(1 if opted_out else 0)
            if resolved:
                fields.append("resolved_at = COALESCE(resolved_at, ?)")
                params.append(now)
            if payment_mode:
                fields.append("payment_mode = ?")
                params.append(payment_mode)
            if address_patch:
                for col, key in (
                    ("address_line1", "line1"),
                    ("address_landmark", "landmark"),
                    ("address_city", "city"),
                    ("address_pincode", "pincode"),
                ):
                    if address_patch.get(key):
                        fields.append(f"{col} = ?")
                        params.append(address_patch[key])

            params.append(awb)
            self._conn.execute(f"UPDATE shipments SET {', '.join(fields)} WHERE awb = ?", params)
            self._conn.commit()

    def get_shipment(self, awb: str) -> Optional[Dict[str, Any]]:
        with self._lock:
            row = self._conn.execute("SELECT * FROM shipments WHERE awb = ?", (awb,)).fetchone()
        return dict(row) if row else None

    def list_shipments(
        self,
        status: Optional[str] = None,
        brand: Optional[str] = None,
        reason_code: Optional[str] = None,
        search: Optional[str] = None,
        limit: int = 100,
    ) -> List[Dict[str, Any]]:
        clauses: List[str] = []
        params: List[Any] = []
        if status:
            clauses.append("status = ?")
            params.append(status)
        if brand:
            clauses.append("brand = ?")
            params.append(brand)
        if reason_code:
            clauses.append("reason_code = ?")
            params.append(reason_code)
        if search:
            clauses.append("(awb LIKE ? OR ndr_id LIKE ? OR brand LIKE ?)")
            like = f"%{search}%"
            params.extend([like, like, like])

        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        sql = f"SELECT * FROM shipments {where} ORDER BY updated_at DESC LIMIT ?"
        params.append(limit)
        with self._lock:
            rows = self._conn.execute(sql, params).fetchall()
        return [dict(r) for r in rows]

    # --- Timeline (M4) ---

    def add_timeline_event(
        self,
        awb: str,
        event_type: str,
        detail: Optional[Dict[str, Any]] = None,
        actor: str = "system",
    ) -> int:
        now = utc_now_iso()
        with self._lock:
            cur = self._conn.execute(
                """
                INSERT INTO timeline_events (awb, event_type, actor, detail_json, created_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (awb, event_type, actor, json.dumps(detail or {}, ensure_ascii=False), now),
            )
            self._conn.commit()
            return int(cur.lastrowid)

    def get_timeline(self, awb: str) -> List[Dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT id, awb, event_type, actor, detail_json, created_at FROM timeline_events WHERE awb = ? ORDER BY id ASC",
                (awb,),
            ).fetchall()
        out = []
        for r in rows:
            item = dict(r)
            item["detail"] = json.loads(item.pop("detail_json") or "{}")
            out.append(item)
        return out

    # --- Conversations & Messages ---

    def create_conversation(
        self,
        conversation_id: str,
        awb: str,
        language: str = "en",
        tms_api_key: Optional[str] = None,
    ) -> Dict[str, Any]:
        now = utc_now_iso()
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO conversations (
                    conversation_id, awb, tms_api_key, language, state, created_at, updated_at
                ) VALUES (?, ?, ?, ?, 'OPEN', ?, ?)
                """,
                (conversation_id, awb, tms_api_key, language, now, now),
            )
            self._conn.commit()
        return self.get_conversation(conversation_id) or {}

    def get_conversation(self, conversation_id: str) -> Optional[Dict[str, Any]]:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM conversations WHERE conversation_id = ?", (conversation_id,)
            ).fetchone()
        if not row:
            return None
        d = dict(row)
        d["pending_action"] = json.loads(d.pop("pending_action_json") or "null")
        return d

    def get_conversation_by_awb(self, awb: str) -> Optional[Dict[str, Any]]:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM conversations WHERE awb = ? ORDER BY created_at DESC LIMIT 1", (awb,)
            ).fetchone()
        if not row:
            return None
        d = dict(row)
        d["pending_action"] = json.loads(d.pop("pending_action_json") or "null")
        return d

    def update_conversation(self, conversation_id: str, **updates: Any) -> None:
        if not updates:
            return
        now = utc_now_iso()
        fields = ["updated_at = ?"]
        params: List[Any] = [now]
        for key, value in updates.items():
            if key == "pending_action":
                fields.append("pending_action_json = ?")
                params.append(json.dumps(value, ensure_ascii=False) if value is not None else None)
            else:
                fields.append(f"{key} = ?")
                params.append(value)
        params.append(conversation_id)
        with self._lock:
            self._conn.execute(
                f"UPDATE conversations SET {', '.join(fields)} WHERE conversation_id = ?", params
            )
            self._conn.commit()

    def add_message(
        self,
        conversation_id: str,
        awb: str,
        sender: str,
        text: str,
        masked_text: Optional[str] = None,
    ) -> int:
        now = utc_now_iso()
        with self._lock:
            cur = self._conn.execute(
                """
                INSERT INTO messages (conversation_id, awb, sender, text, masked_text, created_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (conversation_id, awb, sender, text, masked_text or text, now),
            )
            self._conn.commit()
            return int(cur.lastrowid)

    def get_messages(self, conversation_id: str) -> List[Dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT id, conversation_id, awb, sender, text, masked_text, created_at FROM messages WHERE conversation_id = ? ORDER BY id ASC",
                (conversation_id,),
            ).fetchall()
        return [dict(r) for r in rows]

    # --- Idempotency Audit Log ---

    def record_idempotency(
        self,
        idempotency_key: str,
        awb: str,
        action: str,
        payload: Dict[str, Any],
        status: str,
        response: Optional[Dict[str, Any]] = None,
    ) -> None:
        now = utc_now_iso()
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO idempotency_records (
                    idempotency_key, awb, action, payload_json, status, response_json, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(idempotency_key) DO UPDATE SET
                    status = excluded.status,
                    response_json = excluded.response_json,
                    updated_at = excluded.updated_at
                """,
                (
                    idempotency_key,
                    awb,
                    action,
                    json.dumps(payload, sort_keys=True),
                    status,
                    json.dumps(response) if response is not None else None,
                    now,
                    now,
                ),
            )
            self._conn.commit()

    # --- Live Ops Metrics (M5) ---

    def get_metrics(self) -> Dict[str, Any]:
        with self._lock:
            total_ndrs = self._conn.execute("SELECT COUNT(*) FROM shipments").fetchone()[0]
            contacted = self._conn.execute("SELECT COUNT(DISTINCT awb) FROM conversations").fetchone()[0]
            resolved_rows = self._conn.execute(
                "SELECT outcome, created_at, resolved_at FROM shipments WHERE resolved_at IS NOT NULL"
            ).fetchall()
            active_takeovers = self._conn.execute(
                "SELECT COUNT(*) FROM conversations WHERE human_takeover = 1"
            ).fetchone()[0]
            total_cost = self._conn.execute(
                "SELECT COALESCE(SUM(estimated_cost_inr), 0.0) FROM conversations"
            ).fetchone()[0]

        rescued_outcomes = {"reattempt", "address_update", "prepaid"}
        rescued = sum(1 for r in resolved_rows if r["outcome"] in rescued_outcomes)
        rto_confirmed = sum(1 for r in resolved_rows if r["outcome"] == "rto")
        opted_out = sum(1 for r in resolved_rows if r["outcome"] == "opt_out")

        durations = []
        for r in resolved_rows:
            try:
                t0 = datetime.fromisoformat(r["created_at"].replace("Z", "+00:00"))
                t1 = datetime.fromisoformat(r["resolved_at"].replace("Z", "+00:00"))
                durations.append(max(0.0, (t1 - t0).total_seconds()))
            except Exception:
                continue

        median_sec = round(statistics.median(durations), 2) if durations else 0.0
        rescued_pct = round((rescued / contacted) * 100.0, 2) if contacted else 0.0
        cost_per_rescued = round(total_cost / rescued, 4) if rescued else 0.0

        return {
            "total_ndrs": total_ndrs,
            "contacted": contacted,
            "resolved": len(resolved_rows),
            "rescued": rescued,
            "rescued_pct": rescued_pct,
            "rto_confirmed": rto_confirmed,
            "opted_out": opted_out,
            "human_takeover_active": active_takeovers,
            "median_time_to_resolve_sec": median_sec,
            "total_llm_cost_inr": round(float(total_cost), 4),
            "cost_per_rescued_inr": cost_per_rescued,
        }