"""FastAPI application: Eval hooks, TMS sync/webhooks, Ops Console API, and Voice fallback."""

from __future__ import annotations

from contextlib import asynccontextmanager
import logging
import os
from pathlib import Path
import threading
from typing import Any, Callable, Dict, Optional
import uuid

from fastapi import FastAPI, Header, HTTPException, Query
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from app.agent import GeminiKeyPool, NDRAgent
from app.brand_config import get_brand_config, list_brand_configs, update_brand_config
from app.config import Settings, load_settings
from app.db import Database
from app.tms_client import TMSClient, TMSClientError

logger = logging.getLogger(__name__)


# --- Request Models ---

class EvalStartRequest(BaseModel):
    awb: Optional[str] = None
    ndr_id: Optional[str] = None
    brand: Optional[str] = None
    reason_code: Optional[str] = None
    language: Optional[str] = None
    preferred_language: Optional[str] = None
    customer_name: Optional[str] = None
    customer_phone: Optional[str] = None
    city: Optional[str] = None
    cod_amount: Optional[float] = 0
    tms_api_key: Optional[str] = None
    ndr: Optional[Dict[str, Any]] = None


class EvalMessageRequest(BaseModel):
    text: Optional[str] = None
    message: Optional[str] = None
    content: Optional[str] = None

    def get_text(self) -> str:
        val = self.text if self.text is not None else (self.message if self.message is not None else self.content)
        return (val or "").strip()


class TakeoverRequest(BaseModel):
    human_takeover: bool = True
    operator_name: str = "Ops Desk"


class OpsReplyRequest(BaseModel):
    text: str = Field(..., min_length=1)
    operator_name: str = "Ops Desk"


class SimulatorStartRequest(BaseModel):
    reason_code: str = "CUSTOMER_NOT_REACHABLE"
    language: str = "en"
    customer_name: str = "Demo Customer"


class SyncRequest(BaseModel):
    status: str = "open"
    max_pages: int = 2


# --- App Factory (Clean DI for both Production & Pytest) ---

def create_app(
    settings: Optional[Settings] = None,
    db: Optional[Database] = None,
    tms_client_factory: Optional[Callable[[Optional[str]], Any]] = None,
    use_llm_polish: bool = True,
) -> FastAPI:
    cfg = settings or load_settings()
    database = db or Database(cfg.database_path)
    llm_pool = GeminiKeyPool(cfg.gemini_api_keys, model=cfg.gemini_model)
    sync_lock = threading.Lock()

    def default_tms_factory(override_key: Optional[str] = None) -> TMSClient:
        key = (override_key or cfg.tms_api_key).strip()
        if not key:
            raise HTTPException(status_code=500, detail="TMS_API_KEY is not configured.")
        return TMSClient(api_key=key, base_url=cfg.tms_base_url, db=database)

    factory = tms_client_factory or default_tms_factory
    agent = NDRAgent(db=database, tms_client_factory=factory, llm_pool=llm_pool, use_llm_polish=use_llm_polish)

    def _run_tms_sync(status: str = "open", max_pages: int = 2, source: str = "tms_poll") -> Dict[str, int]:
        with sync_lock:
            client = factory(None)
            ingested = 0
            started = 0
            for ndr in client.iter_ndrs(status=status, per_page=50, max_pages=max_pages):
                existed = database.get_shipment(ndr["awb"]) is not None
                shipment = database.upsert_shipment(ndr)
                ingested += 1
                if not existed:
                    database.add_timeline_event(
                        shipment["awb"], "NDR_INGESTED", {"source": source, "ndr_id": ndr.get("ndr_id")}, actor="system"
                    )
                if not database.get_conversation_by_awb(shipment["awb"]):
                    conv_id = f"conv_{uuid.uuid4().hex[:12]}"
                    agent.start_conversation(conv_id, shipment)
                    started += 1
            return {"ingested": ingested, "conversations_started": started}

    def _startup_auto_sync() -> None:
        try:
            if not database.list_shipments(limit=1):
                res = _run_tms_sync(status="open", max_pages=1, source="startup_auto_sync")
                logger.info(
                    "Production startup auto-sync complete: ingested=%s, conversations_started=%s",
                    res["ingested"],
                    res["conversations_started"],
                )
        except Exception as exc:
            logger.warning("Production startup auto-sync skipped due to error: %s", exc)

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        is_prod = (
            os.getenv("APP_ENV", "").strip().lower() == "production"
            or os.getenv("RENDER", "").strip().lower() == "true"
        )
        if is_prod and tms_client_factory is None and bool((cfg.tms_api_key or "").strip()):
            threading.Thread(target=_startup_auto_sync, name="tms-startup-sync", daemon=True).start()
        yield

    app = FastAPI(
        title="Dellivery NDR Rescue",
        description="Fault-tolerant TMS integration, multilingual AI WhatsApp rescue agent, and Ops Console.",
        version="1.0.0",
        lifespan=lifespan,
    )
    app.state.settings = cfg
    app.state.db = database
    app.state.agent = agent
    app.state.tms_factory = factory

    # --- Health & Root ---

    @app.get("/health")
    def health() -> Dict[str, Any]:
        return {
            "status": "ok",
            "model": cfg.gemini_model,
            "eval_hooks_enabled": cfg.enable_eval_hooks,
            "metrics": database.get_metrics(),
        }

    @app.get("/", response_class=HTMLResponse)
    def root_ui() -> HTMLResponse:
        ui_file = Path(__file__).resolve().parent / "static" / "index.html"
        if ui_file.exists():
            return HTMLResponse(ui_file.read_text(encoding="utf-8"))
        return HTMLResponse(
            "<h1>Dellivery NDR Rescue Backend Online</h1>"
            "<p>Ops Console UI arrives in Stage 4. Visit <a href='/docs'>/docs</a> for live API endpoints.</p>"
        )

    # --- Automated Evaluation Hooks (Required by Rubric) ---

    @app.post("/api/eval/conversations")
    def eval_start_conversation(
        body: EvalStartRequest,
        x_tms_api_key: Optional[str] = Header(default=None),
    ) -> Dict[str, Any]:
        if not cfg.enable_eval_hooks:
            raise HTTPException(status_code=403, detail="Evaluation hooks are disabled.")

        tms_key = body.tms_api_key or x_tms_api_key or cfg.tms_api_key
        ndr_record: Optional[Dict[str, Any]] = dict(body.ndr) if body.ndr else None

        # Fetch authoritative NDR details from TMS when AWB is supplied
        awb = body.awb or (ndr_record.get("awb") if ndr_record else None)
        if awb and not ndr_record and tms_key:
            try:
                client = factory(tms_key)
                fetched = client.get_ndr_by_awb(awb)
                if fetched:
                    ndr_record = fetched
                else:
                    shp = client.get_shipment(awb)
                    ndr_record = {
                        "awb": awb,
                        "brand": shp.get("brand"),
                        "reason_code": body.reason_code or "CUSTOMER_NOT_REACHABLE",
                        "payment_mode": shp.get("payment_mode", "COD"),
                        "cod_amount": shp.get("cod_amount", 0),
                        "address": shp.get("address") or {},
                        "customer": {"name": body.customer_name, "preferred_language": body.language or body.preferred_language},
                    }
            except TMSClientError:
                pass

        if not ndr_record:
            awb = awb or f"DLVEVAL{uuid.uuid4().hex[:8].upper()}"
            ndr_record = {
                "ndr_id": body.ndr_id or f"NDREVAL{uuid.uuid4().hex[:6].upper()}",
                "awb": awb,
                "brand": body.brand or "Wakefit",
                "reason_code": body.reason_code or "CUSTOMER_NOT_REACHABLE",
                "payment_mode": "COD",
                "cod_amount": body.cod_amount or 499,
                "customer": {
                    "name": body.customer_name or "Customer",
                    "phone": body.customer_phone,
                    "preferred_language": body.language or body.preferred_language,
                },
                "address": {"city": body.city or "Mumbai"},
            }
        else:
            if body.reason_code and not ndr_record.get("reason_code"):
                ndr_record["reason_code"] = body.reason_code
            if body.brand and not ndr_record.get("brand"):
                ndr_record["brand"] = body.brand

        shipment = database.upsert_shipment(ndr_record)
        database.add_timeline_event(
            shipment["awb"],
            "NDR_INGESTED",
            {"source": "eval_hook", "reason_code": shipment.get("reason_code")},
            actor="system",
        )
        conv_id = f"conv_{uuid.uuid4().hex[:12]}"
        lang = body.language or body.preferred_language or shipment.get("preferred_language") or "en"
        return agent.start_conversation(conv_id, shipment, language=lang, tms_api_key=tms_key)

    @app.post("/api/eval/conversations/{conversation_id}/messages")
    def eval_send_message(conversation_id: str, body: EvalMessageRequest) -> Dict[str, Any]:
        if not cfg.enable_eval_hooks:
            raise HTTPException(status_code=403, detail="Evaluation hooks are disabled.")
        if not database.get_conversation(conversation_id):
            raise HTTPException(status_code=404, detail="Conversation not found.")
        return agent.handle_customer_message(conversation_id, body.get_text())

    @app.post("/api/eval/conversations/{conversation_id}/remind")
    def eval_trigger_reminder(conversation_id: str) -> Dict[str, Any]:
        if not database.get_conversation(conversation_id):
            raise HTTPException(status_code=404, detail="Conversation not found.")
        return agent.send_reminder(conversation_id)

    # --- TMS Polling Sync & Webhook Receiver (M2) ---

    @app.post("/api/tms/sync")
    def sync_tms_ndrs(body: SyncRequest) -> Dict[str, Any]:
        return _run_tms_sync(status=body.status, max_pages=body.max_pages, source="tms_poll")

    @app.post("/api/webhooks/tms")
    def receive_tms_webhook(payload: Dict[str, Any]) -> Dict[str, Any]:
        ndr = payload.get("data") if isinstance(payload.get("data"), dict) else payload
        if not ndr.get("awb"):
            raise HTTPException(status_code=400, detail="Webhook payload missing 'awb'.")
        shipment = database.upsert_shipment(ndr)
        database.add_timeline_event(shipment["awb"], "NDR_WEBHOOK_RECEIVED", {"ndr_id": ndr.get("ndr_id")}, actor="tms")
        conv = database.get_conversation_by_awb(shipment["awb"])
        if not conv:
            conv_id = f"conv_{uuid.uuid4().hex[:12]}"
            agent.start_conversation(conv_id, shipment)
        return {"ok": True, "awb": shipment["awb"]}

    # --- Ops Console, Simulator & Outbound Voice Fallback APIs (M5 + Bonus #3) ---

    @app.get("/api/metrics")
    def get_metrics() -> Dict[str, Any]:
        return database.get_metrics()

    @app.get("/api/brands")
    def get_brands() -> Dict[str, Any]:
        return {"brands": list_brand_configs()}

    @app.put("/api/brands/{brand_name}")
    def edit_brand_config(brand_name: str, patch: Dict[str, Any]) -> Dict[str, Any]:
        return {"brand": update_brand_config(brand_name, patch)}

    @app.post("/api/conversations/{conversation_id}/voice-dtmf")
    def handle_voice_dtmf(conversation_id: str, payload: Dict[str, Any]) -> Dict[str, Any]:
        digit = str(payload.get("digit", "")).strip()
        if digit not in ("1", "2", "3"):
            raise HTTPException(status_code=400, detail="Invalid IVR digit. Expected '1', '2', or '3'.")
        try:
            return agent.handle_ivr_dtmf(conversation_id, digit)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))
        except RuntimeError as exc:
            raise HTTPException(status_code=502, detail=str(exc))

    @app.get("/api/shipments")
    def list_shipments(
        status: Optional[str] = Query(default=None),
        brand: Optional[str] = Query(default=None),
        reason_code: Optional[str] = Query(default=None),
        search: Optional[str] = Query(default=None),
        limit: int = Query(default=100, ge=1, le=500),
    ) -> Dict[str, Any]:
        items = database.list_shipments(status=status, brand=brand, reason_code=reason_code, search=search, limit=limit)
        enriched = []
        for s in items:
            conv = database.get_conversation_by_awb(s["awb"])
            # Mask customer phone in list view for privacy hygiene
            phone = s.get("customer_phone") or ""
            s["customer_phone_masked"] = f"******{phone[-4:]}" if len(phone) >= 4 else "****"
            s.pop("customer_phone", None)
            s["conversation_id"] = conv["conversation_id"] if conv else None
            s["conversation_state"] = conv["state"] if conv else None
            s["human_takeover"] = bool(conv["human_takeover"]) if conv else False
            s["language"] = conv["language"] if conv else (s.get("preferred_language") or "en")
            enriched.append(s)
        return {"items": enriched, "count": len(enriched)}

    @app.get("/api/shipments/{awb}")
    def get_shipment_detail(awb: str) -> Dict[str, Any]:
        shipment = database.get_shipment(awb)
        if not shipment:
            raise HTTPException(status_code=404, detail="Shipment not found.")
        phone = shipment.get("customer_phone") or ""
        shipment["customer_phone_masked"] = f"******{phone[-4:]}" if len(phone) >= 4 else "****"
        shipment.pop("customer_phone", None)

        conv = database.get_conversation_by_awb(awb)
        messages = database.get_messages(conv["conversation_id"]) if conv else []
        timeline = database.get_timeline(awb)
        return {
            "shipment": shipment,
            "brand_config": get_brand_config(shipment.get("brand")).__dict__,
            "conversation": conv,
            "messages": messages,
            "timeline": timeline,
        }

    @app.post("/api/conversations/{conversation_id}/takeover")
    def toggle_human_takeover(conversation_id: str, body: TakeoverRequest) -> Dict[str, Any]:
        conv = database.get_conversation(conversation_id)
        if not conv:
            raise HTTPException(status_code=404, detail="Conversation not found.")
        database.update_conversation(conversation_id, human_takeover=1 if body.human_takeover else 0)
        database.add_timeline_event(
            conv["awb"],
            "HUMAN_TAKEOVER_ENABLED" if body.human_takeover else "HUMAN_TAKEOVER_RELEASED",
            {"operator": body.operator_name, "conversation_id": conversation_id},
            actor="ops",
        )
        return {"conversation_id": conversation_id, "human_takeover": body.human_takeover}

    @app.post("/api/conversations/{conversation_id}/ops-reply")
    def send_ops_reply(conversation_id: str, body: OpsReplyRequest) -> Dict[str, Any]:
        conv = database.get_conversation(conversation_id)
        if not conv:
            raise HTTPException(status_code=404, detail="Conversation not found.")
        database.update_conversation(conversation_id, human_takeover=1)
        database.add_message(conversation_id, conv["awb"], "ops", body.text, masked_text=body.text)
        database.add_timeline_event(
            conv["awb"],
            "OPS_MESSAGE_SENT",
            {"operator": body.operator_name, "conversation_id": conversation_id},
            actor="ops",
        )
        return {"ok": True, "conversation_id": conversation_id, "sender": "ops", "text": body.text}

    @app.post("/api/conversations/{conversation_id}/voice-fallback")
    def trigger_voice_fallback(conversation_id: str) -> Dict[str, Any]:
        """Bonus #3: Outbound automated voice call fallback for chat non-responders."""
        conv = database.get_conversation(conversation_id)
        if not conv:
            raise HTTPException(status_code=404, detail="Conversation not found.")
        shipment = database.get_shipment(conv["awb"]) or {}
        if shipment.get("opted_out") or conv["state"] == "OPTED_OUT":
            raise HTTPException(status_code=400, detail="Cannot call opted-out customer.")

        lang = conv.get("language") or "en"
        brand = shipment.get("brand") or "Dellivery"
        awb = conv["awb"]
        script = {
            "en": f"Hello, this is Dellivery calling about your {brand} order {awb}. Press 1 to reschedule delivery for tomorrow morning, Press 2 for tomorrow evening, or Press 3 to speak with our support desk.",
            "hinglish": f"Namaste, yeh Dellivery se automated call hai aapke {brand} order {awb} ke liye. Kal subah delivery ke liye 1 dabayein, kal shaam ke liye 2 dabayein, ya ops team se baat karne ke liye 3 dabayein.",
            "hi": f"नमस्ते, यह डेलिवरी की ओर से आपके {brand} ऑर्डर {awb} के लिए कॉल है। कल सुबह डिलीवरी के लिए 1 दबाएं, कल शाम के लिए 2 दबाएं, या सहायता डेस्क के लिए 3 दबाएं।",
            "ta": f"வணக்கம், உங்கள் {brand} ஆர்டர் {awb} குறித்து டெலிவரி அழைப்பு. நாளை காலை டெலிவரிக்கு 1 அழுத்தவும், நாளை மாலைக்கு 2 அழுத்தவும், அல்லது உதவி மையத்திற்கு 3 அழுத்தவும்.",
        }.get(lang, "")

        database.update_conversation(conversation_id, voice_call_triggered=1)
        database.add_timeline_event(
            awb,
            "OUTBOUND_VOICE_FALLBACK_TRIGGERED",
            {"conversation_id": conversation_id, "language": lang, "ivr_options": ["1:tomorrow_morning", "2:tomorrow_evening", "3:ops_desk"]},
            actor="voice_bot",
        )
        return {"ok": True, "awb": awb, "conversation_id": conversation_id, "language": lang, "voice_script": script}

    @app.post("/api/simulator/start")
    def start_live_sandbox_demo(body: SimulatorStartRequest) -> Dict[str, Any]:
        """Create a real fresh NDR in Dellivery's live TMS sandbox and open a live chat."""
        client = factory(None)
        ndr = client.create_sandbox_ndr(body.reason_code, body.language, body.customer_name)
        shipment = database.upsert_shipment(ndr)
        database.add_timeline_event(
            shipment["awb"],
            "NDR_INGESTED",
            {"source": "sandbox_simulator", "ndr_id": ndr.get("ndr_id"), "reason_code": body.reason_code},
            actor="system",
        )
        conv_id = f"conv_{uuid.uuid4().hex[:12]}"
        started = agent.start_conversation(conv_id, shipment, language=body.language)
        return {"shipment": shipment, **started}

    return app


app = create_app()