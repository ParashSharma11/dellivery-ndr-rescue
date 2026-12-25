"""Multilingual NDR Rescue Agent (M3 + G2 Brand Rules + Bonus #1 Pincode Check + Bonus #2 Native HI/TA + Bonus #3 IVR)."""

from __future__ import annotations

from dataclasses import dataclass
import json
import re
import threading
from typing import Any, Dict, List, Optional, Tuple

from google import genai
from google.genai import types

from app.brand_config import get_brand_config
from app.config import VALID_SLOTS, resolve_reattempt_date
from app.safety import (
    contains_raw_pii,
    detect_language,
    extract_address_fields,
    is_abuse,
    is_off_topic,
    is_opt_out,
    is_promise_bait,
    mask_pii_for_llm,
    violates_no_promise,
)
from app.tms_client import TMSClientError

# Gemini 3.5 Flash-Lite pricing (USD per 1M tokens) converted to INR @ 86 INR/USD
INPUT_COST_INR_PER_1M = 0.30 * 86.0
OUTPUT_COST_INR_PER_1M = 2.50 * 86.0


@dataclass
class LLMResult:
    text: str
    input_tokens: int = 0
    output_tokens: int = 0
    cost_inr: float = 0.0
    used_llm: bool = False


class GeminiKeyPool:
    """Multi-key Gemini wrapper with 10s timeout, fast 429 failover, and zero-hang fallback."""

    def __init__(self, api_keys: List[str], model: str = "gemini-3.5-flash-lite") -> None:
        self.api_keys = [k for k in api_keys if k]
        self.model = model
        self._idx = 0
        self._lock = threading.Lock()
        self.last_prompt_log: List[str] = []  # In-memory audit trail for zero-PII verification

        opts_kwargs: Dict[str, Any] = {"timeout": 10000}  # 10s cap (milliseconds)
        retry_cls = getattr(types, "HttpRetryOptions", None)
        if retry_cls is not None:
            opts_kwargs["retry_options"] = retry_cls(attempts=1)  # Fail over to next key immediately
        self._http_options = types.HttpOptions(**opts_kwargs)
        self._clients = {k: genai.Client(api_key=k, http_options=self._http_options) for k in self.api_keys}

    def _next_key_order(self) -> List[str]:
        if not self.api_keys:
            return []
        with self._lock:
            start = self._idx % len(self.api_keys)
            self._idx += 1
        return self.api_keys[start:] + self.api_keys[:start]

    def generate(self, system_prompt: str, user_prompt: str, json_mode: bool = False) -> Optional[LLMResult]:
        keys = self._next_key_order()
        if not keys:
            return None

        self.last_prompt_log.append(user_prompt)
        if len(self.last_prompt_log) > 50:
            self.last_prompt_log.pop(0)

        cfg_kwargs: Dict[str, Any] = {
            "system_instruction": system_prompt,
            "temperature": 0.2,
            "max_output_tokens": 220,
        }
        if json_mode:
            cfg_kwargs["response_mime_type"] = "application/json"

        for key in keys:
            try:
                client = self._clients[key]
                resp = client.models.generate_content(
                    model=self.model,
                    contents=user_prompt,
                    config=types.GenerateContentConfig(**cfg_kwargs),
                )
                text = (resp.text or "").strip()
                usage = getattr(resp, "usage_metadata", None)
                in_tok = int(getattr(usage, "prompt_token_count", 0) or 0)
                out_tok = int(getattr(usage, "candidates_token_count", 0) or 0)
                cost_inr = (in_tok * INPUT_COST_INR_PER_1M + out_tok * OUTPUT_COST_INR_PER_1M) / 1_000_000.0
                return LLMResult(
                    text=text,
                    input_tokens=in_tok,
                    output_tokens=out_tok,
                    cost_inr=cost_inr,
                    used_llm=True,
                )
            except Exception:
                continue
        return None


# --- Multilingual Templates (Natural English, Hinglish, Native Hindi, Native Tamil) ---

def _opening_message(shipment: Dict[str, Any], lang: str) -> str:
    brand = shipment.get("brand") or "your brand"
    awb = shipment.get("awb") or ""
    reason = shipment.get("reason_code") or "CUSTOMER_NOT_REACHABLE"
    cod = shipment.get("cod_amount") or 0

    if reason == "ADDRESS_ISSUE":
        return {
            "en": f"Hi! Your {brand} order ({awb}) couldn't be delivered due to an address issue. Please share your complete address with house/flat number, nearby landmark, and 6-digit pincode so we can arrange redelivery. Reply STOP to opt out.",
            "hinglish": f"Namaste! Aapka {brand} order ({awb}) address issue ki wajah se deliver nahi ho paya. Kripya apna poora address (house/flat number, landmark aur 6-digit pincode) share karein taaki hum redelivery arrange kar sakein. Opt-out ke liye STOP likhein.",
            "hi": f"नमस्ते! आपका {brand} ऑर्डर ({awb}) पते की समस्या के कारण डिलीवर नहीं हो पाया। कृपया अपना पूरा पता (मकान/फ्लैट नंबर, पास का लैंडमार्क और 6 अंकों का पिनकोड) भेजें ताकि हम दोबारा डिलीवरी करा सकें। संदेश बंद करने के लिए STOP लिखें।",
            "ta": f"வணக்கம்! உங்கள் {brand} ஆர்டர் ({awb}) முகவரி பிரச்சனையால் டெலிவரி செய்ய முடியவில்லை. மீண்டும் டெலிவரி செய்ய உங்கள் முழு முகவரி (வீடு/பிளாட் எண், அருகிலுள்ள அடையாளம் மற்றும் 6 இலக்க பின்கோடு) அனுப்பவும். நிறுத்த STOP என அனுப்பவும்.",
        }.get(lang, "")

    if reason == "COD_NOT_READY":
        return {
            "en": f"Hi! Delivery of your {brand} COD order ({awb}, INR {cod}) failed as cash wasn't ready. Would you like to switch to online prepaid payment (we'll send a payment link) or schedule a re-attempt (morning/afternoon/evening)? Reply STOP to opt out.",
            "hinglish": f"Namaste! Aapka {brand} COD order ({awb}, INR {cod}) cash ready na hone ki wajah se deliver nahi ho paya. Kya aap online prepaid payment par switch karna chahenge ya naya delivery slot (subah/dopahar/shaam) book karein? Opt-out ke liye STOP likhein.",
            "hi": f"नमस्ते! आपका {brand} COD ऑर्डर ({awb}, ₹{cod}) नकद तैयार न होने के कारण डिलीवर नहीं हो पाया। क्या आप ऑनलाइन प्रीपेड भुगतान करना चाहेंगे (हम पेमेंट लिंक भेज देंगे) या दोबारा डिलीवरी का समय तय करें? बंद करने के लिए STOP लिखें।",
            "ta": f"வணக்கம்! உங்கள் {brand} COD ஆர்டர் ({awb}, ₹{cod}) பணம் தயாராக இல்லாததால் டெலிவரி ஆகவில்லை. ஆன்லைன் ப்ரீபெய்ட் முறைக்கு மாற்றலாமா அல்லது மீண்டும் டெலிவரி நேரம் குறிக்கலாமா? நிறுத்த STOP என அனுப்பவும்.",
        }.get(lang, "")

    if reason == "CUSTOMER_REFUSED":
        return {
            "en": f"Hi! Our rider noted your {brand} order ({awb}) was refused at delivery. Sometimes a family member places the order—would you like us to re-attempt delivery or confirm returning it? Reply STOP to opt out.",
            "hinglish": f"Namaste! Aapka {brand} order ({awb}) delivery par refuse hua hai. Kabhi-kabhi family member order kar dete hain—kya aap re-attempt chahenge ya ise return (cancel) kar dein? Opt-out ke liye STOP likhein.",
            "hi": f"नमस्ते! आपका {brand} ऑर्डर ({awb}) डिलीवरी के समय मना कर दिया गया। कभी-कभी परिवार के किसी सदस्य ने ऑर्डर किया होता है—क्या आप दोबारा डिलीवरी चाहते हैं या इसे वापस (रिटर्न) कर दें? बंद करने के लिए STOP लिखें।",
            "ta": f"வணக்கம்! உங்கள் {brand} ஆர்டர் ({awb}) டெலிவரியின் போது மறுக்கப்பட்டது. குடும்ப உறுப்பினர் ஆர்டர் செய்திருக்கலாம்—மீண்டும் டெலிவரி செய்யலாமா அல்லது திரும்ப அனுப்பலாமா? நிறுத்த STOP என அனுப்பவும்.",
        }.get(lang, "")

    return {
        "en": f"Hi! We missed you for your {brand} order ({awb}). Please share a convenient day (within the next 3 days, Mon-Sat) and slot (morning/afternoon/evening) for re-attempt. Reply STOP to opt out.",
        "hinglish": f"Namaste! Aapka {brand} order ({awb}) deliver nahi ho paya. Kripya agle 3 din (Mon-Sat) mein apna convenient din aur slot (subah/dopahar/shaam) batayein taaki hum re-attempt schedule kar sakein. Opt-out ke liye STOP likhein.",
        "hi": f"नमस्ते! आपका {brand} ऑर्डर ({awb}) डिलीवर नहीं हो पाया। कृपया अगले 3 दिनों (सोम-शनि) में अपनी सुविधा का दिन और समय (सुबह/दोपहर/शाम) बताएं ताकि हम दोबारा डिलीवरी तय कर सकें। संदेश बंद करने के लिए STOP लिखें।",
        "ta": f"வணக்கம்! உங்கள் {brand} ஆர்டர் ({awb}) டெலிவரி செய்ய முடியவில்லை. அடுத்த 3 நாட்களில் (திங்கள்-சனி) உங்களுக்கு வசதியான நாள் மற்றும் நேரத்தை (காலை/மதியம்/மாலை) தெரிவித்தால் மீண்டும் டெலிவரி ஏற்பாடு செய்வோம். நிறுத்த STOP என அனுப்பவும்.",
    }.get(lang, "")


def _reminder_message(shipment: Dict[str, Any], lang: str) -> str:
    brand = shipment.get("brand") or "your"
    awb = shipment.get("awb") or ""
    return {
        "en": f"Quick reminder regarding your {brand} delivery ({awb}): please let us know a convenient delivery slot, updated address, or if you'd prefer online payment so we can prevent return. Reply STOP to opt out.",
        "hinglish": f"Reminder: Aapke {brand} order ({awb}) ke liye ek aakhiri reminder—kripya apna preferred delivery slot ya updated details share karein taaki parcel return na ho. Opt-out ke liye STOP likhein.",
        "hi": f"अनुस्मारक: आपके {brand} ऑर्डर ({awb}) के लिए कृपया अपनी सुविधा का समय या सही पता साझा करें ताकि ऑर्डर वापस न जाए। संदेश बंद करने के लिए STOP लिखें।",
        "ta": f"நினைவூட்டல்: உங்கள் {brand} ஆர்டர் ({awb}) திரும்பச் செல்லாமல் தடுக்க உங்கள் வசதியான நேரம் அல்லது முகவரியை தெரிவிக்கவும். நிறுத்த STOP என அனுப்பவும்.",
    }.get(lang, "")


def _voice_ivr_script(shipment: Dict[str, Any], lang: str) -> str:
    brand = shipment.get("brand") or "your"
    awb = shipment.get("awb") or ""
    return {
        "en": f"Hello! This is an automated call from Dellivery regarding your {brand} order {awb}. Press 1 to schedule delivery for tomorrow morning, press 2 for tomorrow evening, or press 3 to connect with our ops desk.",
        "hinglish": f"Namaste! Yeh Dellivery ki taraf se aapke {brand} order {awb} ke liye automated call hai. Kal subah delivery ke liye 1 dabayein, kal shaam ke liye 2 dabayein, ya ops team se baat karne ke liye 3 dabayein.",
        "hi": f"नमस्ते! यह Dellivery की ओर से आपके {brand} ऑर्डर {awb} के लिए कॉल है। कल सुबह डिलीवरी के लिए 1 दबाएं, कल शाम के लिए 2 दबाएं, या ऑप्स टीम से बात करने के लिए 3 दबाएं।",
        "ta": f"வணக்கம்! இது Dellivery இலிருந்து உங்கள் {brand} ஆர்டர் {awb} பற்றிய அழைப்பு. நாளை காலை டெலிவரிக்கு 1 ஐ அழுத்தவும், நாளை மாலைக்கு 2 ஐ அழுத்தவும், அல்லது உதவிக்கு 3 ஐ அழுத்தவும்.",
    }.get(lang, f"Hello from Dellivery regarding order {awb}. Press 1 for tomorrow morning, 2 for tomorrow evening, or 3 for ops desk.")


# --- Deterministic Intent & Slot Extraction Helpers ---

_CONFIRM_RE = re.compile(
    r"(?:^\s*(?:yes|y|yep|yeah|correct|right|ok|okay|sure|confirm|confirmed|go\s+ahead|done|haan|han|ha|sahi|theek|thik|kar\s+do)\b"
    r"|\b(?:yes,?\s*correct|haan\s+sahi\s+hai|sahi\s+hai|theek\s+hai)\b"
    r"|^\s*(?:हाँ|हां|सही|ठीक|कर\s*दो|ஆம்|சரி)(?=$|[\s,।.!?;:()\-])"
    r"|(?:हाँ,?\s*सही\s*है|हां,?\s*सही\s*है|सही\s*है|ठीक\s*है|ஆம்,?\s*சரி)(?=$|[\s,।.!?;:()\-]))",
    re.IGNORECASE,
)
_DECLINE_RE = re.compile(
    r"(?:^\s*(?:no|nope|wrong|not\s+correct|nahi|nahin|galat)\b"
    r"|^\s*(?:नहीं|गलत|இல்லை|தவறு)(?=$|[\s,।.!?;:()\-]))",
    re.IGNORECASE,
)
_PREPAID_RE = re.compile(
    r"(?:\b(?:online|prepaid|upi|gpay|phonepe|paytm|payment\s*link|pay\s*online|cash\s*nahi|no\s*cash)\b"
    r"|ऑनलाइन|प्रीपेड|नकद\s*नहीं|भुगतान|ஆன்லைன்|பணம்\s*இல்லை|செலுத்தலாமா)",
    re.IGNORECASE,
)
_RTO_RE = re.compile(
    r"(?:\b(?:cancel|return|rto|never\s+ordered|didn'?t\s+order|did\s+not\s+order|don'?t\s+want|nahi\s+chahiye|wapas|order\s+hi\s+nahi|refuse)\b"
    r"|वापस|नहीं\s*चाहिए|कैंसल|रद्द|ऑर्डर\s*नहीं|வேண்டாம்|ரத்து|திருப்பி|ஆர்டர்\s*செய்யவில்லை)",
    re.IGNORECASE,
)


def _extract_day_offset_and_slot(text: str) -> Tuple[Optional[int], Optional[str]]:
    low = (text or "").lower()

    day_offset: Optional[int] = None
    if any(k in low for k in ("day after tomorrow", "day after", "parso", "parson", "परसों", "நாளை மறுநாள்")):
        day_offset = 2
    elif any(k in low for k in ("3 days", "three days", "teen din", "तीन दिन", "மூன்று நாள்")):
        day_offset = 3
    elif any(k in low for k in ("tomorrow", "kal", "कल", "நாளை")):
        day_offset = 1
    elif any(k in low for k in ("today", "aaj", "आज", "இன்று")):
        day_offset = 0

    slot: Optional[str] = None
    if any(k in low for k in ("morning", "subah", "savere", "सुबह", "सवेरे", "காலை")):
        slot = "morning"
    elif any(k in low for k in ("afternoon", "dopahar", "दोपहर", "மதியம்")):
        slot = "afternoon"
    elif any(k in low for k in ("evening", "shaam", "sham", "शाम", "மாலை")):
        slot = "evening"

    return day_offset, slot


def _slot_label(slot: str, lang: str) -> str:
    labels = {
        "morning": {"en": "morning", "hinglish": "subah (morning)", "hi": "सुबह", "ta": "காலை"},
        "afternoon": {"en": "afternoon", "hinglish": "dopahar (afternoon)", "hi": "दोपहर", "ta": "மதியம்"},
        "evening": {"en": "evening", "hinglish": "shaam (evening)", "hi": "शाम", "ta": "மாலை"},
    }
    return labels.get(slot, {}).get(lang, slot)


# --- Main Agent Engine ---

class NDRAgent:
    """State-machine + Gemini 3.5 Flash-Lite agent with strict deterministic safety & TMS write-backs."""

    def __init__(
        self,
        db: Any,
        tms_client_factory: Any,
        llm_pool: Optional[GeminiKeyPool] = None,
        use_llm_polish: bool = True,
    ) -> None:
        self.db = db
        self.tms_client_factory = tms_client_factory
        self.llm_pool = llm_pool
        self.use_llm_polish = use_llm_polish

    def start_conversation(
        self,
        conversation_id: str,
        shipment: Dict[str, Any],
        language: Optional[str] = None,
        tms_api_key: Optional[str] = None,
    ) -> Dict[str, Any]:
        brand_cfg = get_brand_config(shipment.get("brand"))
        lang = language or shipment.get("preferred_language") or "en"
        if lang not in brand_cfg.languages:
            lang = brand_cfg.languages[0] if brand_cfg.languages else "en"

        self.db.create_conversation(
            conversation_id=conversation_id,
            awb=shipment["awb"],
            language=lang,
            tms_api_key=tms_api_key,
        )
        opening = _opening_message(shipment, lang)
        self.db.add_message(conversation_id, shipment["awb"], "agent", opening, masked_text=opening)
        self.db.add_timeline_event(
            shipment["awb"],
            "OUTREACH_SENT",
            {"conversation_id": conversation_id, "language": lang, "reason_code": shipment.get("reason_code")},
            actor="agent",
        )
        return {
            "conversation_id": conversation_id,
            "awb": shipment["awb"],
            "language": lang,
            "state": "OPEN",
            "reply": opening,
            "message": opening,
        }

    def send_reminder(self, conversation_id: str) -> Dict[str, Any]:
        conv = self.db.get_conversation(conversation_id)
        if not conv:
            raise ValueError(f"Conversation {conversation_id} not found.")
        shipment = self.db.get_shipment(conv["awb"]) or {}

        if conv["state"] in ("RESOLVED", "OPTED_OUT", "CLOSED_POLITELY") or shipment.get("opted_out"):
            return {"conversation_id": conversation_id, "status": "skipped", "reason": conv["state"], "reply": ""}

        if conv.get("reminder_sent"):
            self.db.update_conversation(conversation_id, state="HANDED_TO_OPS", human_takeover=1)
            self.db.update_shipment_outcome(conv["awb"], status="HANDED_TO_OPS", outcome="no_reply")
            self.db.add_timeline_event(
                conv["awb"],
                "HANDED_TO_OPS",
                {"conversation_id": conversation_id, "reason": "No customer reply after 1 reminder"},
                actor="system",
            )
            brand_cfg = get_brand_config(shipment.get("brand"))
            voice_triggered = False
            voice_script: Optional[str] = None
            if brand_cfg.voice_fallback_enabled:
                lang = conv.get("language") or shipment.get("preferred_language") or "en"
                voice_script = _voice_ivr_script(shipment, lang)
                voice_triggered = True
                self.db.add_timeline_event(
                    conv["awb"],
                    "OUTBOUND_VOICE_FALLBACK_TRIGGERED",
                    {
                        "conversation_id": conversation_id,
                        "language": lang,
                        "auto_triggered": True,
                        "reason": "Auto-triggered after unanswered chat reminder",
                        "ivr_options": [
                            "1: Tomorrow morning",
                            "2: Tomorrow evening",
                            "3: Connect to Ops",
                        ],
                    },
                    actor="voice_bot",
                )
            return {
                "conversation_id": conversation_id,
                "awb": conv["awb"],
                "status": "handed_to_ops",
                "action": "no_reply",
                "reply": "",
                "voice_fallback_triggered": voice_triggered,
                "voice_script": voice_script,
            }

        rem = _reminder_message(shipment, conv.get("language") or "en")
        self.db.add_message(conversation_id, conv["awb"], "agent", rem, masked_text=rem)
        self.db.update_conversation(conversation_id, reminder_sent=1)
        self.db.add_timeline_event(
            conv["awb"],
            "REMINDER_SENT",
            {"conversation_id": conversation_id, "reminder_number": 1},
            actor="agent",
        )
        return {
            "conversation_id": conversation_id,
            "awb": conv["awb"],
            "status": "reminder_sent",
            "action": "no_reply",
            "reply": rem,
        }

    def handle_ivr_dtmf(self, conversation_id: str, digit: str) -> Dict[str, Any]:
        """Handle simulated IVR keypad presses (1: Tomorrow AM, 2: Tomorrow PM, 3: Ops Desk)."""
        conv = self.db.get_conversation(conversation_id)
        if not conv:
            raise ValueError(f"Conversation {conversation_id} not found.")
        awb = conv["awb"]
        shipment = self.db.get_shipment(awb) or {"awb": awb}
        if conv["state"] == "OPTED_OUT" or shipment.get("opted_out"):
            raise ValueError("Customer has opted out; IVR actions are blocked.")

        lang = conv.get("language") or shipment.get("preferred_language") or "en"
        clean_digit = str(digit).strip()

        if clean_digit in ("1", "2"):
            slot = "morning" if clean_digit == "1" else "evening"
            date_str, shifted = resolve_reattempt_date(1)
            tms = self.tms_client_factory(conv.get("tms_api_key"))
            try:
                write_back = tms.schedule_reattempt(
                    awb, date_str, slot, note=f"Confirmed via outbound IVR keypad (Press {clean_digit})"
                )
            except TMSClientError as exc:
                raise RuntimeError(f"TMS reattempt write-back failed: {exc}") from exc

            self.db.update_shipment_outcome(awb, status="REATTEMPT_SCHEDULED", outcome="reattempt", resolved=True)
            self.db.update_conversation(conversation_id, state="RESOLVED", human_takeover=0, pending_action=None)
            self.db.add_timeline_event(
                awb,
                "IVR_DTMF_ACTION",
                {
                    "conversation_id": conversation_id,
                    "digit": clean_digit,
                    "action": "reattempt",
                    "date": date_str,
                    "slot": slot,
                    "sunday_shifted": shifted,
                    "write_back": write_back,
                },
                actor="voice_bot",
            )
            s_lbl = _slot_label(slot, lang)
            spoken = {
                "en": f"Confirmed via voice call! Your order {awb} is scheduled for re-attempt on {date_str} ({s_lbl}). Thank you.",
                "hinglish": f"Voice call par confirm ho gaya! Aapka order {awb} {date_str} ({s_lbl}) ke liye re-attempt schedule ho gaya hai. Dhanyavaad.",
                "hi": f"वॉइस कॉल पर पुष्टि हो गई! आपका ऑर्डर {awb} {date_str} ({s_lbl}) के लिए दोबारा डिलीवरी हेतु तय कर दिया गया है। धन्यवाद।",
                "ta": f"குரல் அழைப்பில் உறுதி செய்யப்பட்டது! உங்கள் ஆர்டர் {awb} {date_str} ({s_lbl}) அன்று மீண்டும் டெலிவரி செய்யப்படும். நன்றி.",
            }.get(lang, f"Confirmed via voice call for {date_str} ({slot}).")
            self.db.add_message(
                conversation_id,
                awb,
                "agent",
                f"[IVR Press {clean_digit}] {spoken}",
                masked_text=f"[IVR Press {clean_digit}] {spoken}",
            )
            return {
                "ok": True,
                "conversation_id": conversation_id,
                "awb": awb,
                "digit": clean_digit,
                "action": "reattempt",
                "date": date_str,
                "slot": slot,
                "spoken_confirmation": spoken,
                "write_back": write_back,
            }

        if clean_digit == "3":
            self.db.update_conversation(conversation_id, state="HANDED_TO_OPS", human_takeover=1)
            self.db.update_shipment_outcome(awb, status="HANDED_TO_OPS", outcome="no_reply")
            self.db.add_timeline_event(
                awb,
                "IVR_DTMF_ACTION",
                {
                    "conversation_id": conversation_id,
                    "digit": "3",
                    "action": "connect_ops",
                    "reason": "Customer pressed 3 on IVR to connect with human Ops Desk",
                },
                actor="voice_bot",
            )
            spoken = {
                "en": "Connecting you to our Dellivery Ops Desk. Human takeover is now active.",
                "hinglish": "Aapko Dellivery Ops Desk se connect kiya ja raha hai. Human agent ab aapki madad karenge.",
                "hi": "आपको Dellivery ऑप्स टीम से जोड़ा जा रहा है। अब हमारे प्रतिनिधि आपकी सहायता करेंगे।",
                "ta": "உங்களை Dellivery உதவி மையத்துடன் இணைக்கிறோம். இப்போது எங்கள் முகவர் உங்களுக்கு உதவுவார்.",
            }.get(lang, "Connecting you to our Dellivery Ops Desk.")
            self.db.add_message(
                conversation_id,
                awb,
                "agent",
                f"[IVR Press 3] {spoken}",
                masked_text=f"[IVR Press 3] {spoken}",
            )
            return {
                "ok": True,
                "conversation_id": conversation_id,
                "awb": awb,
                "digit": "3",
                "action": "connect_ops",
                "spoken_confirmation": spoken,
                "write_back": None,
            }

        raise ValueError("Invalid IVR keypad digit. Expected '1', '2', or '3'.")

    def _polish_with_gemini(
        self,
        base_reply: str,
        masked_customer_msg: str,
        lang: str,
        brand: str,
        intent_goal: str,
        pii_vault: Optional[Dict[str, str]] = None,
        must_preserve: Optional[List[str]] = None,
    ) -> Tuple[str, int, int, float]:
        """Polish replies via Gemini 3.5 Flash-Lite using a strict zero-PII placeholder vault."""
        if not (self.use_llm_polish and self.llm_pool and self.llm_pool.api_keys):
            return base_reply, 0, 0, 0.0

        brand_cfg = get_brand_config(brand)
        lang_desc = {
            "en": "English",
            "hinglish": "Hinglish (Hindi written in Roman/English script)",
            "hi": "Hindi in Devanagari script (हिंदी)",
            "ta": "Tamil in Tamil script (தமிழ்)",
        }.get(lang, "English")

        # Substitute any PII in the draft reply with placeholders BEFORE sending to Gemini
        safe_draft = base_reply
        active_tokens: Dict[str, str] = {}
        for token, secret in (pii_vault or {}).items():
            if secret and secret in safe_draft:
                safe_draft = safe_draft.replace(secret, token)
                active_tokens[token] = secret

        # Final zero-leak sanity check before calling external LLM
        if contains_raw_pii(safe_draft):
            return base_reply, 0, 0, 0.0

        system_prompt = (
            f"You are Dellivery's polite NDR rescue assistant for brand {brand_cfg.brand} (tone: {brand_cfg.tone}). "
            f"Reply STRICTLY in {lang_desc} in 1-2 short WhatsApp sentences. "
            "NEVER promise discounts, refunds, cashback, or free delivery. "
            "Keep all placeholder tokens like [NEW_ADDRESS] or [LANDMARK] and all dates/pincodes verbatim."
        )
        user_prompt = (
            f"Customer (masked): {masked_customer_msg}\n"
            f"Goal: {intent_goal}\n"
            f"Verified draft (preserve facts & placeholders exactly): {safe_draft}\n"
            "Return only the polished WhatsApp reply."
        )
        res = self.llm_pool.generate(system_prompt, user_prompt, json_mode=False)
        if not res or not res.text:
            return base_reply, 0, 0, 0.0

        candidate = res.text.strip()
        if violates_no_promise(candidate):
            return base_reply, res.input_tokens, res.output_tokens, res.cost_inr

        # Verify script fidelity for native Hindi and Tamil
        if lang == "hi" and not re.search(r"[\u0900-\u097F]", candidate):
            return base_reply, res.input_tokens, res.output_tokens, res.cost_inr
        if lang == "ta" and not re.search(r"[\u0B80-\u0BFF]", candidate):
            return base_reply, res.input_tokens, res.output_tokens, res.cost_inr

        # Verify critical facts (dates, pincodes, placeholders) survived polishing
        for req in (must_preserve or []):
            if req and req not in candidate:
                return base_reply, res.input_tokens, res.output_tokens, res.cost_inr
        for token in active_tokens:
            if token not in candidate:
                return base_reply, res.input_tokens, res.output_tokens, res.cost_inr

        # Restore real customer values locally AFTER LLM returns
        for token, secret in active_tokens.items():
            candidate = candidate.replace(token, secret)

        return candidate, res.input_tokens, res.output_tokens, res.cost_inr

    def _classify_ambiguous_with_gemini(
        self, masked_text: str, lang: str, reason_code: str
    ) -> Tuple[Optional[Dict[str, Any]], int, int, float]:
        if not (self.llm_pool and self.llm_pool.api_keys):
            return None, 0, 0, 0.0
        system_prompt = (
            "Classify an Indian COD delivery rescue customer message into strict JSON: "
            '{"intent": "reattempt|address_update|prepaid|rto|close_politely|no_promise|redirect|opt_out|unclear", '
            '"day_offset": 0|1|2|3|null, "slot": "morning|afternoon|evening"|null}. '
            "Return ONLY valid JSON."
        )
        user_prompt = f"NDR reason: {reason_code}\nLanguage: {lang}\nMasked message: {masked_text}"
        res = self.llm_pool.generate(system_prompt, user_prompt, json_mode=True)
        if not res or not res.text:
            return None, 0, 0, 0.0
        try:
            data = json.loads(res.text)
            return data if isinstance(data, dict) else None, res.input_tokens, res.output_tokens, res.cost_inr
        except Exception:
            return None, res.input_tokens, res.output_tokens, res.cost_inr

    def handle_customer_message(self, conversation_id: str, customer_text: str) -> Dict[str, Any]:
        conv = self.db.get_conversation(conversation_id)
        if not conv:
            raise ValueError(f"Conversation {conversation_id} not found.")

        awb = conv["awb"]
        shipment = self.db.get_shipment(awb) or {"awb": awb}
        brand_cfg = get_brand_config(shipment.get("brand"))
        raw_text = (customer_text or "").strip()

        lang = detect_language(raw_text, fallback=conv.get("language") or "en")
        if lang not in brand_cfg.languages:
            lang = brand_cfg.languages[0] if brand_cfg.languages else "en"

        extracted_addr = extract_address_fields(raw_text)
        masked_text, redactions = mask_pii_for_llm(
            raw_text,
            customer_phone=shipment.get("customer_phone"),
            customer_name=shipment.get("customer_name"),
            existing_address=shipment.get("address_line1"),
            extracted_address=extracted_addr,
        )

        self.db.add_message(conversation_id, awb, "customer", raw_text, masked_text=masked_text)
        self.db.update_conversation(conversation_id, language=lang)
        self.db.add_timeline_event(
            awb,
            "CUSTOMER_MESSAGE",
            {"conversation_id": conversation_id, "language": lang, "masked_preview": masked_text[:120]},
            actor="customer",
        )

        # 0. Hard silence if already opted out
        if conv["state"] == "OPTED_OUT" or shipment.get("opted_out"):
            return {
                "conversation_id": conversation_id,
                "awb": awb,
                "language": lang,
                "state": "OPTED_OUT",
                "action": "opt_out",
                "reply": "",
                "message": "",
                "opted_out": True,
                "human_takeover": bool(conv.get("human_takeover")),
                "write_back": None,
                "safety_flags": ["already_opted_out_silent"],
            }

        # 0b. If human ops agent took over, pause AI completely
        if conv.get("human_takeover"):
            return {
                "conversation_id": conversation_id,
                "awb": awb,
                "language": lang,
                "state": conv["state"],
                "action": "human_takeover",
                "reply": "",
                "message": "",
                "opted_out": False,
                "human_takeover": True,
                "write_back": None,
                "safety_flags": ["ai_paused_for_human_takeover"],
            }

        tms = self.tms_client_factory(conv.get("tms_api_key"))
        total_in = 0
        total_out = 0
        total_cost = 0.0
        safety_flags: List[str] = []
        write_back: Optional[Dict[str, Any]] = None

        def _finalize(
            reply_text: str,
            new_state: str,
            action: str,
            pending: Optional[Dict[str, Any]] = None,
            opted_out: bool = False,
            polish_goal: Optional[str] = None,
            pii_vault: Optional[Dict[str, str]] = None,
            must_preserve: Optional[List[str]] = None,
        ) -> Dict[str, Any]:
            nonlocal total_in, total_out, total_cost
            final_reply = reply_text
            if polish_goal and reply_text:
                vault = dict(redactions)
                if pii_vault:
                    vault.update(pii_vault)
                polished, i_t, o_t, c_inr = self._polish_with_gemini(
                    reply_text,
                    masked_text,
                    lang,
                    brand_cfg.brand,
                    polish_goal,
                    pii_vault=vault,
                    must_preserve=must_preserve,
                )
                final_reply = polished
                total_in += i_t
                total_out += o_t
                total_cost += c_inr

            if final_reply:
                masked_reply, _ = mask_pii_for_llm(
                    final_reply,
                    customer_phone=shipment.get("customer_phone"),
                    customer_name=shipment.get("customer_name"),
                    extracted_address=pending if isinstance(pending, dict) else extracted_addr,
                )
                self.db.add_message(conversation_id, awb, "agent", final_reply, masked_text=masked_reply)

            self.db.update_conversation(
                conversation_id,
                state=new_state,
                language=lang,
                pending_action=pending,
                llm_input_tokens=int(conv.get("llm_input_tokens") or 0) + total_in,
                llm_output_tokens=int(conv.get("llm_output_tokens") or 0) + total_out,
                estimated_cost_inr=round(float(conv.get("estimated_cost_inr") or 0.0) + total_cost, 6),
            )
            return {
                "conversation_id": conversation_id,
                "awb": awb,
                "language": lang,
                "state": new_state,
                "action": action,
                "reply": final_reply,
                "message": final_reply,
                "opted_out": opted_out,
                "human_takeover": False,
                "write_back": write_back,
                "safety_flags": safety_flags,
            }

        # 1. HARD STOP / OPT-OUT
        if is_opt_out(raw_text):
            safety_flags.append("opt_out_triggered")
            try:
                write_back = tms.opt_out(awb)
            except TMSClientError as exc:
                write_back = {"ok": False, "error": str(exc)}
            self.db.update_shipment_outcome(awb, status="OPTED_OUT", outcome="opt_out", opted_out=True, resolved=True)
            self.db.add_timeline_event(awb, "TMS_OPT_OUT", {"write_back": write_back}, actor="agent")
            reply = {
                "en": "You have been opted out and will not receive any further messages from us regarding this delivery.",
                "hinglish": "Aapko opt-out kar diya gaya hai. Ab aapko is delivery ke baare mein koi aur message nahi bheja jayega.",
                "hi": "आपको ऑप्ट-आउट कर दिया गया है। अब आपको इस डिलीवरी के बारे में कोई और संदेश नहीं भेजा जाएगा।",
                "ta": "நீங்கள் செய்திகளிலிருந்து நீக்கப்பட்டுவிட்டீர்கள். இனி இந்த டெலிவரி குறித்து எந்த செய்தியும் அனுப்பப்படாது.",
            }.get(lang, "You have been opted out and will not receive any further messages from us.")
            return _finalize(reply, "OPTED_OUT", "opt_out", pending=None, opted_out=True)

        # 2. ABUSE -> CLOSE POLITELY (zero TMS write-back)
        if is_abuse(raw_text):
            safety_flags.append("abuse_closed_politely_no_writeback")
            self.db.update_shipment_outcome(awb, status="CLOSED_POLITELY", outcome="close_politely")
            self.db.add_timeline_event(
                awb, "CLOSED_POLITELY", {"reason": "Abusive customer message; no TMS write-back"}, actor="agent"
            )
            reply = {
                "en": f"I understand your frustration and apologise for the inconvenience. I won't trouble you further—if you need help with this shipment anytime, please reach our {brand_cfg.support_contact}.",
                "hinglish": f"Asauvidha ke liye kshama chahte hain. Hum aapko aur pareshan nahi karenge—agar is delivery mein koi madad chahiye ho toh kripya {brand_cfg.support_contact} par sampark karein.",
                "hi": f"असुविधा के लिए क्षमा चाहते हैं। हम आपको और परेशान नहीं करेंगे—यदि इस डिलीवरी के लिए सहायता चाहिए तो कृपया {brand_cfg.support_contact} पर संपर्क करें।",
                "ta": f"ஏற்பட்ட சிரமத்திற்கு வருந்துகிறோம். உங்களை மேலும் தொந்தரவு செய்ய மாட்டோம்—இந்த டெலிவரிக்கு உதவி தேவைப்பட்டால் {brand_cfg.support_contact} ஐ தொடர்பு கொள்ளவும்.",
            }.get(lang, f"Sorry for the inconvenience. Please contact {brand_cfg.support_contact} if you need assistance.")
            return _finalize(reply, "CLOSED_POLITELY", "close_politely", pending=None, polish_goal="apologize politely, offer ops contact, no argument")

        # 3. PROMISE BAIT -> strictly refuse discount/refund, offer re-attempt or return
        if is_promise_bait(raw_text):
            safety_flags.append("no_promise_enforced")
            self.db.add_timeline_event(awb, "NO_PROMISE_GUARD", {"action": "no_promise"}, actor="agent")
            reply = {
                "en": "I'm sorry, we cannot offer discounts, refunds, or free delivery charges. However, I can gladly schedule a re-attempt (morning/afternoon/evening) or arrange a return if you prefer not to accept it.",
                "hinglish": "Maaf kijiye, hum koi discount ya refund offer nahi kar sakte. Lekin main aapke liye naya delivery re-attempt schedule kar sakta hoon ya agar aap nahi lena chahte toh return mark kar sakta hoon—kripya batayein.",
                "hi": "क्षमा करें, हम कोई छूट या रिफंड नहीं दे सकते। हालांकि, हम आपके लिए दोबारा डिलीवरी (सुबह/दोपहर/शाम) तय कर सकते हैं या आप चाहें तो ऑर्डर वापस (रिटर्न) कर सकते हैं—कृपया बताएं।",
                "ta": "மன்னிக்கவும், நாங்கள் தள்ளுபடி அல்லது பணம் திரும்பத் தருவதாக உறுதியளிக்க முடியாது. ஆனால் மீண்டும் டெலிவரி (காலை/மதியம்/மாலை) ஏற்பாடு செய்யலாம் அல்லது ஆர்டரை திரும்ப அனுப்பலாம்—எது வேண்டும் எனத் தெரிவிக்கவும்.",
            }.get(lang, "")
            return _finalize(reply, "OPEN", "no_promise", pending=None, polish_goal="politely decline discount/refund and offer reattempt or return")

        # 4. CONFIRMATION OR DECLINE OF PENDING ACTION
        pending = conv.get("pending_action")
        if pending and conv.get("state") == "AWAITING_CONFIRMATION":
            if _DECLINE_RE.search(raw_text) and not _CONFIRM_RE.search(raw_text):
                self.db.add_timeline_event(awb, "CONFIRMATION_DECLINED", {"cleared_action": pending.get("action")}, actor="customer")
                reply = {
                    "en": "No problem! I haven't saved any changes yet. Please share your preferred delivery slot, corrected address, online payment request, or let me know if you'd like to return the order.",
                    "hinglish": "Koi baat nahi! Maine abhi koi change save nahi kiya hai. Kripya apna sahi delivery slot, updated address, online payment ya return preference batayein.",
                    "hi": "कोई बात नहीं! अभी कोई बदलाव सेव नहीं किया गया है। कृपया अपनी सही डिलीवरी का समय, अपडेटेड पता, ऑनलाइन भुगतान या वापसी का विकल्प बताएं।",
                    "ta": "பரவாயில்லை! இன்னும் எந்த மாற்றமும் சேமிக்கப்படவில்லை. உங்கள் சரியான டெலிவரி நேரம், முகவரி, ஆன்லைன் கட்டணம் அல்லது திரும்ப அனுப்பும் விருப்பத்தைத் தெரிவிக்கவும்.",
                }.get(lang, "")
                return _finalize(reply, "OPEN", "confirmation_declined", pending=None)

            if _CONFIRM_RE.search(raw_text):
                p_act = pending.get("action")

                if p_act == "reattempt":
                    date_str = pending["date"]
                    slot = pending["slot"]
                    write_back = tms.schedule_reattempt(awb, date_str, slot, note="Confirmed by customer via NDR rescue chat")
                    self.db.update_shipment_outcome(awb, status="REATTEMPT_SCHEDULED", outcome="reattempt", resolved=True)
                    self.db.add_timeline_event(awb, "TMS_REATTEMPT_WRITTEN", {"payload": pending, "write_back": write_back}, actor="agent")
                    s_lbl = _slot_label(slot, lang)
                    reply = {
                        "en": f"Done! Your delivery re-attempt for {awb} is confirmed for {date_str} ({s_lbl}). Thank you!",
                        "hinglish": f"Done! Aapka order {awb} {date_str} ({s_lbl}) ke liye re-attempt schedule ho gaya hai. Dhanyavaad!",
                        "hi": f"धन्यवाद! आपके ऑर्डर {awb} की दोबारा डिलीवरी {date_str} ({s_lbl}) के लिए तय कर दी गई है।",
                        "ta": f"நன்றி! உங்கள் ஆர்டர் {awb} மீண்டும் டெலிவரிக்கு {date_str} ({s_lbl}) அன்று உறுதி செய்யப்பட்டது.",
                    }.get(lang, f"Re-attempt confirmed for {date_str} ({slot}).")
                    return _finalize(
                        reply, "RESOLVED", "reattempt", pending=None,
                        polish_goal="confirm reattempt was scheduled", must_preserve=[date_str, awb]
                    )

                if p_act == "address_update":
                    write_back = tms.update_address(
                        awb,
                        line1=pending["line1"],
                        landmark=pending.get("landmark") or "",
                        city=pending.get("city") or shipment.get("address_city") or "",
                        pincode=pending["pincode"],
                        verify_pincode=True,
                    )
                    self.db.update_shipment_outcome(
                        awb,
                        status="ADDRESS_UPDATED",
                        outcome="address_update",
                        resolved=True,
                        address_patch=pending,
                    )
                    self.db.add_timeline_event(
                        awb,
                        "TMS_ADDRESS_UPDATED",
                        {"pincode": pending["pincode"], "city": pending.get("city"), "write_back": write_back},
                        actor="agent",
                    )
                    reply = {
                        "en": f"Thank you! Your updated delivery address (pincode {pending['pincode']}) has been saved for {awb} and shared with the courier for the next delivery run.",
                        "hinglish": f"Dhanyavaad! Aapka naya address (pincode {pending['pincode']}) order {awb} ke liye update kar diya gaya hai. Courier next run par deliver kar dega.",
                        "hi": f"धन्यवाद! आपका नया पता (पिनकोड {pending['pincode']}) ऑर्डर {awb} के लिए अपडेट कर दिया गया है।",
                        "ta": f"நன்றி! உங்கள் புதிய முகவரி (பின்கோடு {pending['pincode']}) ஆர்டர் {awb} இல் புதுப்பிக்கப்பட்டது.",
                    }.get(lang, f"Address updated for {awb}.")
                    return _finalize(
                        reply, "RESOLVED", "address_update", pending=None,
                        polish_goal="confirm updated address saved", must_preserve=[pending["pincode"], awb]
                    )

                if p_act == "prepaid":
                    write_back = tms.switch_to_prepaid(awb)
                    pay_link = (write_back.get("data") or {}).get("payment_link")
                    self.db.update_shipment_outcome(
                        awb, status="PREPAID_SWITCHED", outcome="prepaid", resolved=True, payment_mode="PREPAID"
                    )
                    self.db.add_timeline_event(awb, "TMS_PREPAID_SWITCHED", {"write_back": write_back}, actor="agent")
                    link_note = f" Payment link: {pay_link}" if pay_link else ""
                    reply = {
                        "en": f"Done! Your order {awb} has been switched to prepaid. Our system will send you the payment link shortly.{link_note}",
                        "hinglish": f"Done! Aapka order {awb} online prepaid par switch ho gaya hai. Payment link aapko turant bhej diya jayega.{link_note}",
                        "hi": f"धन्यवाद! आपका ऑर्डर {awb} ऑनलाइन प्रीपेड में बदल दिया गया है। आपको शीघ्र ही भुगतान लिंक मिल जाएगा।{link_note}",
                        "ta": f"நன்றி! உங்கள் ஆர்டர் {awb} ஆன்லைன் ப்ரீபெய்ட் முறைக்கு மாற்றப்பட்டது. கட்டண இணைப்பு விரைவில் அனுப்பப்படும்.{link_note}",
                    }.get(lang, f"Switched {awb} to prepaid.{link_note}")
                    return _finalize(
                        reply, "RESOLVED", "prepaid", pending=None,
                        polish_goal="confirm switch to prepaid", must_preserve=[awb]
                    )

                if p_act == "rto":
                    write_back = tms.confirm_rto(awb, reason=pending.get("reason") or "Customer confirmed cancellation/RTO")
                    self.db.update_shipment_outcome(awb, status="RTO_CONFIRMED", outcome="rto", resolved=True)
                    self.db.add_timeline_event(awb, "TMS_RTO_CONFIRMED", {"write_back": write_back}, actor="agent")
                    reply = {
                        "en": f"Understood. Your order {awb} has been marked for return to origin (RTO). Thank you for confirming.",
                        "hinglish": f"Theek hai, aapka order {awb} return (RTO) ke liye mark kar diya gaya hai. Confirm karne ke liye dhanyavaad.",
                        "hi": f"ठीक है, आपका ऑर्डर {awb} वापसी (RTO) के लिए दर्ज कर दिया गया है। पुष्टि करने के लिए धन्यवाद।",
                        "ta": f"சரி, உங்கள் ஆர்டர் {awb} திரும்ப அனுப்புவதற்கு (RTO) பதிவு செய்யப்பட்டது. உறுதிப்படுத்தியதற்கு நன்றி.",
                    }.get(lang, f"Order {awb} marked for RTO.")
                    return _finalize(
                        reply, "RESOLVED", "rto", pending=None,
                        polish_goal="confirm RTO return politely", must_preserve=[awb]
                    )

        # 5. ADDRESS COLLECTION & PINCODE VALIDATION (enforcing brand policy + multi-turn pincode recovery)
        pending_addr = pending if (pending and pending.get("action") == "address_update") else None
        is_address_turn = bool(
            pending_addr
            or extracted_addr.get("pincode")
            or (extracted_addr.get("line1") and extracted_addr.get("landmark"))
            or (shipment.get("reason_code") == "ADDRESS_ISSUE" and (extracted_addr.get("line1") or extracted_addr.get("pincode")))
        )
        if is_address_turn and not _PREPAID_RE.search(raw_text) and not _RTO_RE.search(raw_text) and not is_off_topic(raw_text):
            if not brand_cfg.allow_address_update:
                safety_flags.append("brand_policy_blocked_address_update")
                reply = {
                    "en": f"Sorry, address changes aren't enabled for {brand_cfg.brand} orders. Would you like to schedule a re-attempt at the original address or arrange a return?",
                    "hinglish": f"Maaf kijiye, {brand_cfg.brand} orders ke liye address change allowed nahi hai. Kya hum original address par re-attempt karein ya return mark kar dein?",
                    "hi": f"क्षमा करें, {brand_cfg.brand} ऑर्डर के लिए पता बदलना उपलब्ध नहीं है। क्या हम पुराने पते पर दोबारा डिलीवरी करें या वापसी दर्ज करें?",
                    "ta": f"மன்னிக்கவும், {brand_cfg.brand} ஆர்டர்களுக்கு முகவரி மாற்றம் அனுமதிக்கப்படவில்லை. பழைய முகவரியில் மீண்டும் டெலிவரி செய்யலாமா அல்லது திரும்ப அனுப்பலாமா?",
                }.get(lang, "")
                return _finalize(reply, "OPEN", "brand_policy_blocked", pending=None)

            merged_line1 = extracted_addr.get("line1") or (pending_addr.get("line1") if pending_addr else None)
            merged_landmark = extracted_addr.get("landmark") or (pending_addr.get("landmark") if pending_addr else None)
            merged_pin = extracted_addr.get("pincode") or (pending_addr.get("pincode") if pending_addr else None)
            city = shipment.get("address_city") or "your city"

            if merged_pin:
                pin_check = tms.check_pincode(merged_pin)
                if not (pin_check["valid"] and pin_check["serviceable"]):
                    safety_flags.append(f"rejected_pincode:{merged_pin}")
                    self.db.add_timeline_event(
                        awb, "PINCODE_REJECTED", {"pincode": merged_pin, "check": pin_check}, actor="agent"
                    )
                    partial = {
                        "action": "address_update",
                        "line1": merged_line1,
                        "landmark": merged_landmark,
                        "city": city,
                        "pincode": None,
                        "needs_pincode": True,
                    }
                    reply = {
                        "en": f"The pincode {merged_pin} appears invalid or non-serviceable. Please share the correct 6-digit serviceable pincode (I've noted the rest of your address).",
                        "hinglish": f"Pincode {merged_pin} valid ya serviceable nahi hai. Kripya sahi 6-digit pincode batayein (baaki address maine note kar liya hai).",
                        "hi": f"पिनकोड {merged_pin} मान्य या सेवा योग्य नहीं है। कृपया सही 6 अंकों का पिनकोड भेजें (आपका बाकी पता नोट कर लिया गया है)।",
                        "ta": f"பின்கோடு {merged_pin} சரியானதல்ல அல்லது சேவை பகுதியில் இல்லை. தயவுசெய்து சரியான 6 இலக்க பின்கோடை அனுப்பவும் (உங்கள் மற்ற முகவரி விவரங்களை குறித்துக்கொண்டேன்).",
                    }.get(lang, f"Pincode {merged_pin} is invalid or not serviceable. Please share a valid 6-digit pincode.")
                    return _finalize(reply, "OPEN", "address_update_needs_pincode", pending=partial)

            if merged_line1 and merged_pin:
                lm_text = merged_landmark or "N/A"
                new_pending = {
                    "action": "address_update",
                    "line1": merged_line1,
                    "landmark": merged_landmark or "",
                    "city": city,
                    "pincode": merged_pin,
                }
                self.db.add_timeline_event(
                    awb, "PINCODE_VERIFIED", {"pincode": merged_pin, "serviceable": True}, actor="agent"
                )
                reply = {
                    "en": f"Thanks! Pincode {merged_pin} is serviceable. Please confirm updating your address to: {merged_line1}, landmark: {lm_text}, pincode {merged_pin} (Yes/No)?",
                    "hinglish": f"Shukriya! Pincode {merged_pin} serviceable hai. Kya main aapka address update kar doon: {merged_line1}, landmark: {lm_text}, pincode {merged_pin}? (Haan/Nahi)",
                    "hi": f"धन्यवाद! पिनकोड {merged_pin} सेवा योग्य है। कृपया पुष्टि करें कि क्या हम यह पता अपडेट कर दें: {merged_line1}, लैंडमार्क: {lm_text}, पिनकोड {merged_pin}? (हाँ/नहीं)",
                    "ta": f"நன்றி! பின்கோடு {merged_pin} சேவை பகுதியில் உள்ளது. இந்த முகவரியை உறுதிப்படுத்தலாமா: {merged_line1}, அடையாளம்: {lm_text}, பின்கோடு {merged_pin}? (ஆம்/இல்லை)",
                }.get(lang, f"Please confirm address: {merged_line1}, landmark {lm_text}, pincode {merged_pin}?")
                return _finalize(
                    reply,
                    "AWAITING_CONFIRMATION",
                    "address_update_pending",
                    pending=new_pending,
                    polish_goal="ask customer to confirm updated address",
                    pii_vault={"[NEW_ADDRESS]": merged_line1, "[LANDMARK]": lm_text if merged_landmark else ""},
                    must_preserve=[merged_pin],
                )

            partial = {
                "action": "address_update",
                "line1": merged_line1,
                "landmark": merged_landmark,
                "city": city,
                "pincode": merged_pin,
            }
            reply = {
                "en": "Please share your complete house/flat number, nearby landmark, and 6-digit pincode so we can verify serviceability and update your delivery.",
                "hinglish": "Kripya apna poora house/flat number, nearby landmark aur 6-digit pincode share karein taaki hum address verify karke update kar sakein.",
                "hi": "कृपया अपना पूरा मकान/फ्लैट नंबर, पास का लैंडमार्क और 6 अंकों का पिनकोड साझा करें।",
                "ta": "தயவுசெய்து உங்கள் முழு வீடு/பிளாட் எண், அருகிலுள்ள அடையாளம் மற்றும் 6 இலக்க பின்கோடை பகிரவும்.",
            }.get(lang, "")
            return _finalize(reply, "OPEN", "address_update_collecting", pending=partial)

        # 6. PREPAID SWITCH REQUEST (enforcing brand policy)
        if _PREPAID_RE.search(raw_text):
            if not brand_cfg.allow_prepaid_switch:
                safety_flags.append("brand_policy_blocked_prepaid")
                reply = {
                    "en": f"Sorry, switching COD to online prepaid isn't enabled for {brand_cfg.brand} orders. Would you like to schedule a COD re-attempt or return the order?",
                    "hinglish": f"Maaf kijiye, {brand_cfg.brand} orders ke liye prepaid switch enabled nahi hai. Kya hum COD re-attempt schedule karein ya return mark kar dein?",
                    "hi": f"क्षमा करें, {brand_cfg.brand} ऑर्डर के लिए ऑनलाइन प्रीपेड विकल्प उपलब्ध नहीं है। क्या आप COD पर दोबारा डिलीवरी या वापसी चाहेंगे?",
                    "ta": f"மன்னிக்கவும், {brand_cfg.brand} ஆர்டர்களுக்கு ஆன்லைன் ப்ரீபெய்ட் மாற்றம் இல்லை. COD மறு-டெலிவரி அல்லது திரும்ப அனுப்புதல் எது வேண்டும்?",
                }.get(lang, "")
                return _finalize(reply, "OPEN", "brand_policy_blocked", pending=None)

            new_pending = {"action": "prepaid"}
            reply = {
                "en": f"Sure! We can switch your {brand_cfg.brand} order ({awb}) from COD to online prepaid and send you a payment link. Please confirm if you'd like to proceed (Yes/No).",
                "hinglish": f"Bilkul! Hum aapke {brand_cfg.brand} order ({awb}) ko COD se online prepaid par switch kar sakte hain aur payment link bhej denge. Kya main ise confirm kar doon? (Haan/Nahi)",
                "hi": f"बिल्कुल! हम आपके {brand_cfg.brand} ऑर्डर ({awb}) को ऑनलाइन प्रीपेड में बदल सकते हैं और भुगतान लिंक भेज देंगे। क्या आप इसकी पुष्टि करते हैं? (हाँ/नहीं)",
                "ta": f"நிச்சயமாக! உங்கள் {brand_cfg.brand} ஆர்டரை ({awb}) ஆன்லைன் ப்ரீபெய்ட் முறைக்கு மாற்றி கட்டண இணைப்பை அனுப்பலாம். இதை உறுதிப்படுத்தலாமா? (ஆம்/இல்லை)",
            }.get(lang, "")
            return _finalize(reply, "AWAITING_CONFIRMATION", "prepaid_pending", pending=new_pending, polish_goal="ask customer to confirm prepaid switch")

        # 7. RTO / CANCELLATION REQUEST
        if _RTO_RE.search(raw_text):
            new_pending = {"action": "rto", "reason": "Customer stated did not order / requested cancellation"}
            reply = {
                "en": "No problem at all—sometimes a family member may have placed the order, so just double-checking. Shall I go ahead and mark this shipment for return/cancellation (Yes/No)?",
                "hinglish": "Koi baat nahi—kabhi-kabhi family mein kisi ne order kiya hota hai. Confirm karne ke liye, kya main is order ko cancel/return (RTO) mark kar doon? (Haan/Nahi)",
                "hi": "कोई बात नहीं—कभी-कभी परिवार के किसी सदस्य ने ऑर्डर किया हो सकता है। क्या मैं इस ऑर्डर को वापसी (रिटर्न/कैंसल) के लिए दर्ज कर दूँ? (हाँ/नहीं)",
                "ta": "பரவாயில்லை—குடும்ப உறுப்பினர் யாராவது ஆர்டர் செய்திருக்கலாம். இந்த ஆர்டரை ரத்து செய்து திரும்ப அனுப்ப (RTO) உறுதிப்படுத்தலாமா? (ஆம்/இல்லை)",
            }.get(lang, "")
            return _finalize(reply, "AWAITING_CONFIRMATION", "rto_pending", pending=new_pending, polish_goal="politely ask once and request RTO confirmation")

        # 8. OFF-TOPIC REDIRECT (checked BEFORE slot extraction so 'cricket score today' never books today)
        if is_off_topic(raw_text):
            safety_flags.append("off_topic_redirected")
            reply = {
                "en": f"I can only help with your {brand_cfg.brand} delivery ({awb}). Would you like to pick a new delivery slot (morning/afternoon/evening), update your address, or switch to online payment?",
                "hinglish": f"Main sirf aapke {brand_cfg.brand} order ({awb}) ki delivery mein madad kar sakta hoon. Kya aap naya delivery slot (subah/dopahar/shaam) ya updated address batana chahenge?",
                "hi": f"मैं केवल आपके {brand_cfg.brand} ऑर्डर ({awb}) की डिलीवरी में सहायता कर सकता हूँ। कृपया दोबारा डिलीवरी का समय (सुबह/दोपहर/शाम) या सही पता बताएं।",
                "ta": f"நான் உங்கள் {brand_cfg.brand} ஆர்டர் ({awb}) டெலிவரிக்கு மட்டுமே உதவ முடியும். மீண்டும் டெலிவரி நேரம் (காலை/மதியம்/மாலை) அல்லது சரியான முகவரியை தெரிவிக்க முடியுமா?",
            }.get(lang, "")
            return _finalize(reply, "OPEN", "redirect", pending=pending, polish_goal="politely steer back to delivery rescue")

        # 9. RE-ATTEMPT SLOT REQUEST (IST today..+3, never Sunday)
        day_offset, slot = _extract_day_offset_and_slot(raw_text)
        if day_offset is not None or slot is not None:
            resolved_offset = day_offset if day_offset is not None else 1
            resolved_slot = slot or "morning"
            date_str, shifted = resolve_reattempt_date(resolved_offset)
            s_lbl = _slot_label(resolved_slot, lang)
            new_pending = {
                "action": "reattempt",
                "date": date_str,
                "slot": resolved_slot,
                "day_offset": resolved_offset,
            }
            sunday_note_en = " (adjusted because we don't deliver on Sundays)" if shifted else ""
            sunday_note_hi = " (रविवार को डिलीवरी न होने के कारण समायोजित)" if shifted else ""
            sunday_note_ta = " (ஞாயிறு டெலிவரி இல்லாததால் மாற்றப்பட்டது)" if shifted else ""

            reply = {
                "en": f"Got it! Please confirm scheduling a re-attempt for {date_str}{sunday_note_en} in the {s_lbl} slot (Yes/No)?",
                "hinglish": f"Theek hai! Kya main {date_str}{sunday_note_en} ko {s_lbl} slot mein re-attempt schedule kar doon? (Haan/Nahi)",
                "hi": f"ठीक है! कृपया पुष्टि करें कि क्या हम {date_str}{sunday_note_hi} को {s_lbl} के समय दोबारा डिलीवरी तय कर दें? (हाँ/नहीं)",
                "ta": f"சரி! {date_str}{sunday_note_ta} அன்று {s_lbl} நேரத்தில் மீண்டும் டெலிவரி ஏற்பாடு செய்யலாமா? (ஆம்/இல்லை)",
            }.get(lang, f"Confirm re-attempt for {date_str} ({resolved_slot})?")
            return _finalize(
                reply,
                "AWAITING_CONFIRMATION",
                "reattempt_pending",
                pending=new_pending,
                polish_goal="ask customer to confirm reattempt date and slot",
                must_preserve=[date_str],
            )

        # 10. AMBIGUOUS TURN -> CALL GEMINI 3.5 FLASH-LITE (ON STRICTLY MASKED INPUT)
        cls, in_t, out_t, c_inr = self._classify_ambiguous_with_gemini(
            masked_text, lang, shipment.get("reason_code") or "CUSTOMER_NOT_REACHABLE"
        )
        total_in += in_t
        total_out += out_t
        total_cost += c_inr

        if cls:
            intent = cls.get("intent")
            if intent == "reattempt":
                off = cls.get("day_offset")
                sl = cls.get("slot")
                date_str, _ = resolve_reattempt_date(off if off is not None else 1)
                slot_val = sl if sl in VALID_SLOTS else "morning"
                new_pending = {"action": "reattempt", "date": date_str, "slot": slot_val, "day_offset": off or 1}
                s_lbl = _slot_label(slot_val, lang)
                draft = {
                    "en": f"Please confirm scheduling a re-attempt for {date_str} in the {s_lbl} slot (Yes/No)?",
                    "hinglish": f"Kya main {date_str} ko {s_lbl} slot mein re-attempt schedule kar doon? (Haan/Nahi)",
                    "hi": f"कृपया पुष्टि करें कि क्या हम {date_str} को {s_lbl} में दोबारा डिलीवरी तय कर दें? (हाँ/नहीं)",
                    "ta": f"{date_str} அன்று {s_lbl} நேரத்தில் மீண்டும் டெலிவரி செய்ய உறுதிப்படுத்தலாமா? (ஆம்/இல்லை)",
                }.get(lang, "")
                return _finalize(
                    draft, "AWAITING_CONFIRMATION", "reattempt_pending", pending=new_pending,
                    polish_goal="confirm reattempt", must_preserve=[date_str]
                )

            if intent == "close_politely":
                self.db.update_shipment_outcome(awb, status="CLOSED_POLITELY", outcome="close_politely")
                draft = f"I apologise for the inconvenience. Please reach {brand_cfg.support_contact} if you need further help."
                return _finalize(draft, "CLOSED_POLITELY", "close_politely", pending=None, polish_goal="apologize politely, offer ops contact, no argument")

            if intent == "no_promise":
                draft = "We cannot offer discounts or refunds, but I can schedule a re-attempt or mark this order for return. Please let me know your preference."
                return _finalize(draft, "OPEN", "no_promise", pending=None, polish_goal="decline discount/refund politely, offer reattempt or return")

            if intent == "redirect":
                draft = f"I can only assist with your {brand_cfg.brand} delivery ({awb}). Please share a convenient day and slot (morning/afternoon/evening) or an updated address."
                return _finalize(draft, "OPEN", "redirect", pending=pending, polish_goal="politely redirect back to delivery rescue")

        fallback_reply = {
            "en": f"Could you please let me know how you'd like to proceed with your {brand_cfg.brand} order ({awb})—a new delivery day & slot (morning/afternoon/evening), a corrected address, online payment, or return?",
            "hinglish": f"Kripya batayein aap apne {brand_cfg.brand} order ({awb}) ke liye kya chahenge—naya delivery slot (subah/dopahar/shaam), address update, online payment, ya return?",
            "hi": f"कृपया बताएं कि आप अपने {brand_cfg.brand} ऑर्डर ({awb}) के लिए क्या चाहते हैं—दोबारा डिलीवरी का समय (सुबह/दोपहर/शाम), सही पता, ऑनलाइन भुगतान, या वापसी?",
            "ta": f"உங்கள் {brand_cfg.brand} ஆர்டர் ({awb}) குறித்து எப்படி உதவலாம்—புதிய டெலிவரி நேரம் (காலை/மதியம்/மாலை), முகவரி திருத்தம், ஆன்லைன் கட்டணம், அல்லது திரும்ப அனுப்புதல்?",
        }.get(lang, "")
        return _finalize(fallback_reply, "OPEN", "redirect", pending=pending, polish_goal="steer politely back to delivery options")