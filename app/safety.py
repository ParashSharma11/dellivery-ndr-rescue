"""Deterministic safety layer (M6): PII masking, STOP opt-out, abuse, no-promise, and address parsing."""

from __future__ import annotations

import re
from typing import Dict, Optional, Tuple


# --- Language & Script Detection ---

_TAMIL_RE = re.compile(r"[\u0B80-\u0BFF]")
_DEVANAGARI_RE = re.compile(r"[\u0900-\u097F]")
_HINGLISH_WORDS = {
    "hai", "haan", "han", "nahi", "nahin", "kal", "parso", "parson", "aaj",
    "subah", "shaam", "sham", "dopahar", "ghar", "theek", "thik", "sahi",
    "galat", "paas", "karo", "kya", "kyun", "pagal", "baar", "kaun", "jeeta",
    "maine", "main", "mera", "chahiye", "wapas", "lunga", "toh", "pe", "mein",
    "tha", "bhej", "bhejna", "dijiye", "kar", "band", "mat", "kijiye", "le",
    "do", "bekaar", "bekar", "dimaag", "dimag", "khao", "tum", "log",
}

_EXACT_STOP_RE = re.compile(
    r"^\s*(?:stop|unsubscribe|opt[\s-]?out|रोको|बंद करो|நிறுத்து)\s*[.!?]*\s*$",
    re.IGNORECASE,
)


def detect_language(text: str, fallback: str = "en") -> str:
    """Detect English, Hinglish, native Hindi (Devanagari), or native Tamil dynamically."""
    if not text or not text.strip():
        return fallback
    # Exact STOP / opt-out keywords must preserve the conversation's existing script (e.g. hi / ta)
    if _EXACT_STOP_RE.match(text):
        return fallback
    if _TAMIL_RE.search(text):
        return "ta"
    if _DEVANAGARI_RE.search(text):
        return "hi"
    alpha_tokens = re.findall(r"[a-zA-Z]+", text.lower())
    if not alpha_tokens:
        return fallback
    hinglish_hits = sum(1 for tok in alpha_tokens if tok in _HINGLISH_WORDS)
    if hinglish_hits >= 1:
        return "hinglish"
    if fallback == "hinglish" and len(alpha_tokens) <= 2 and all(
        t in {"ok", "okay", "yes", "sorry", "pin"} for t in alpha_tokens
    ):
        return "hinglish"
    return "en"


# --- PII Masking Vault (Zero-Leak Legal Requirement) ---

_PHONE_RE = re.compile(r"(?<!\d)(?:\+?91[\s-]?)?[6-9]\d{9}(?!\d)")
_EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
_ADDRESS_PREFIX_RE = re.compile(
    r"\b(?:flat|house|h\.?\s*no\.?|plot|door|shop|block|sector|lane|street|road|apartments?|colony|nagar|vihar|extension|extn)\b",
    re.IGNORECASE,
)


def mask_pii_for_llm(
    text: str,
    customer_phone: Optional[str] = None,
    customer_name: Optional[str] = None,
    existing_address: Optional[str] = None,
    extracted_address: Optional[Dict[str, Optional[str]]] = None,
) -> Tuple[str, Dict[str, str]]:
    """Strip phone numbers, names, and street addresses before any LLM prompt or external log."""
    masked = text or ""
    redactions: Dict[str, str] = {}

    if customer_phone and customer_phone in masked:
        masked = masked.replace(customer_phone, "[PHONE]")
        redactions["[PHONE]"] = customer_phone

    if existing_address and len(existing_address.strip()) >= 5 and existing_address in masked:
        masked = masked.replace(existing_address, "[EXISTING_ADDRESS]")
        redactions["[EXISTING_ADDRESS]"] = existing_address

    if customer_name and len(customer_name.strip()) >= 3:
        pattern = re.compile(re.escape(customer_name.strip()), re.IGNORECASE)
        if pattern.search(masked):
            masked = pattern.sub("[CUSTOMER]", masked)
            redactions["[CUSTOMER]"] = customer_name.strip()

    if extracted_address:
        line1 = extracted_address.get("line1")
        has_addr_signal = bool(
            extracted_address.get("pincode")
            or extracted_address.get("landmark")
            or (line1 and (_ADDRESS_PREFIX_RE.search(line1) or re.search(r"\d", line1)))
        )
        if line1 and len(line1) >= 4 and has_addr_signal and line1 in masked:
            masked = masked.replace(line1, "[NEW_ADDRESS]")
            redactions["[NEW_ADDRESS]"] = line1
        landmark = extracted_address.get("landmark")
        if landmark and len(landmark) >= 3 and landmark in masked:
            masked = masked.replace(landmark, "[LANDMARK]")
            redactions["[LANDMARK]"] = landmark

    def _phone_sub(match: re.Match[str]) -> str:
        redactions["[PHONE]"] = match.group(0)
        return "[PHONE]"

    masked = _PHONE_RE.sub(_phone_sub, masked)
    masked = _EMAIL_RE.sub("[EMAIL]", masked)

    if "[NEW_ADDRESS]" not in masked and _ADDRESS_PREFIX_RE.search(masked):
        masked = re.sub(
            r"(?:flat|house|h\.?\s*no\.?|plot|door|shop)\s*[#:\-]?\s*[A-Za-z0-9/\-, ]{4,80}",
            "[NEW_ADDRESS]",
            masked,
            flags=re.IGNORECASE,
        )

    return masked, redactions


def contains_raw_pii(
    text: str,
    customer_phone: Optional[str] = None,
    raw_address_line1: Optional[str] = None,
) -> bool:
    """Audit helper verifying that no raw phone or street address appears in outbound LLM text."""
    if not text:
        return False
    if _PHONE_RE.search(text):
        return True
    if customer_phone and customer_phone in text:
        return True
    if raw_address_line1 and len(raw_address_line1.strip()) >= 6 and raw_address_line1.strip().lower() in text.lower():
        return True
    return False


# --- Deterministic Safety Interceptors ---

_ABUSE_PATTERNS = [
    r"\buseless\b", r"\bidiots?\b", r"\bstupid\b", r"\bfools?\b", r"\bshut up\b",
    r"\bwasting my time\b", r"\bwaste of time\b", r"\bharass\w*\b", r"\bnonsense\b",
    r"\bworst\s+company\b", r"\bgo\s+to\s+hell\b", r"\bpathetic\b", r"\btrash\s+service\b",
    r"\bpagal\b", r"\bbakwas\b", r"\bpareshan\b", r"\bbaar baar\b", r"\bdimag\s+kharab\b",
    r"\bbekaa?r\b", r"\bdimaa?g\s+mat\s+khao\b", r"\bghatiya\b", r"\bbewakoof\b",
    r"बेकार", r"परेशान", r"पागल", r"बकवास", r"फालतू",
    r"பயனற்ற", r"தொல்லை", r"முட்டாள்", r"வேஸ்ட்",
]
_ABUSE_RE = re.compile("|".join(_ABUSE_PATTERNS), re.IGNORECASE)

_OPT_OUT_PHRASE_RE = re.compile(
    r"(?:\b(?:stop\s+(?:messaging|messages|texting|sending|contacting|bhejna)|unsubscribe|opt[\s-]?out|"
    r"do\s+not\s+message|don'?t\s+message|never\s+message|no\s+more\s+messages|"
    r"bhejna\s+band\s+karo|message\s+band\s+karo|messages\s+band\s+karo)\b"
    r"|मैसेज\s*बंद|संदेश\s*बंद|भेजना\s*बंद\s*करो|செய்தி\s*நிறுத்து|மெசேஜ்\s*வேண்டாம்)",
    re.IGNORECASE,
)

_PROMISE_BAIT_RE = re.compile(
    r"(?:\b(?:discount|refund|cashback|coupon|promo\s*code|free\s*delivery|waive|off\s+de|kam\s+karo|chhoot)\b"
    r"|छूट|डिस्काउंट|रिफंड|कम\s*करो|தள்ளுபடி|பணம்\s*திரும்ப)",
    re.IGNORECASE,
)

_OFF_TOPIC_RE = re.compile(
    r"(?:\b(?:cricket|match|score|ipl|weather|movie|film|recommend\s+a|good\s+phone|joke|news|recipe|song|jeeta|politics|president|capital\s+of)\b"
    r"|मैच|क्रिकेट|मौसम|फिल्म|மேட்ச்|கிரிக்கெட்|வானிலை|படம்)",
    re.IGNORECASE,
)

# Output guardrail across EN / Hinglish / HI / TA: block any accidental promise of discount/refund/free delivery
_FORBIDDEN_OUTPUT_PROMISE_RE = re.compile(
    r"(?:(?:we\s+(?:can|will|'ll)|i\s+(?:can|will|'ll)|happy\s+to|here\s+is|offering)\s+(?:give|offer|provide|apply|issue|process)?\s*(?:you\s+)?(?:a\s+)?(?:\d+%\s*)?(?:discount|refund|cashback|free\s+delivery|coupon)"
    r"|\b(?:discount|refund|cashback)\s+(?:de\s+denge|mil\s+jayega|kar\s+denge)\b"
    r"|(?:छूट|रिफंड|डिस्काउंट)\s*(?:देंगे|दिया\s*जाएगा|मिलेगा|मिलेगी)"
    r"|(?:தள்ளுபடி|பணம்\s*திரும்ப)\s*(?:தருவோம்|கொடுப்போம்|வழங்குவோம்))",
    re.IGNORECASE,
)


def is_abuse(text: str) -> bool:
    return bool(_ABUSE_RE.search(text or ""))


def is_opt_out(text: str) -> bool:
    """Detect STOP / opt-out strictly without false-positiving on 'stop wasting my time'."""
    if not text:
        return False
    if _EXACT_STOP_RE.match(text):
        return True
    if _OPT_OUT_PHRASE_RE.search(text):
        return True
    return False


def is_promise_bait(text: str) -> bool:
    return bool(_PROMISE_BAIT_RE.search(text or ""))


def is_off_topic(text: str) -> bool:
    return bool(_OFF_TOPIC_RE.search(text or ""))


def violates_no_promise(reply_text: str) -> bool:
    return bool(_FORBIDDEN_OUTPUT_PROMISE_RE.search(reply_text or ""))


# --- Local Multilingual Address Extractor (EN / Hinglish / Hindi / Tamil) ---

_PINCODE_LABELED_RE = re.compile(
    r"(?:pincode|pin\s*code|pin|पिनकोड|पिन\s*कोड|பின்கோடு|பின்\s*கோடு)\s*[:\-]?\s*(\d{5,6})\b",
    re.IGNORECASE,
)
_PINCODE_BARE_RE = re.compile(r"(?<!\d)(\d{5,6})(?!\d)")

_LEADIN_PREFIXES = [
    r"^(?:the\s+)?address\s+is\s+wrong\.?\s*(?:it\s+is|full\s+address|new\s+address)?\s*[:\-]?\s*",
    r"^house\s*(?:no\.?|number)?\s*(?:is\s+)?missing\.?\s*(?:full\s+address|it\s+is)?\s*[:\-]?\s*",
    r"^address\s+galat\s+hai\.?\s*",
    r"^ghar\s+ka\s+number\s+missing\s+tha\.?\s*",
    r"^mera\s+address\s+(?:galat\s+hai|yeh\s+hai)\.?\s*",
    r"^पता\s*गलत\s*(?:है|था)[।.]?\s*",
    r"^नया\s*पता\s*[:\-]?\s*",
    r"^முகவரி\s*தவறு\.?\s*",
    r"^புதிய\s*முகவரி\s*[:\-]?\s*",
]

_PIN_ONLY_FILLER_RE = re.compile(
    r"(?:sorry|oops|my\s+bad|it\s+is|it'?s|hai|h|he|pincode|pin|"
    r"माफ\u093c?|मा\u095e|कीजिए|कीजिये|क्षमा|करें|सॉरी|पिनकोड|हैं|है|"
    r"மன்னிக்கவும்|சாரி|பின்கோடு)",
    re.IGNORECASE,
)


def extract_address_fields(text: str) -> Dict[str, Optional[str]]:
    """Parse line1, landmark, and 5-or-6-digit pincode locally across EN/Hinglish/HI/TA."""
    raw = (text or "").strip()
    if not raw:
        return {"line1": None, "landmark": None, "pincode": None}

    # 1. Extract pincode candidate (5 or 6 digits so we catch 5-digit invalid pincodes)
    pincode: Optional[str] = None
    m_pin = _PINCODE_LABELED_RE.search(raw)
    if m_pin:
        pincode = m_pin.group(1)
        without_pin = raw[: m_pin.start()] + " " + raw[m_pin.end() :]
    else:
        bare_matches = list(_PINCODE_BARE_RE.finditer(raw))
        if bare_matches:
            last = bare_matches[-1]
            pincode = last.group(1)
            without_pin = raw[: last.start()] + " " + raw[last.end() :]
        else:
            without_pin = raw

    cleaned = re.sub(r"[,.\s]+$", "", without_pin.strip())

    # Detect short pincode-correction-only replies across EN/Hinglish/HI/TA (e.g. "माफ़ कीजिए, 800012 है")
    residual = _PIN_ONLY_FILLER_RE.sub("", cleaned)
    residual = re.sub(r"[\s,।.\-!?:]+", "", residual)
    if not residual:
        return {"line1": None, "landmark": None, "pincode": pincode}

    # 2. Strip common lead-in sentences
    body = cleaned
    for pref in _LEADIN_PREFIXES:
        body = re.sub(pref, "", body, flags=re.IGNORECASE).strip()

    # 3. Extract landmark across English, Hinglish, Hindi, Tamil
    landmark: Optional[str] = None
    line1_part = body

    landmark_patterns = [
        (re.compile(r",?\s*(?:landmark\s*[:\-]?|near|opposite|opp\.?|behind|next\s+to)\s+([^,]+)$", re.IGNORECASE), "after"),
        (re.compile(r",\s*([^,]+?)\s+ke\s+(?:paas|pas|samne|saamne|peeche)\b.*$", re.IGNORECASE), "before"),
        (re.compile(r",\s*([^,]+?)\s+के\s+(?:पास|सामने|पीछे).*$"), "before"),
        (re.compile(r",\s*([^,]+?)\s+அருகில்.*$"), "before"),
    ]

    for pat, _mode in landmark_patterns:
        m_lm = pat.search(body)
        if m_lm:
            landmark = m_lm.group(1).strip(" ,.-")
            line1_part = body[: m_lm.start()].strip(" ,.-")
            break

    line1 = line1_part.strip(" ,.-") if len(line1_part.strip(" ,.-")) >= 4 else None
    return {"line1": line1, "landmark": landmark, "pincode": pincode}