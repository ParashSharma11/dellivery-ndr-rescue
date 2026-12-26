# System Architecture — Dellivery NDR Rescue Agent

## 1. End-to-End Field & System Flow

Dellivery NDR Rescue operates as an automated, fault-tolerant middleware layer between Dellivery's Transport Management System (TMS), customers (WhatsApp / Voice IVR), and Dellivery's internal Ops Desk.

```text
[Delivery Rider App]
        │  Marks delivery failed (ADDRESS_ISSUE / COD_NOT_READY / etc.)
        ▼
[Dellivery TMS API]  ◄────────── Idempotent Write-Backs + Pincode Check ──────────┐
        │  Webhook (/api/webhooks/tms) or Paginated Sync (/api/tms/sync)          │
        ▼                                                                         │
┌─────────────────────────────────────────────────────────────────────────┐       │
│                     FastAPI Backend (app/main.py)                       │       │
│                                                                         │       │
│  ┌───────────────────────┐      ┌────────────────────────────────────┐  │       │
│  │  SQLite State & Audit │◄────►│   Hybrid Rescue Engine (agent.py)  │  │       │
│  │   Timeline (db.py)    │      │                                    │  │       │
│  └───────────────────────┘      │  1. Deterministic Safety & Policy  │  │       │
│                                 │     (STOP, Abuse, No-Promise, G2)  │  │       │
│  ┌───────────────────────┐      │  2. Zero-PII Vault (safety.py)     │  │       │
│  │ Fault-Tolerant TMS    │◄────►│  3. Gemini 3.5 Flash-Lite Pool     │  │       │
│  │ Client (tms_client.py)│      │     (Ambiguous NLU + Tone Polish)  │──┘       │
│  └───────────────────────┘      │  4. Explicit Confirmation Gate     │
│                                 └────────────────────────────────────┘
└──────────────┬──────────────────────────────────────────┬───────────────┘
               │                                          │
               ▼                                          ▼
  [Customer Channels]                           [Internal Ops Console]
  • WhatsApp (Live Simulator /                  • Live KPI Strip & Filters
    Meta Cloud API Adapter)                     • Human Takeover / Release
  • Outbound Voice IVR (Bonus #3)               • Privacy Audit View (M6)
    DTMF 1/2/3 → /voice-dtmf                    • Human-Readable Timeline (M4)
```

---

## 2. Core Architectural Decisions

### A. Hybrid Deterministic + LLM Engine (`app/agent.py`)
Pure LLM tool-calling is high-risk for logistics compliance: a model can hallucinate a refund promise, ignore an opt-out keyword, or mutate a shipment before the customer confirms. This system splits responsibility cleanly:

1. **Deterministic Guard Layer (Runs First — 0 ms, 100% Reliable):**
   * **Hard Opt-Out (`STOP` / `ruko` / native script equivalents):** Immediately writes opt-out to TMS and permanently silences all future outreach and IVR triggers.
   * **Abuse De-escalation:** Closes politely with the brand's support contact and performs **zero** TMS write-backs.
   * **No-Promise Enforcement:** Blocks discount, cashback, or refund bait before and after LLM generation (`violates_no_promise`).
   * **IST Date & Slot Validation (`app/config.py`):** Uses `ZoneInfo("Asia/Kolkata")` (`tzdata`) to clamp re-attempt windows to `today .. +3 days` and automatically shifts Sundays to Monday.
   * **Pincode Serviceability Check (Bonus #1):** Validates every customer-supplied 6-digit pincode against the live TMS before accepting an address update; rejects invalid/unserviceable pincodes while retaining previously shared street/landmark fields across turns.
   * **Explicit Confirmation Gate:** No shipment mutation (`reattempt`, `address_update`, `prepaid`, `rto`) executes until the customer explicitly confirms (`Yes` / `Haan` / `हाँ` / `ஆம்`) in `AWAITING_CONFIRMATION` state.
2. **Gemini 3.5 Flash-Lite Layer (`GeminiKeyPool`):**
   * Handles ambiguous intent classification (strict JSON mode) and natural brand-toned reply polishing across **English, Hinglish, native Hindi (Devanagari), and native Tamil (Bonus #2)**.
   * **Script & Fact Integrity Checks:** After polishing, the backend verifies that native Unicode script ranges (`\u0900-\u097F` for Hindi, `\u0B80-\u0BFF` for Tamil), dates, pincodes, AWBs, and PII placeholders survived intact—falling back to the verified multilingual template if any check fails.
   * **Resilience:** Round-robin multi-key rotation (`GEMINI_API_KEYS`), strict 10-second HTTP timeout, single-attempt per key for instant 429 failover, and zero-hang template fallback if all keys are exhausted.

---

### B. Zero-PII Vault (`app/safety.py` — M6)
Customer phone numbers, names, street addresses, and landmarks never leave the application server:
1. Incoming text is parsed locally to extract structured address components.
2. `mask_pii_for_llm()` replaces raw phone numbers, customer names, street lines, and landmarks with reversible tokens (`[PHONE]`, `[CUSTOMER_NAME]`, `[NEW_ADDRESS]`, `[LANDMARK]`).
3. Both the masked customer text and any draft reply are checked by `contains_raw_pii()` before calling Gemini.
4. Only placeholder tokens are stored in audit previews and sent to Gemini prompts; real values are restored locally after the LLM responds.
5. Operators and auditors can verify redaction directly in the Ops Console via the **Privacy Audit** header toggle.

---

### C. Fault-Tolerant TMS Client (`app/tms_client.py` — M2)
Designed specifically for rate-limited, transiently failing logistics APIs:
* **Sliding-Window Rate Limiter:** Enforces a strict `<= 28 requests/minute` budget (below the 30 rpm cap) with thread-safe token scheduling.
* **Retry & Backoff:** Automatically retries `429` (honoring `Retry-After` headers), `5xx`, and network timeouts with bounded exponential backoff + jitter.
* **Idempotency & Read-Before-Retry Reconciliation:** Every write generates a deterministic `Idempotency-Key` persisted in SQLite. If a network drop occurs mid-write, the client fetches current shipment state from TMS before retrying; if the mutation already landed server-side, it reconciles locally instead of issuing a duplicate write.
* **Full Pagination:** Iterates every TMS queue page without silently truncating at page 1.

---

### D. Per-Brand Policy Engine (`app/brand_config.py` — G2)
Each D2C brand (Wakefit, boAt, Mamaearth, Plum, Bewakoof, Snitch, The Souled Store, Bombay Shaving Co, Lenskart Lite, Sugar Cosmetics) carries configurable policies editable live from the Ops Console:
* Conversational tone (`warm and concise`, `energetic`, etc.)
* Allowed rescue actions (`allow_prepaid_switch`, `allow_address_update`, `voice_fallback_enabled`)
* Supported languages (`en`, `hinglish`, `hi`, `ta`)
* **Hard Policy Invariant:** Discounts and refund promises remain permanently locked to `OFF` across all brands regardless of config edits.

---

### E. Outbound Voice IVR Fallback (Bonus #3)
* **Strict 1-Reminder Cap:** Sending a reminder once notifies the customer via chat. If they still do not reply and a second reminder triggers, the system stops messaging, hands the conversation to Ops (`HANDED_TO_OPS`), and automatically queues an outbound Voice IVR fallback (when enabled for the brand).
* **Interactive Demo & TMS Write-Back:** The backend generates a localized IVR prompt (`en` / `hinglish` / `hi` / `ta`), plays it in the Ops Console via the browser Web Speech API (`en-IN`, `hi-IN`, `ta-IN`), and exposes `/api/conversations/{id}/voice-dtmf` for keypad inputs (`1`: Tomorrow Morning re-attempt, `2`: Tomorrow Evening re-attempt, `3`: Connect to human Ops Desk). Pressing `1` or `2` executes a real idempotent TMS re-attempt write-back and updates KPIs + timeline immediately.

---

## 3. Data Model & Audit Timeline (`app/db.py` — M4)

SQLite persists four core tables:
* `shipments`: Latest TMS snapshot, failure reason, masked phone, outcome, resolution timestamps, and opt-out flag.
* `conversations`: State machine state (`OPEN`, `AWAITING_CONFIRMATION`, `RESOLVED`, `OPTED_OUT`, `CLOSED_POLITELY`, `HANDED_TO_OPS`), active language, pending confirmation JSON, `reminder_sent`, `human_takeover`, and cumulative LLM token/cost accounting.
* `messages`: Full conversation transcript storing both display `text` and `masked_text` (powering the Privacy Audit view).
* `timeline_events`: Append-only, timestamped per-shipment event log (`NDR_INGESTED`, `OUTREACH_SENT`, `PINCODE_VERIFIED`, `NO_PROMISE_GUARD`, `TMS_*`, `HUMAN_TAKEOVER_*`, `OUTBOUND_VOICE_FALLBACK_TRIGGERED`, `IVR_DTMF_ACTION`), rendered as human-readable ops cards with expandable raw JSON payloads.

---

## 4. Production Deployment & Scaling Path

| Layer | Current Competition Build | Production Drop-In Upgrade |
| :--- | :--- | :--- |
| **TMS Integration** | Connected directly to live Dellivery Sandbox TMS API | Swap `TMS_BASE_URL` and `TMS_API_KEY` for production TMS |
| **Customer Messaging** | Browser WhatsApp simulator + `/api/eval/...` hooks | Meta WhatsApp Cloud API / Gupshup webhook forwarding directly to `agent.handle_customer_message()` |
| **Voice IVR Telephony** | Browser Web Speech API + DTMF keypad -> `/voice-dtmf` | Exotel / Twilio Voice API forwarding phone DTMF tones to the exact same `/voice-dtmf` route |
| **Storage & Concurrency** | SQLite (single Render web worker) with wake-up auto-sync | Managed PostgreSQL + Redis rate-limit bucket + Celery/RQ background workers for webhook bursts |