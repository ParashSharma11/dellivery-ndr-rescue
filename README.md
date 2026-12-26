# Dellivery NDR Rescue — Multilingual AI Rescue Agent & Ops Console

An automated, fault-tolerant Non-Delivery Report (NDR) rescue platform built for Dellivery. It ingests failed deliveries from the live TMS, engages customers across **English, Hinglish, Hindi (Devanagari), and Tamil**, enforces strict zero-PII and compliance guards, writes confirmed resolutions idempotently back to the TMS, and equips human operations teams with a live Ops Console and Outbound Voice IVR fallback.

* **Live Ops Console:** https://dellivery-ndr-rescue-4q7j.onrender.com *(Free-tier container wakes in ~30–50s on cold start and auto-syncs the TMS queue.)*
* **Repository:** https://github.com/ParashSharma11/dellivery-ndr-rescue

---

## Implemented Capabilities

* **M1 — Pilot Data Discovery:** Automated audit script (`scripts/audit_pilot_data.py`) and discovery notes (`docs/discovery.md`) analyzing failure distributions, language mixes, and safety edge cases.
* **M2 — Fault-Tolerant TMS Client (`app/tms_client.py`):** Full pagination, `<= 28 rpm` sliding-window rate limiter, `Retry-After` / exponential backoff on `429` & `5xx`, persisted `Idempotency-Key` writes, and read-before-retry reconciliation.
* **M3 — Multilingual Rescue Agent (`app/agent.py`):** Hybrid deterministic state machine + **Gemini 3.5 Flash-Lite** (`google-genai` SDK) with multi-key failover, 10s timeout cap, IST Mon–Sat date resolution (`today..+3`), and explicit confirmation before any TMS mutation.
* **M4 — Per-Shipment Audit Timeline (`app/db.py`, `app/static/index.html`):** Append-only SQLite event log rendered as human-readable Ops cards with expandable raw JSON payloads.
* **M5 — Live Ops Console (`app/static/index.html`):** Real-time KPI strip (`Total`, `Contacted`, `Resolved`, `Rescued %`, `Median Resolve`, `Human Takeover`, `Cost / Rescue`), multi-filter queue, interactive WhatsApp simulator, live Sandbox NDR generator, and one-click Human Takeover / Release.
* **M6 — Safety & Zero-PII Vault (`app/safety.py`):** Redacts customer phones, names, street addresses, and landmarks before LLM prompts and logs (verifiable via the **Privacy Audit** header toggle), hard `STOP` opt-out silence, polite abuse closure (zero TMS write-back), strict `no_promise` guard, and 1-reminder cap.
* **G1 — Automated Evaluation Harness (`scripts/run_eval.py`):** Reproducible offline accuracy harness and live Gemini cost/accuracy runner.
* **G2 — Per-Brand Configuration (`app/brand_config.py`):** Live-editable brand tone, allowed actions, and supported languages via `/api/brands` and the Ops Console modal.
* **Bonus #1 — Pincode Serviceability Check:** Live TMS pincode verification with multi-turn invalid-pincode recovery.
* **Bonus #2 — Native Hindi & Tamil Script Fidelity:** Verified Devanagari and Tamil script generation and guardrails.
* **Bonus #3 — Outbound Voice IVR Fallback:** Auto-triggers on unanswered reminders (or manually from Ops Controls), speaks localized scripts via Web Speech API, and handles interactive `1 / 2 / 3` DTMF keypad inputs with real TMS write-backs.

---

## Verified Benchmark & Test Results

| Benchmark / Suite | Result | Artifact / Command |
| :--- | :--- | :--- |
| **Offline Pilot Evaluation (G1)** | **300 / 300 (100.00%)** across all 9 actions & 4 languages | `docs/eval_results.json` (`python scripts/run_eval.py`) |
| **Live Gemini Cost Benchmark** | **₹0.036 / rescued shipment** (~275× below ₹10 target) | `docs/eval_live_cost.json` |
| **Unit, Safety & Chaos Tests** | **21 / 21 passed** (rate limit, 429/500 retry, reconciliation, PII vault, IVR, opt-out) | `pytest -v` |
| **Live Cloud Deployment Check** | **All checks `[PASS]`** (Health, UI, G2 Brands, M6 Safety, Live TMS Sandbox) | `python scripts/verify_live.py <URL> --test-sandbox` |

---

## Local Setup & Quickstart

### 1. Clone & Install
```bash
git clone [https://github.com/ParashSharma11/dellivery-ndr-rescue.git](https://github.com/ParashSharma11/dellivery-ndr-rescue.git)
cd dellivery-ndr-rescue
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS / Linux:
# source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Configure Environment
Copy `.env.example` to `.env` and fill in your credentials:
```env
TMS_BASE_URL=[https://d2fx6o52qv8n2b.cloudfront.net](https://d2fx6o52qv8n2b.cloudfront.net)
TMS_API_KEY=<your_tms_api_key>
GEMINI_API_KEYS=<key1>,<key2>
GEMINI_MODEL=gemini-3.5-flash-lite
ENABLE_EVAL_HOOKS=true
DATABASE_URL=sqlite:///./ndr_rescue.db
APP_ENV=development
```

### 3. Run the Server
```bash
uvicorn app.main:app --reload --port 8000
```
Open `http://127.0.0.1:8000` in your browser.

### 4. Run Tests, Evaluation & Live Verification
```bash
pytest -v
python scripts/run_eval.py
python scripts/verify_live.py [http://127.0.0.1:8000](http://127.0.0.1:8000)
```

---

## Key API & Evaluation Endpoints

| Endpoint | Purpose |
| :--- | :--- |
| `GET /` | Live Ops Console UI |
| `GET /health` | Service health, active Gemini model, and eval hook status |
| `POST /api/tms/sync` | Paginate and ingest open NDRs from live TMS |
| `POST /api/simulator/start` | Create a real live Sandbox NDR in TMS and start rescue chat |
| `GET /api/metrics` | Live KPI aggregates (rescued %, median resolve time, cost/rescue) |
| `GET /api/shipments` & `GET /api/shipments/{awb}` | Filterable NDR queue + full transcript & timeline |
| `POST /api/conversations/{id}/takeover` & `/ops-reply` | Human Ops Desk takeover, manual reply, and release back to AI |
| `POST /api/conversations/{id}/voice-fallback` & `/voice-dtmf` | Trigger outbound IVR script and execute `1/2/3` DTMF TMS write-backs |
| `GET /api/brands` & `PUT /api/brands/{brand}` | Inspect and update per-brand G2 policies |
| `POST /api/eval/conversations` (+ `/messages`, `/remind`) | Automated evaluation hooks (enabled via `ENABLE_EVAL_HOOKS=true`) |

---

## Project Structure

```text
dellivery-ndr-rescue/
├── app/
│   ├── agent.py            # Multilingual rescue engine, Gemini key pool, IVR handler
│   ├── brand_config.py     # G2 per-brand policy store
│   ├── config.py           # Env settings & IST Mon-Sat date rules
│   ├── db.py               # SQLite persistence & per-shipment audit timeline
│   ├── main.py             # FastAPI routes, webhooks, ops & eval endpoints
│   ├── safety.py           # Zero-PII vault, language detection, deterministic safety guards
│   ├── tms_client.py       # Fault-tolerant TMS HTTP client (rate limit, retry, idempotency)
│   └── static/index.html   # Tailwind CSS Ops Console UI & Web Speech IVR interface
├── docs/
│   ├── discovery.md        # M1 pilot data findings
│   ├── eval_results.json   # 300/300 offline evaluation output
│   └── eval_live_cost.json # Live Gemini cost & accuracy report
├── scripts/
│   ├── audit_pilot_data.py # Pilot dataset analyzer
│   ├── run_eval.py         # Offline & live evaluation runner
│   └── verify_live.py      # End-to-end live deployment smoke tester
├── tests/
│   ├── test_tms_client.py  # TMS chaos, retry, rate-limit, and reconciliation tests
│   └── test_agent_and_api.py # Safety, PII vault, multilingual, takeover, and IVR tests
├── ARCHITECTURE.md
├── render.yaml
└── requirements.txt
```

---

## AI Usage Log

In accordance with competition transparency guidelines, below is an honest log of AI assistance used while building this repository:

| Phase / Date | AI Tool Used | How AI Assisted | Human Verification & Ownership |
| :--- | :--- | :--- | :--- |
| **Day 1 (Dec 22)** — Discovery & Scaffolding | Gemini | Helped draft the initial pilot-data audit script structure and repository layout. | Executed audit scripts locally, inspected pilot CSV/JSON anomalies, and verified failure/language breakdowns before designing state flows. |
| **Day 2 (Dec 23)** — TMS Client & DB | Gemini | Assisted in implementing sliding-window rate limiting, retry/backoff wrappers, and pytest chaos fixtures. | Verified live sandbox connectivity, validated idempotent write-back and reconciliation behavior via `pytest`, and confirmed zero duplicate writes. |
| **Day 3 (Dec 24)** — Agent, Safety & Eval | Gemini | Collaborated on regex/Unicode patterns for EN/Hinglish/HI/TA, Zero-PII placeholder vault design, and the 300-case evaluation runner. | Iterated on edge-case failures (Sunday IST shift, 5-digit pincode rejection, discount-bait traps), ran live Gemini cost benchmarks (`₹0.036/rescue`), and verified `300/300` accuracy. |
| **Day 4 (Dec 25)** — Ops Console, IVR & Deploy | Gemini | Helped refine Tailwind CSS 3-column layout, human-readable timeline rendering, Web Speech IVR keypad wiring, and Render config. | Caught UX issues directly during manual testing (e.g., raw JSON timeline readability, moving Privacy Audit to header, `"Yes, correct"` masking bug, `requirements.txt` newline deploy error), verified all 21 tests, and tested live on Render in Incognito. |
| **Day 5 (Dec 26)** — Docs & Wake-Up Auto-Sync | Gemini | Assisted in structuring `ARCHITECTURE.md`, `README.md`, and the production wake-up auto-sync hook. | Reviewed all documented metrics, endpoints, and architecture claims directly against running local and Render cloud deployments. |