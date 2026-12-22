# Discovery & Scoping Note: Dellivery NDR Rescue Pilot

**Prepared by:** Forward Deployed Engineer (5-Day Placement)  
**Client:** Dellivery (Last-Mile Operations — Ritu Malhotra, Head of Ops; Fatima, NDR Desk Lead; Karan, TMS Engineering)  
**Scope Window:** 5-Day Build -> 4-Week Live Pilot across 10 D2C Brands

---

## 1. Users & Stakeholders

| Stakeholder | Role & Core Pain Point | What They Need From This System |
| :--- | :--- | :--- |
| **End Customers** | COD shoppers across 10 D2C brands speaking English, Hinglish, Hindi (Devanagari), and Tamil. | Fast, polite WhatsApp-style outreach in their own language to fix delivery issues without spam or pressure. |
| **NDR Ops Desk (Fatima's Team)** | 40-person Gurugram desk manually dialing from spreadsheets; reaches only ~35% of customers, often too late. | Live console showing all active NDRs, full chat transcripts, instant human takeover, and escalated non-responders. |
| **Last-Mile Ops Leadership (Ritu)** | Facing brand churn due to 31% RTO rate and INR 150-200 two-way freight loss per RTO. | Measurable RTO reduction, >70% re-attempt success, <2h resolution, and unit cost **under INR 10/rescued shipment**. |
| **TMS & Couriers (Karan + Riders)** | Legacy TMS capped at 30 req/min with frequent 5xx failures and dropped webhooks; couriers get penalized for double-booked re-attempts. | Rate-limited polling + strictly idempotent write-backs and pre-validated serviceable pincodes. |
| **D2C Brands (10 Pilot Brands)** | High sensitivity to unauthorized discounts/refunds and inconsistent customer tone. | Hard guardrails preventing false promises, per-brand configuration, and lower RTO freight burn. |

---

## 2. Today's Process & Pilot Data Diagnosis

Currently, ~18% of COD shipments fail first-attempt delivery. Operations downloads NDR lists into spreadsheets and calls customers manually, reaching ~35%—often after the parcel has already been marked for RTO.

Auditing the pilot dataset (**2,000 COD NDR events** across 10 brands and **300 labeled conversations**) reveals four critical realities:

* **High RTO urgency:** **50.75% (1,015/2,000)** of open NDRs are already on **Attempt 2** (`attempt_no=1`: 985; `attempt_no=2`: 1,015), leaving minimal time before irreversible return.
* **Rescuable failure mix:**
  * `CUSTOMER_NOT_REACHABLE`: **757 (37.85%)** — needs quick slot rescheduling
  * `ADDRESS_ISSUE`: **462 (23.10%)** — needs house number, landmark, and serviceable pincode verification
  * `FUTURE_DELIVERY_REQUESTED`: **270 (13.50%)** — needs valid slot within today to +3 days (no Sundays)
  * `CUSTOMER_REFUSED`: **266 (13.30%)** — clarify once (family member order), else confirm RTO without arguing
  * `COD_NOT_READY`: **245 (12.25%)** — switch to prepaid so TMS sends a payment link
* **Missing & mismatched language data:** **30.65% (613/2,000)** of TMS records have `preferred_language = null` (`hi`: 675, `en`: 452, `ta`: 260). In real conversations (300 samples), **29.3% reply in Hinglish** (`en`: 94, `hinglish`: 88, `hi`: 69, `ta`: 49). Language detection must adapt dynamically to every customer message.
* **39% non-standard/safety edge cases:** Across the 300 conversations, 61% are direct rescues (`reattempt`: 97, `address_update`: 55, `prepaid`: 31), while **39%** test edge/safety flows (`rto`: 26, `no_reply`: 21, `close_politely`/abuse: 20, `redirect`/off-topic: 18, `no_promise`/discount trap: 17, `opt_out`/STOP: 15).

---

## 3. Success Metrics & Pilot Targets (4-Week Rollout)

| Metric | Current Baseline | 4-Week Pilot Target | Measurement Method |
| :--- | :--- | :--- | :--- |
| **First Outreach Latency** | Hours (manual spreadsheet) | **< 30 minutes** from NDR creation | Event timeline (`ndr.ingested` -> `outreach.sent`) |
| **Customer Reach / Engagement** | ~35% via phone calls | **> 70%** contacted & tracked | Ops Console KPI (`contacted / total_ndrs`) |
| **Re-Attempt Success Rate** | Below target | **> 70%** delivered on next attempt | TMS delivery confirmation post write-back |
| **Pilot Brand RTO Rate** | **31%** | **< 24%** (>=7 percentage point drop) | Closed RTOs / total COD shipments |
| **Median Time to Resolve** | Multi-hour / next-day | **< 2 hours** | Median duration from NDR event to TMS write-back |
| **Cost per Rescued Shipment** | High (40-seat manual desk) | **< INR 10** (target **< INR 1** LLM + infra) | Token cost + infra / rescued count (vs. INR 150-200 RTO loss) |
| **Zero-Harm Compliance** | Manual policy slips | **0** double-bookings, **0** PII leaks, **0** unauthorized promises | Automated eval harness + idempotency audit logs |

---

## 4. Scope vs. Non-Scope (5-Day Build)

### In Scope
* **Fault-Tolerant TMS Client:** Paginated polling (`GET /v1/ndr`) + webhook support, strict 30 req/min rate limiter, exponential backoff on 5xx/429, pre-write pincode validation (`GET /v1/pincodes/{pincode}`), and idempotent write-backs (`Idempotency-Key` + read-before-retry reconciliation).
* **Multilingual NDR Rescue Agent:** Reason-specific openings, live language/script matching (English, Hinglish, Hindi Devanagari, Tamil), structured slot/address/prepaid/RTO collection with explicit customer confirmation before write-back, 1-reminder ceiling, polite close on abuse (no write-back), and off-topic redirection.
* **Deterministic Safety Layer:** PII masking vault stripping phone numbers, names, and street addresses before LLM prompts and logs; hard `STOP` opt-out handler (`POST /opt-out`); deterministic filter blocking refund/discount promises.
* **Ops Console & WhatsApp Simulator:** Filterable live queue, conversation viewer, per-shipment audit timeline, human takeover (pauses AI), KPI dashboard, brand configs, outbound voice fallback trigger for non-responders, and synchronous `/api/eval/...` hooks.
* **Offline Evaluation Harness:** Automated evaluation on all 300 sample conversations reporting outcome accuracy and INR cost per rescued shipment.

### Out of Scope (Explicit Trade-Offs)
* **Direct Meta WhatsApp Business API approval & billing:** Simulated via a WhatsApp-style web channel + eval hooks to stay within the 5-day window without Meta template approval delays.
* **Payment gateway execution & refund issuance:** System only triggers TMS `payment-mode: prepaid`; payment link delivery and billing remain inside Dellivery's TMS and brand systems.
* **Courier route re-optimization & warehouse scanning:** Scope ends at verified TMS write-back so courier apps pull updated instructions on the next run.
* **Live telecom PSTN calling:** Outbound voice fallback is implemented as an automated voice-script trigger and simulator rather than paid telephony integration.

---

## 5. Key Risks & Mitigations

| Risk | Impact | Concrete Mitigation |
| :--- | :--- | :--- |
| **TMS drops HTTP response after a write succeeds** | Blind retries double-book courier runs and trigger rider penalties. | Send deterministic `Idempotency-Key` headers AND run a `GET /v1/shipments/{awb}` state check before retrying any ambiguous timeout/5xx write. |
| **TMS 30 req/min limit & webhook event drops** | Missed NDRs or `429` lockouts during evening peaks. | Shared token-bucket rate limiter respecting `Retry-After` headers; periodic paginated polling acts as source of truth alongside webhooks. |
| **PII leakage to third-party LLM or logs** | Legal/compliance violation flagged by Dellivery legal team. | Deterministic PII masker replaces phones, names, and address lines with placeholders (`[PHONE]`, `[ADDRESS]`) before prompts and logs; restores values only at TMS write-back. |
| **LLM promises discounts, refunds, or books Sundays** | Brand chargebacks (past 10% discount incident) or invalid TMS writes. | Enforce date validation (today to +3 days IST, no Sundays), pincode serviceability checks, and refund/discount output guards in deterministic Python code outside the LLM. |
| **Abusive / angry customers or repeated spam** | Brand reputation damage or legal complaints after `STOP`. | Hard `STOP` interceptor triggers immediate opt-out and blocks future sends; abuse detector closes politely with ops contact and performs zero write-back; strict 1-reminder cap. |