"""Fault-tolerant Dellivery TMS client (M2): rate limiting, retries, pagination, idempotency."""

from __future__ import annotations

from collections import deque
import hashlib
import json
import random
import threading
import time
from typing import Any, Callable, Deque, Dict, Iterator, List, Optional

import httpx

from app.config import VALID_SLOTS, validate_reattempt_date


class TMSClientError(Exception):
    """Raised when a TMS request fails permanently or violates validation rules."""

    def __init__(self, message: str, status_code: Optional[int] = None, body: Any = None) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.body = body


class UnserviceablePincodeError(TMSClientError):
    """Raised when a pincode fails TMS serviceability check."""


class SlidingWindowRateLimiter:
    """Thread-safe per-key sliding-window rate limiter (strictly under 30 req/min)."""

    def __init__(
        self,
        max_requests: int = 28,
        window_seconds: float = 60.0,
        clock_fn: Callable[[], float] = time.monotonic,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        self.max_requests = max_requests
        self.window_seconds = window_seconds
        self._clock = clock_fn
        self._sleep = sleep_fn
        self._lock = threading.Lock()
        self._buckets: Dict[str, Deque[float]] = {}

    def acquire(self, key: str) -> None:
        while True:
            wait_time = 0.0
            with self._lock:
                now = self._clock()
                bucket = self._buckets.setdefault(key, deque())
                while bucket and (now - bucket[0]) >= self.window_seconds:
                    bucket.popleft()
                if len(bucket) < self.max_requests:
                    bucket.append(now)
                    return
                wait_time = self.window_seconds - (now - bucket[0]) + 0.05
            self._sleep(max(0.05, wait_time))


# Shared registry so multiple client instances using the same API key stay under 30 req/min
DEFAULT_RATE_LIMITER = SlidingWindowRateLimiter(max_requests=28, window_seconds=60.0)


def make_idempotency_key(awb: str, action: str, payload: Dict[str, Any]) -> str:
    """Create a deterministic Idempotency-Key for a shipment write action."""
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    digest = hashlib.sha256(f"{awb}:{action}:{canonical}".encode("utf-8")).hexdigest()[:24]
    return f"ndr-{awb}-{action}-{digest}"


def _norm(value: Any) -> str:
    return " ".join(str(value or "").strip().lower().split())


def is_write_already_applied(shipment: Dict[str, Any], action: str, payload: Dict[str, Any]) -> bool:
    """Inspect a live TMS shipment snapshot to check if an ambiguous write actually landed."""
    if not shipment:
        return False

    status = _norm(shipment.get("status"))
    timeline = shipment.get("timeline") or []

    if action == "reattempt":
        want_date = _norm(payload.get("date"))
        want_slot = _norm(payload.get("slot"))
        nxt = shipment.get("next_attempt")
        if isinstance(nxt, dict):
            if _norm(nxt.get("date")) == want_date and _norm(nxt.get("slot")) == want_slot:
                return True
        elif isinstance(nxt, str) and want_date and want_date in _norm(nxt):
            return True
        for ev in timeline:
            blob = _norm(json.dumps(ev))
            if want_date in blob and want_slot in blob and "reattempt" in blob:
                return True
        return False

    if action == "address":
        addr = shipment.get("address") or {}
        return (
            _norm(addr.get("pincode")) == _norm(payload.get("pincode"))
            and _norm(addr.get("line1")) == _norm(payload.get("line1"))
        )

    if action == "payment_mode":
        want_mode = _norm(payload.get("mode"))
        return _norm(shipment.get("payment_mode")) == want_mode

    if action == "rto":
        if "rto" in status:
            return True
        return any("rto" in _norm(ev.get("event")) for ev in timeline)

    if action == "opt_out":
        if shipment.get("opted_out") is True:
            return True
        return any("opt" in _norm(ev.get("event")) for ev in timeline)

    return False


class TMSClient:
    """Resilient client for the Dellivery TMS Sandbox API."""

    def __init__(
        self,
        api_key: str,
        base_url: str = "https://d2fx6o52qv8n2b.cloudfront.net",
        timeout: float = 15.0,
        max_retries: int = 5,
        base_backoff: float = 0.4,
        rate_limiter: Optional[SlidingWindowRateLimiter] = None,
        transport: Optional[httpx.BaseTransport] = None,
        sleep_fn: Callable[[float], None] = time.sleep,
        db: Any = None,
    ) -> None:
        if not api_key:
            raise ValueError("TMS API key is required.")
        self.api_key = api_key
        self.base_url = base_url.rstrip("/")
        self.max_retries = max_retries
        self.base_backoff = base_backoff
        self.rate_limiter = rate_limiter or DEFAULT_RATE_LIMITER
        self._sleep = sleep_fn
        self._db = db
        self._client = httpx.Client(
            base_url=self.base_url,
            timeout=timeout,
            headers={"Authorization": f"Bearer {self.api_key}"},
            transport=transport,
        )

    def close(self) -> None:
        self._client.close()

    def __enter__(self) -> "TMSClient":
        return self

    def __exit__(self, *args: Any) -> None:
        self.close()

    def _backoff_seconds(self, attempt: int, retry_after: Optional[str] = None) -> float:
        if retry_after:
            try:
                return min(60.0, max(0.2, float(retry_after)))
            except ValueError:
                pass
        return min(8.0, self.base_backoff * (2 ** attempt) + random.uniform(0.02, 0.15))

    def _request_json(
        self,
        method: str,
        path: str,
        params: Optional[Dict[str, Any]] = None,
        json_body: Optional[Dict[str, Any]] = None,
        headers: Optional[Dict[str, str]] = None,
    ) -> Dict[str, Any]:
        last_error: Optional[Exception] = None
        for attempt in range(self.max_retries):
            self.rate_limiter.acquire(self.api_key)
            try:
                resp = self._client.request(
                    method, path, params=params, json=json_body, headers=headers
                )
            except httpx.TransportError as exc:
                last_error = exc
                if attempt < self.max_retries - 1:
                    self._sleep(self._backoff_seconds(attempt))
                    continue
                raise TMSClientError(f"TMS transport error on {method} {path}: {exc}") from exc

            if 200 <= resp.status_code < 300:
                return resp.json() if resp.content else {}

            if resp.status_code == 429:
                if attempt < self.max_retries - 1:
                    self._sleep(self._backoff_seconds(attempt, resp.headers.get("Retry-After")))
                    continue
                raise TMSClientError(f"TMS rate limited (429) on {method} {path}", 429, resp.text)

            if resp.status_code >= 500:
                if attempt < self.max_retries - 1:
                    self._sleep(self._backoff_seconds(attempt))
                    continue
                raise TMSClientError(
                    f"TMS server error ({resp.status_code}) on {method} {path}",
                    resp.status_code,
                    resp.text,
                )

            raise TMSClientError(
                f"TMS client error ({resp.status_code}) on {method} {path}: {resp.text}",
                resp.status_code,
                resp.text,
            )

        raise TMSClientError(f"TMS request failed after retries: {last_error}")

    def _write_idempotent(
        self,
        awb: str,
        action: str,
        path: str,
        payload: Dict[str, Any],
    ) -> Dict[str, Any]:
        """Execute a TMS write with Idempotency-Key AND read-before-retry reconciliation."""
        idem_key = make_idempotency_key(awb, action, payload)
        headers = {"Idempotency-Key": idem_key}

        if self._db:
            self._db.record_idempotency(idem_key, awb, action, payload, status="pending")

        last_err: Optional[str] = None
        for attempt in range(self.max_retries):
            self.rate_limiter.acquire(self.api_key)
            ambiguous_failure = False
            try:
                resp = self._client.post(path, json=payload, headers=headers)
            except httpx.TransportError as exc:
                # Response may have dropped AFTER the write succeeded on the TMS!
                ambiguous_failure = True
                last_err = str(exc)
                resp = None

            if resp is not None:
                if 200 <= resp.status_code < 300:
                    data = resp.json() if resp.content else {}
                    result = {
                        "ok": True,
                        "reconciled": False,
                        "idempotency_key": idem_key,
                        "attempts": attempt + 1,
                        "data": data,
                    }
                    if self._db:
                        self._db.record_idempotency(idem_key, awb, action, payload, "succeeded", result)
                    return result

                if resp.status_code == 429:
                    if attempt < self.max_retries - 1:
                        self._sleep(self._backoff_seconds(attempt, resp.headers.get("Retry-After")))
                        continue
                    last_err = f"429: {resp.text}"
                    break

                if resp.status_code >= 500:
                    ambiguous_failure = True
                    last_err = f"{resp.status_code}: {resp.text}"
                else:
                    if self._db:
                        self._db.record_idempotency(
                            idem_key, awb, action, payload, "failed", {"status": resp.status_code, "body": resp.text}
                        )
                    raise TMSClientError(
                        f"TMS write rejected ({resp.status_code}) on {path}: {resp.text}",
                        resp.status_code,
                        resp.text,
                    )

            if ambiguous_failure:
                # Defense-in-depth: inspect live TMS state before retrying POST
                try:
                    snapshot = self.get_shipment(awb)
                    if is_write_already_applied(snapshot, action, payload):
                        result = {
                            "ok": True,
                            "reconciled": True,
                            "idempotency_key": idem_key,
                            "attempts": attempt + 1,
                            "data": snapshot,
                        }
                        if self._db:
                            self._db.record_idempotency(idem_key, awb, action, payload, "reconciled", result)
                        return result
                except TMSClientError:
                    pass  # Could not verify yet; fall through to idempotent retry

                if attempt < self.max_retries - 1:
                    self._sleep(self._backoff_seconds(attempt))
                    continue

        if self._db:
            self._db.record_idempotency(idem_key, awb, action, payload, "failed", {"error": last_err})
        raise TMSClientError(f"TMS idempotent write failed for {awb}/{action}: {last_err}")

    # --- Read Endpoints ---

    def get_ndr_page(
        self,
        status: str = "open",
        page: int = 1,
        per_page: int = 50,
        awb: Optional[str] = None,
    ) -> Dict[str, Any]:
        params: Dict[str, Any] = {"page": page, "per_page": per_page}
        if awb:
            params["awb"] = awb
        else:
            params["status"] = status
        return self._request_json("GET", "/v1/ndr", params=params)

    def iter_ndrs(
        self,
        status: str = "open",
        per_page: int = 50,
        max_pages: Optional[int] = None,
    ) -> Iterator[Dict[str, Any]]:
        page: Optional[int] = 1
        fetched = 0
        while page is not None:
            resp = self.get_ndr_page(status=status, page=page, per_page=per_page)
            for item in resp.get("data") or []:
                yield item
            fetched += 1
            if max_pages is not None and fetched >= max_pages:
                break
            page = resp.get("next_page")

    def get_ndr_by_awb(self, awb: str) -> Optional[Dict[str, Any]]:
        resp = self.get_ndr_page(awb=awb, page=1, per_page=10)
        items = resp.get("data") or []
        for item in items:
            if item.get("awb") == awb:
                return item
        return items[0] if items else None

    def get_shipment(self, awb: str) -> Dict[str, Any]:
        return self._request_json("GET", f"/v1/shipments/{awb}")

    def check_pincode(self, pincode: str) -> Dict[str, Any]:
        clean = str(pincode).strip()
        if not (clean.isdigit() and len(clean) == 6):
            return {"pincode": clean, "valid": False, "serviceable": False}
        data = self._request_json("GET", f"/v1/pincodes/{clean}")
        return {
            "pincode": clean,
            "valid": bool(data.get("valid", False)),
            "serviceable": bool(data.get("serviceable", False)),
            "raw": data,
        }

    # --- Write Endpoints ---

    def schedule_reattempt(self, awb: str, date_str: str, slot: str, note: str = "") -> Dict[str, Any]:
        slot_clean = slot.strip().lower()
        if slot_clean not in VALID_SLOTS:
            raise TMSClientError(f"Invalid slot '{slot}'; must be one of {VALID_SLOTS}.")
        ok, reason = validate_reattempt_date(date_str)
        if not ok:
            raise TMSClientError(reason)
        payload = {"date": date_str, "slot": slot_clean, "note": note}
        return self._write_idempotent(awb, "reattempt", f"/v1/shipments/{awb}/reattempt", payload)

    def update_address(
        self,
        awb: str,
        line1: str,
        landmark: str,
        city: str,
        pincode: str,
        verify_pincode: bool = True,
    ) -> Dict[str, Any]:
        clean_pin = str(pincode).strip()
        if verify_pincode:
            pin_info = self.check_pincode(clean_pin)
            if not (pin_info["valid"] and pin_info["serviceable"]):
                raise UnserviceablePincodeError(
                    f"Pincode {clean_pin} is not serviceable.", status_code=422, body=pin_info
                )
        payload = {
            "line1": line1.strip(),
            "landmark": landmark.strip(),
            "city": city.strip(),
            "pincode": clean_pin,
        }
        return self._write_idempotent(awb, "address", f"/v1/shipments/{awb}/address", payload)

    def switch_to_prepaid(self, awb: str) -> Dict[str, Any]:
        return self._write_idempotent(
            awb, "payment_mode", f"/v1/shipments/{awb}/payment-mode", {"mode": "prepaid"}
        )

    def confirm_rto(self, awb: str, reason: str) -> Dict[str, Any]:
        return self._write_idempotent(
            awb, "rto", f"/v1/shipments/{awb}/rto", {"reason": reason.strip() or "Customer refused"}
        )

    def opt_out(self, awb: str) -> Dict[str, Any]:
        return self._write_idempotent(awb, "opt_out", f"/v1/shipments/{awb}/opt-out", {})

    def register_webhook(self, url: str) -> Dict[str, Any]:
        return self._request_json("POST", "/v1/webhooks", json_body={"url": url})

    def create_sandbox_ndr(
        self, reason_code: str, language: str = "en", customer_name: str = "Test Customer"
    ) -> Dict[str, Any]:
        return self._request_json(
            "POST",
            "/v1/sandbox/ndr",
            json_body={
                "reason_code": reason_code,
                "language": language,
                "customer_name": customer_name,
            },
        )