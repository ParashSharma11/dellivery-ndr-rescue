"""Application configuration and deterministic IST business-date helpers."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
import os
from pathlib import Path
from typing import List, Optional, Tuple

from dotenv import load_dotenv

# Load .env from project root if present
ROOT_DIR = Path(__file__).resolve().parent.parent
load_dotenv(ROOT_DIR / ".env")

# India Standard Time is always UTC+05:30 (no DST, safe on Windows & Linux)
IST = timezone(timedelta(hours=5, minutes=30))
VALID_SLOTS = ("morning", "afternoon", "evening")


@dataclass(frozen=True)
class Settings:
    tms_base_url: str
    tms_api_key: str
    gemini_api_keys: List[str]
    gemini_model: str
    enable_eval_hooks: bool
    database_path: str
    app_env: str


def _parse_db_path(raw: str) -> str:
    if raw.startswith("sqlite:///"):
        return raw.replace("sqlite:///", "", 1)
    return raw


def load_settings() -> Settings:
    raw_keys = os.getenv("GEMINI_API_KEYS", "") or os.getenv("GEMINI_API_KEY", "")
    keys = [
        k.strip()
        for k in raw_keys.split(",")
        if k.strip() and not k.strip().startswith("PASTE_") and not k.strip().startswith("your_")
    ]
    return Settings(
        tms_base_url=os.getenv("TMS_BASE_URL", "https://d2fx6o52qv8n2b.cloudfront.net").rstrip("/"),
        tms_api_key=os.getenv("TMS_API_KEY", "").strip(),
        gemini_api_keys=keys,
        gemini_model=os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite").strip(),
        enable_eval_hooks=os.getenv("ENABLE_EVAL_HOOKS", "true").strip().lower() in ("1", "true", "yes"),
        database_path=_parse_db_path(os.getenv("DATABASE_URL", "sqlite:///./ndr_rescue.db")),
        app_env=os.getenv("APP_ENV", "development").strip(),
    )


def today_ist(now: Optional[datetime] = None) -> date:
    current = now.astimezone(IST) if now else datetime.now(IST)
    return current.date()


def validate_reattempt_date(date_str: str, now: Optional[datetime] = None) -> Tuple[bool, str]:
    """Validate TMS rule: today to 3 days ahead (IST), never Sunday."""
    try:
        target = date.fromisoformat(date_str)
    except ValueError:
        return False, "Invalid date format; expected YYYY-MM-DD."

    base = today_ist(now)
    if target < base:
        return False, f"Date {date_str} is in the past (IST today is {base.isoformat()})."
    if target > base + timedelta(days=3):
        return False, f"Date {date_str} is more than 3 days ahead (max {(base + timedelta(days=3)).isoformat()})."
    if target.weekday() == 6:  # Sunday
        return False, f"Date {date_str} falls on a Sunday; deliveries are not scheduled on Sundays."
    return True, "ok"


def resolve_reattempt_date(day_offset: int, now: Optional[datetime] = None) -> Tuple[str, bool]:
    """Resolve an offset (0..3 days) in IST, shifting off Sunday if needed.

    Returns (iso_date, shifted_for_sunday).
    """
    base = today_ist(now)
    clamped = max(0, min(3, int(day_offset)))
    target = base + timedelta(days=clamped)
    if target.weekday() != 6:
        return target.isoformat(), False

    # Sunday: prefer next day if within +3 window, otherwise previous day
    next_day = target + timedelta(days=1)
    if next_day <= base + timedelta(days=3):
        return next_day.isoformat(), True
    prev_day = target - timedelta(days=1)
    return prev_day.isoformat(), True