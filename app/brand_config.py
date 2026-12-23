"""Per-brand configuration for the 10 Dellivery pilot D2C brands (G2)."""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from typing import Any, Dict, List, Tuple


@dataclass(frozen=True)
class BrandConfig:
    brand: str
    tone: str
    support_contact: str
    languages: Tuple[str, ...] = ("en", "hinglish", "hi", "ta")
    max_reminders: int = 1
    allow_prepaid_switch: bool = True
    allow_address_update: bool = True
    allow_discounts: bool = False
    allow_refund_promises: bool = False
    voice_fallback_enabled: bool = True


BRAND_CONFIGS: Dict[str, BrandConfig] = {
    "Wakefit": BrandConfig(
        brand="Wakefit",
        tone="warm and reassuring",
        support_contact="Dellivery Ops Desk (support@dellivery.in / 1800-102-3355)",
    ),
    "Plum": BrandConfig(
        brand="Plum",
        tone="friendly and concise",
        support_contact="Dellivery Ops Desk (support@dellivery.in / 1800-102-3355)",
    ),
    "boAt": BrandConfig(
        brand="boAt",
        tone="crisp and helpful",
        support_contact="Dellivery Ops Desk (support@dellivery.in / 1800-102-3355)",
    ),
    "Bewakoof": BrandConfig(
        brand="Bewakoof",
        tone="casual yet polite",
        support_contact="Dellivery Ops Desk (support@dellivery.in / 1800-102-3355)",
    ),
    "Snitch": BrandConfig(
        brand="Snitch",
        tone="modern and polite",
        support_contact="Dellivery Ops Desk (support@dellivery.in / 1800-102-3355)",
    ),
    "Mamaearth": BrandConfig(
        brand="Mamaearth",
        tone="gentle and courteous",
        support_contact="Dellivery Ops Desk (support@dellivery.in / 1800-102-3355)",
    ),
    "The Souled Store": BrandConfig(
        brand="The Souled Store",
        tone="friendly and helpful",
        support_contact="Dellivery Ops Desk (support@dellivery.in / 1800-102-3355)",
    ),
    "Bombay Shaving Co": BrandConfig(
        brand="Bombay Shaving Co",
        tone="professional and courteous",
        support_contact="Dellivery Ops Desk (support@dellivery.in / 1800-102-3355)",
    ),
    "Lenskart Lite": BrandConfig(
        brand="Lenskart Lite",
        tone="clear and professional",
        support_contact="Dellivery Ops Desk (support@dellivery.in / 1800-102-3355)",
    ),
    "Sugar Cosmetics": BrandConfig(
        brand="Sugar Cosmetics",
        tone="warm and polite",
        support_contact="Dellivery Ops Desk (support@dellivery.in / 1800-102-3355)",
    ),
}

DEFAULT_BRAND_CONFIG = BrandConfig(
    brand="Dellivery Partner",
    tone="polite and helpful",
    support_contact="Dellivery Ops Desk (support@dellivery.in / 1800-102-3355)",
)


def _find_brand_key(brand_name: str | None) -> str | None:
    if not brand_name:
        return None
    if brand_name in BRAND_CONFIGS:
        return brand_name
    lower = brand_name.strip().lower()
    for name in BRAND_CONFIGS:
        if name.lower() == lower:
            return name
    return None


def get_brand_config(brand_name: str | None) -> BrandConfig:
    if not brand_name:
        return DEFAULT_BRAND_CONFIG
    key = _find_brand_key(brand_name)
    if key:
        return BRAND_CONFIGS[key]
    return BrandConfig(
        brand=brand_name.strip(),
        tone=DEFAULT_BRAND_CONFIG.tone,
        support_contact=DEFAULT_BRAND_CONFIG.support_contact,
    )


def update_brand_config(brand_name: str, patch: Dict[str, Any]) -> Dict[str, Any]:
    """Update a brand's runtime policy (tone, allowed actions, languages); discounts stay hard-locked False."""
    key = _find_brand_key(brand_name) or brand_name.strip()
    current = get_brand_config(key)
    allowed_updates: Dict[str, Any] = {}
    if isinstance(patch.get("tone"), str) and patch["tone"].strip():
        allowed_updates["tone"] = patch["tone"].strip()
    if isinstance(patch.get("support_contact"), str) and patch["support_contact"].strip():
        allowed_updates["support_contact"] = patch["support_contact"].strip()
    if isinstance(patch.get("languages"), list):
        valid_langs = tuple(l for l in patch["languages"] if l in ("en", "hinglish", "hi", "ta"))
        if valid_langs:
            allowed_updates["languages"] = valid_langs
    for flag in ("allow_prepaid_switch", "allow_address_update", "voice_fallback_enabled"):
        if isinstance(patch.get(flag), bool):
            allowed_updates[flag] = patch[flag]
    updated = replace(current, **allowed_updates)
    BRAND_CONFIGS[key] = updated
    return asdict(updated)


def list_brand_configs() -> List[Dict[str, object]]:
    return [asdict(cfg) for cfg in BRAND_CONFIGS.values()]