"""Нормалізація та валідація типів даних Prozorro API."""

import logging
import re
from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation
from typing import Any, Dict, Optional

logger = logging.getLogger(__name__)


class DataNormalizer:
    """Нормалізатор числових сум, дат, ЄДРПОУ, рядків та адрес Prozorro."""

    @staticmethod
    def normalize_amount(value: Any) -> Optional[Decimal]:
        """Конвертує грошове значення до Decimal(0.01) або повертає None."""
        if isinstance(value, dict):
            value = value.get("amount")
        if value is None or value == "":
            return None
        try:
            return Decimal(str(value)).quantize(Decimal("0.01"))
        except (InvalidOperation, TypeError, ValueError) as exc:
            logger.debug("Некоректна грошова сума '%s': %s", value, exc)
            return None

    @staticmethod
    def normalize_currency(currency: Optional[str], default: str = "UAH") -> str:
        """Нормалізує 3-літерний ISO-код валюти."""
        if not currency or not isinstance(currency, str):
            return default
        cleaned = currency.strip().upper()[:3]
        return cleaned if cleaned else default

    @staticmethod
    def normalize_datetime(dt_value: Optional[str]) -> Optional[datetime]:
        """Парсить ISO-8601 дату/час та гарантує timezone-aware datetime."""
        if not dt_value or not isinstance(dt_value, str):
            return None
        raw = dt_value.strip()
        if not raw:
            return None
        if raw.endswith("Z"):
            raw = raw[:-1] + "+00:00"
        try:
            dt = datetime.fromisoformat(raw)
        except ValueError:
            logger.debug("Не вдалося розпарсити дату '%s'", dt_value)
            return None
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt

    @staticmethod
    def normalize_edrpou(identifier_id: Any) -> Optional[str]:
        """Очищає код ЄДРПОУ / РНОКПП або повертає None, якщо ідентифікатор порожній."""
        if identifier_id is None:
            return None
        cleaned = re.sub(r"\s+", "", str(identifier_id).strip())
        if not cleaned:
            return None
        return cleaned[:16]

    @staticmethod
    def normalize_string(
        value: Any,
        max_length: Optional[int] = None,
        default: Optional[str] = None,
    ) -> Optional[str]:
        """Очищає рядок від зайвих пробілів та обмежує максимальну довжину."""
        if value is None:
            return default
        cleaned = re.sub(r"\s+", " ", str(value).strip())
        if not cleaned:
            return default
        if max_length is not None and len(cleaned) > max_length:
            return cleaned[:max_length]
        return cleaned

    @staticmethod
    def normalize_address(addr_raw: Optional[Dict[str, Any]]) -> Optional[Dict[str, Optional[str]]]:
        """Нормалізує структуру адреси Prozorro; повертає None, якщо адресних даних немає."""
        if not addr_raw or not isinstance(addr_raw, dict):
            return None

        postal_code = DataNormalizer.normalize_string(addr_raw.get("postalCode"), max_length=16)
        country_name = DataNormalizer.normalize_string(addr_raw.get("countryName"), max_length=64, default="Україна")
        region = DataNormalizer.normalize_string(addr_raw.get("region"), max_length=128)
        locality = DataNormalizer.normalize_string(addr_raw.get("locality"), max_length=128)
        street_address = DataNormalizer.normalize_string(addr_raw.get("streetAddress"), max_length=256)

        meaningful_parts = [p for p in (postal_code, region, locality, street_address) if p]
        if not meaningful_parts:
            return None

        all_parts = [p for p in (postal_code, country_name, region, locality, street_address) if p]
        full_address = ", ".join(all_parts)[:512]

        return {
            "postal_code": postal_code,
            "country_name": country_name or "Україна",
            "region": region,
            "locality": locality,
            "street_address": street_address,
            "full_address": full_address,
        }
