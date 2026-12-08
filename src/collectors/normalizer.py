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

    @staticmethod
    def normalize_phone(phone: Any) -> Optional[str]:
        """Нормалізує номер телефону до канонічного формату цифр (напр. 380XXXXXXXXX)."""
        if phone is None:
            return None
        raw = str(phone).strip()
        if not raw:
            return None
        # Якщо передано кілька телефонів через кому/крапку з комою, беремо перший непустий
        first_part = re.split(r"[,;/]", raw)[0].strip()
        digits = re.sub(r"\D+", "", first_part)
        if not digits:
            return None
        if len(digits) == 10 and digits.startswith("0"):
            digits = "38" + digits
        elif len(digits) == 11 and digits.startswith("80"):
            digits = "3" + digits
        if len(digits) < 7 or len(digits) > 15:
            return None
        return digits[:32]

    @staticmethod
    def normalize_email(email: Any) -> Optional[str]:
        """Нормалізує email (lowercase, без пробілів) або повертає None."""
        if email is None:
            return None
        cleaned = re.sub(r"\s+", "", str(email).strip().lower())
        if not cleaned or "@" not in cleaned:
            return None
        local, _, domain = cleaned.partition("@")
        if not local or "." not in domain:
            return None
        return cleaned[:256]

    @classmethod
    def normalize_contact_point(cls, cp_raw: Optional[Dict[str, Any]]) -> Dict[str, Optional[str]]:
        """Нормалізує `contactPoint` учасника Prozorro (`name`, `telephone`, `email`)."""
        if not cp_raw or not isinstance(cp_raw, dict):
            return {"name": None, "telephone": None, "email": None}
        raw_name = cls.normalize_string(cp_raw.get("name"), max_length=256)
        if raw_name and (len(raw_name) < 3 or raw_name.lower() in {"-", "--", "немає", "відсутній", "відсутня", "none", "n/a"}):
            raw_name = None
        return {
            "name": raw_name,
            "telephone": cls.normalize_phone(cp_raw.get("telephone")),
            "email": cls.normalize_email(cp_raw.get("email")),
        }
