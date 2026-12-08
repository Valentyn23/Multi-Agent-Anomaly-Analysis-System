"""Unit-тести для DataNormalizer та TenderParser (однолотові, багатолотові, reporting)."""

import json
import unittest
from decimal import Decimal
from pathlib import Path

from src.collectors.exceptions import DataValidationError
from src.collectors.normalizer import DataNormalizer
from src.collectors.parser import TenderParser

FIXTURES_DIR = Path(__file__).parent / "fixtures"


def load_fixture(name: str) -> dict:
    with open(FIXTURES_DIR / name, encoding="utf-8") as fh:
        return json.load(fh)


class TestDataNormalizer(unittest.TestCase):
    """Тести нормалізації сум, дат, ЄДРПОУ та адрес."""

    def test_normalize_amount(self):
        self.assertEqual(DataNormalizer.normalize_amount(12500.5), Decimal("12500.50"))
        self.assertEqual(DataNormalizer.normalize_amount("996243.95"), Decimal("996243.95"))
        self.assertEqual(DataNormalizer.normalize_amount({"amount": 10}), Decimal("10.00"))
        self.assertIsNone(DataNormalizer.normalize_amount(None))
        self.assertIsNone(DataNormalizer.normalize_amount("invalid"))

    def test_normalize_datetime_timezone_aware(self):
        dt_tz = DataNormalizer.normalize_datetime("2026-11-18T10:00:00.123456+02:00")
        self.assertIsNotNone(dt_tz)
        self.assertIsNotNone(dt_tz.tzinfo)

        dt_z = DataNormalizer.normalize_datetime("2026-11-18T10:00:00Z")
        self.assertIsNotNone(dt_z)
        self.assertIsNotNone(dt_z.tzinfo)

        dt_naive = DataNormalizer.normalize_datetime("2026-11-18T10:00:00")
        self.assertIsNotNone(dt_naive)
        self.assertIsNotNone(dt_naive.tzinfo)

        self.assertIsNone(DataNormalizer.normalize_datetime("not-a-date"))

    def test_normalize_edrpou_and_address(self):
        self.assertEqual(DataNormalizer.normalize_edrpou(" 32346759 "), "32346759")
        self.assertIsNone(DataNormalizer.normalize_edrpou("   "))
        self.assertIsNone(DataNormalizer.normalize_address(None))
        self.assertIsNone(DataNormalizer.normalize_address({"countryName": "Україна", "locality": ""}))

        addr = DataNormalizer.normalize_address({
            "postalCode": "04074",
            "countryName": "Україна",
            "region": "Київська область",
            "locality": "Київ",
            "streetAddress": "вул. Новозабарська, 21-а",
        })
        self.assertIsNotNone(addr)
        self.assertIn("Новозабарська", addr["full_address"])

    def test_normalize_contact_point_phone_and_email(self):
        self.assertEqual(DataNormalizer.normalize_phone("+38 (050) 111-22-33"), "380501112233")
        self.assertEqual(DataNormalizer.normalize_phone("050 111 22 33"), "380501112233")
        self.assertIsNone(DataNormalizer.normalize_phone("123"))
        self.assertEqual(DataNormalizer.normalize_email("  Info@Example.COM "), "info@example.com")
        self.assertIsNone(DataNormalizer.normalize_email("invalid-email"))

        cp = DataNormalizer.normalize_contact_point({
            "telephone": "+38(067) 555-44-33",
            "email": "Sales@Firm.UA",
        })
        self.assertEqual(cp["telephone"], "380675554433")
        self.assertEqual(cp["email"], "sales@firm.ua")


class TestTenderParserFixtures(unittest.TestCase):
    """Тести розбору реальних структур Prozorro з JSON-фікстур."""

    def test_parse_single_lot(self):
        parsed = TenderParser.parse_tender_payload(load_fixture("tender_single_lot.json"))
        self.assertEqual(parsed["tender"]["prozorro_id"], "UA-2026-11-18-900001-a")
        self.assertEqual(parsed["tender"]["prozorro_uuid"], "a1b2c3d4e5f64789a0b1c2d3e4f50001")
        self.assertEqual(parsed["tender"]["expected_value"], Decimal("120000.00"))
        self.assertEqual(parsed["procuring_entity"]["edrpou"], "77001122")
        self.assertEqual(parsed["lots"], [])
        self.assertEqual(len(parsed["bids"]), 2)
        winners = [b for b in parsed["bids"] if b["is_winner"]]
        self.assertEqual(len(winners), 1)
        self.assertEqual(winners[0]["company"]["edrpou"], "77110001")
        self.assertEqual(len(parsed["contracts"]), 1)
        self.assertEqual(parsed["contracts"][0]["supplier"]["edrpou"], "77110001")

    def test_parse_multi_lot_with_lot_values_and_award_fallback(self):
        parsed = TenderParser.parse_tender_payload(load_fixture("tender_multi_lot.json"))
        self.assertEqual(len(parsed["lots"]), 2)
        # 2 компанії * 2 лоти = 4 записи ставок
        self.assertEqual(len(parsed["bids"]), 4)
        for b in parsed["bids"]:
            self.assertEqual(len(b["prozorro_id"]), 65)  # 32 + 1 + 32
            self.assertIsNotNone(b["lot_prozorro_id"])

        # Перевірка переможців по кожному лоту окремо
        winners = [b for b in parsed["bids"] if b["is_winner"]]
        self.assertEqual(len(winners), 2)
        winner_by_lot = {w["lot_prozorro_id"]: w["company"]["edrpou"] for w in winners}
        self.assertEqual(winner_by_lot["5e59c05607ec4ae296cce9b477c2e601"], "77220001")
        self.assertEqual(winner_by_lot["5e59c05607ec4ae296cce9b477c2e602"], "77220002")

        # Другий договір у статусі pending не мав поля suppliers, але мав визначитися через awardID
        self.assertEqual(len(parsed["contracts"]), 2)
        ct_by_lot = {c["lot_prozorro_id"]: c["supplier"]["edrpou"] for c in parsed["contracts"]}
        self.assertEqual(ct_by_lot["5e59c05607ec4ae296cce9b477c2e601"], "77220001")
        self.assertEqual(ct_by_lot["5e59c05607ec4ae296cce9b477c2e602"], "77220002")

    def test_parse_tenderer_contact_point(self):
        payload = load_fixture("tender_single_lot.json")
        payload["data"]["bids"][0]["tenderers"][0]["contactPoint"] = {
            "name": "Іван",
            "telephone": "+38 (050) 999-88-77",
            "email": "bid1@company.ua",
        }
        parsed = TenderParser.parse_tender_payload(payload)
        first_company = parsed["bids"][0]["company"]
        self.assertEqual(first_company["contact_phone"], "380509998877")
        self.assertEqual(first_company["contact_email"], "bid1@company.ua")

    def test_parse_reporting_without_bids(self):
        parsed = TenderParser.parse_tender_payload(load_fixture("tender_reporting.json"))
        self.assertEqual(parsed["tender"]["tender_type"], "reporting")
        self.assertEqual(parsed["bids"], [])
        self.assertEqual(len(parsed["contracts"]), 1)
        self.assertEqual(parsed["contracts"][0]["supplier"]["edrpou"], "2988776655")

    def test_missing_id_or_procuring_entity_raises_validation_error(self):
        with self.assertRaises(DataValidationError):
            TenderParser.parse_tender_payload({"data": {"title": "no id"}})
        with self.assertRaises(DataValidationError):
            TenderParser.parse_tender_payload({"data": {"id": "t1", "status": "active"}})
