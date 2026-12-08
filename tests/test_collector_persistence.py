"""Інтеграційні тести персистентності PostgreSQL для EntityMapper, CheckpointManager і ProzorroCollector."""

import json
import unittest
from pathlib import Path
from unittest.mock import MagicMock

from sqlalchemy import func, select

from src.collectors.checkpoint import CheckpointManager
from src.collectors.collector import ProzorroCollector
from src.collectors.exceptions import ServerTemporaryError
from src.collectors.mapper import EntityMapper
from src.collectors.parser import TenderParser
from src.database.models import Bid, CollectorCheckpoint, Company, Contract, Lot, ProcuringEntity, Tender
from src.database.postgres import get_session_factory

FIXTURES_DIR = Path(__file__).parent / "fixtures"
TEST_TENDER_IDS = ("UA-2026-11-18-900001-a", "UA-2026-11-18-900002-b", "UA-2026-12-08-900003-a")
TEST_EDRPOUS = ("77001122", "77002233", "77003344", "77110001", "77110002", "77220001", "77220002", "2988776655")


def load_fixture(name: str) -> dict:
    with open(FIXTURES_DIR / name, encoding="utf-8") as fh:
        return json.load(fh)


def cleanup_fixture_records(session) -> None:
    """Акуратно видаляє лише тестові фікстурні записи, не зачіпаючи дані Етапу 4."""
    for pid in TEST_TENDER_IDS:
        t = session.execute(select(Tender).where(Tender.prozorro_id == pid)).scalars().first()
        if t:
            for c in session.execute(select(Contract).where(Contract.tender_id == t.id)).scalars().all():
                session.delete(c)
            session.flush()
            session.delete(t)
    session.flush()

    for cp in session.execute(
        select(CollectorCheckpoint).where(CollectorCheckpoint.collector_name.like("test_55_%"))
    ).scalars().all():
        session.delete(cp)

    for edrpou in TEST_EDRPOUS:
        comp = session.execute(select(Company).where(Company.edrpou == edrpou)).scalars().first()
        if comp:
            session.delete(comp)
        pe = session.execute(select(ProcuringEntity).where(ProcuringEntity.edrpou == edrpou)).scalars().first()
        if pe:
            session.delete(pe)
    session.commit()


class TestCollectorPersistence(unittest.TestCase):
    """Тести збереження в PostgreSQL, ідемпотентності та checkpoint/resume."""

    @classmethod
    def setUpClass(cls):
        cls.session_factory = get_session_factory()

    def setUp(self):
        with self.session_factory() as s:
            cleanup_fixture_records(s)

    def tearDown(self):
        with self.session_factory() as s:
            cleanup_fixture_records(s)

    def test_save_single_and_multi_lot_idempotency(self):
        """Однолотова і багатолотова закупівлі зберігаються без втрати лотів/договорів та без дублів."""
        single_parsed = TenderParser.parse_tender_payload(load_fixture("tender_single_lot.json"))
        multi_parsed = TenderParser.parse_tender_payload(load_fixture("tender_multi_lot.json"))
        reporting_parsed = TenderParser.parse_tender_payload(load_fixture("tender_reporting.json"))

        with self.session_factory() as session:
            s1 = EntityMapper.save_parsed_tender(session, single_parsed)
            m1 = EntityMapper.save_parsed_tender(session, multi_parsed)
            r1 = EntityMapper.save_parsed_tender(session, reporting_parsed)
            session.commit()

            self.assertFalse(s1["is_update"])
            self.assertEqual(m1["lots_count"], 2)
            self.assertEqual(m1["bids_count"], 4)
            self.assertEqual(m1["contracts_count"], 2)
            self.assertEqual(r1["contracts_count"], 1)

            # Повторний імпорт
            m2 = EntityMapper.save_parsed_tender(session, multi_parsed)
            session.commit()
            self.assertTrue(m2["is_update"])

            tender_ml = session.execute(
                select(Tender).where(Tender.prozorro_id == "UA-2026-11-18-900002-b")
            ).scalars().first()
            self.assertIsNotNone(tender_ml.raw_data)
            self.assertEqual(
                session.execute(select(func.count()).select_from(Lot).where(Lot.tender_id == tender_ml.id)).scalar(),
                2,
            )
            self.assertEqual(
                session.execute(select(func.count()).select_from(Bid).where(Bid.tender_id == tender_ml.id)).scalar(),
                4,
            )
            self.assertEqual(
                session.execute(select(func.count()).select_from(Contract).where(Contract.tender_id == tender_ml.id)).scalar(),
                2,
            )

    def test_checkpoint_atomic_rollback_and_resume(self):
        """При збої посеред батчу дані та offset не фіксуються, а при повторі збір відновлюється."""
        cp_name = "test_55_atomic_resume"
        feed_page = load_fixture("tenders_feed_page.json")
        single_payload = load_fixture("tender_single_lot.json")
        multi_payload = load_fixture("tender_multi_lot.json")

        # 1. На другому тендері імітуємо збій мережі/сервера
        failing_client = MagicMock()
        failing_client.get_tenders_page.return_value = feed_page
        failing_client.get_tender_details.side_effect = [
            single_payload,
            ServerTemporaryError("Simulated 503", status_code=503),
        ]

        collector = ProzorroCollector(
            client=failing_client,
            session_factory=self.session_factory,
            checkpoint_name=cp_name,
        )

        with self.assertRaises(ServerTemporaryError):
            collector.collect_batch(limit=2, forward=True)

        with self.session_factory() as session:
            # Жоден тендер із невдалого батчу не закомічено, offset лишився None, статус error
            self.assertIsNone(
                session.execute(select(Tender).where(Tender.prozorro_id == "UA-2026-11-18-900001-a")).scalars().first()
            )
            cp = CheckpointManager().get_or_create_checkpoint(session, cp_name)
            self.assertIsNone(cp.offset_token)
            self.assertEqual(cp.status, "error")
            self.assertIn("Simulated 503", cp.last_error)

        # 2. Повторний запуск з відновленим клієнтом успішно завершує батч
        ok_client = MagicMock()
        ok_client.get_tenders_page.return_value = feed_page
        ok_client.get_tender_details.side_effect = [single_payload, multi_payload]

        collector.client = ok_client
        res = collector.collect_batch(limit=2, forward=True)
        self.assertEqual(res["total_processed"], 2)
        self.assertEqual(res["lots_saved"], 2)
        self.assertEqual(res["bids_saved"], 6)
        self.assertEqual(res["next_offset"], feed_page["next_page"]["offset"])

        with self.session_factory() as session:
            cp = CheckpointManager().get_or_create_checkpoint(session, cp_name)
            self.assertEqual(cp.offset_token, feed_page["next_page"]["offset"])
            self.assertEqual(cp.total_collected, 2)
            self.assertEqual(cp.status, "running")
